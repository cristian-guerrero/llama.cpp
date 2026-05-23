#include "server-grpc.h"
#include "server-common.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-context.h"

#include "common.h"
#include "arg.h"
#include "fit.h"
#include "llama.h"
#include "log.h"

#include <nlohmann/json.hpp>
#include <grpcpp/grpcpp.h>

#include <atomic>
#include <clocale>
#include <csignal>
#include <memory>
#include <string>
#include <vector>
#include <thread>

#if defined(_WIN32)
#include <windows.h>
#endif

using json = nlohmann::ordered_json;

static std::function<void(int)> shutdown_handler;
static std::atomic_flag is_terminating = ATOMIC_FLAG_INIT;

static void signal_handler(int signal) {
    if (is_terminating.test_and_set()) {
        fprintf(stderr, "Received second interrupt, terminating immediately.\n");
        exit(1);
    }
    shutdown_handler(signal);
}

//
// Construction
//

LlamaServiceImpl::LlamaServiceImpl(
    server_context & ctx,
    const common_params & params,
    int port)
    : ctx_server_(ctx)
    , params_(params)
    , port_(port)
{}

//
// Utility: extract image data from protobuf
//

std::vector<raw_buffer> LlamaServiceImpl::extract_images(
    const google::protobuf::RepeatedPtrField<llama::grpc::ImageData> & images) const
{
    std::vector<raw_buffer> result;
    result.reserve(images.size());
    for (const auto & img : images) {
        const auto & data = img.data();
        raw_buffer buf(data.begin(), data.end());
        result.push_back(std::move(buf));
    }
    return result;
}

//
// Utility: apply sampling defaults from common_params
//

static void apply_sampling_defaults(task_params & params, const common_params & params_base) {
    params.sampling      = params_base.sampling;
    params.speculative   = params_base.speculative;
    params.n_keep        = params_base.n_keep;
    params.n_predict     = params_base.n_predict;
    params.n_cache_reuse = params_base.n_cache_reuse;
    params.cache_prompt  = params_base.cache_prompt;
    params.antiprompt    = params_base.antiprompt;
    params.verbose       = params_base.verbosity > 9;
}

//
// Utility: build task_params from CompleteRequest
//

static task_params task_params_from_complete_request(
    const llama::grpc::CompleteRequest & req,
    const common_params & params_base,
    int32_t n_ctx_slot)
{
    task_params params;
    apply_sampling_defaults(params, params_base);

    params.stream = true;

    // Only override from request if sentinel says "explicitly set"
    // protobuf3 defaults: int32=0, float=0.0, bool=false
    // 0 is not a valid n_predict (use -1 for unlimited)
    if (req.n_predict() != 0) {
        params.n_predict = req.n_predict();
    }
    if (req.n_keep() != 0) {
        params.n_keep = req.n_keep();
    }
    if (req.n_discard() != 0) {
        params.n_discard = req.n_discard();
    }

    // Sampling overrides (0.0 = use CLI default, except temperature which uses 0
    // as sentinel since negative temps are invalid)
    if (req.top_k() != 0) {
        params.sampling.top_k = req.top_k();
    }
    if (req.top_p() > 0.0f) {
        params.sampling.top_p = req.top_p();
    }
    if (req.min_p() > 0.0f) {
        params.sampling.min_p = req.min_p();
    }
    if (req.typical_p() > 0.0f) {
        params.sampling.typ_p = req.typical_p();
    }
    if (req.temperature() > 0.0f) {
        params.sampling.temp = req.temperature();
    }
    if (req.repeat_penalty() > 0.0f) {
        params.sampling.penalty_repeat = req.repeat_penalty();
    }
    if (req.frequency_penalty() > 0.0f) {
        params.sampling.penalty_freq = req.frequency_penalty();
    }
    if (req.presence_penalty() != 0.0f) {
        params.sampling.penalty_present = req.presence_penalty();
    }
    if (req.seed() != 0) {
        params.sampling.seed = req.seed();
    }

    for (const auto & s : req.stop()) {
        params.antiprompt.push_back(s);
    }

    return params;
}

static task_params task_params_from_chat_request(
    const llama::grpc::ChatCompleteRequest & req,
    const common_params & params_base,
    int32_t n_ctx_slot)
{
    task_params params;
    apply_sampling_defaults(params, params_base);

    params.stream = true;

    if (req.n_predict() != 0) {
        params.n_predict = req.n_predict();
    }

    if (req.top_k() != 0) {
        params.sampling.top_k = req.top_k();
    }
    if (req.top_p() > 0.0f) {
        params.sampling.top_p = req.top_p();
    }
    if (req.min_p() > 0.0f) {
        params.sampling.min_p = req.min_p();
    }
    if (req.temperature() > 0.0f) {
        params.sampling.temp = req.temperature();
    }
    if (req.repeat_penalty() > 0.0f) {
        params.sampling.penalty_repeat = req.repeat_penalty();
    }
    if (req.frequency_penalty() > 0.0f) {
        params.sampling.penalty_freq = req.frequency_penalty();
    }
    if (req.presence_penalty() != 0.0f) {
        params.sampling.penalty_present = req.presence_penalty();
    }
    if (req.seed() != 0) {
        params.sampling.seed = req.seed();
    }

    for (const auto & s : req.stop()) {
        params.antiprompt.push_back(s);
    }

    return params;
}

//
// Health - returns immediately, no task queue needed
//

grpc::Status LlamaServiceImpl::Health(
    grpc::ServerContext*,
    const llama::grpc::HealthRequest*,
    llama::grpc::HealthResponse* response)
{
    response->set_ok(true);
    response->set_status("ok");
    return grpc::Status::OK;
}

//
// Tokenize - uses vocab directly (read-only, safe from any thread after model load)
//

grpc::Status LlamaServiceImpl::Tokenize(
    grpc::ServerContext*,
    const llama::grpc::TokenizeRequest* request,
    llama::grpc::TokenizeResponse* response)
{
    llama_context * ctx = ctx_server_.get_llama_context();
    if (!ctx) {
        return grpc::Status(grpc::UNAVAILABLE, "model is sleeping or not loaded");
    }
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    if (!vocab) {
        return grpc::Status(grpc::INTERNAL, "vocab not available");
    }

    const std::string & content = request->content();
    bool add_special   = request->add_special();
    bool parse_special = request->parse_special();

    llama_tokens tokens = common_tokenize(vocab, content, add_special, parse_special);
    for (llama_token t : tokens) {
        response->add_tokens(t);
    }

    return grpc::Status::OK;
}

//
// Detokenize
//

grpc::Status LlamaServiceImpl::Detokenize(
    grpc::ServerContext*,
    const llama::grpc::DetokenizeRequest* request,
    llama::grpc::DetokenizeResponse* response)
{
    llama_context * ctx = ctx_server_.get_llama_context();
    if (!ctx) {
        return grpc::Status(grpc::UNAVAILABLE, "model is sleeping or not loaded");
    }
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    if (!vocab) {
        return grpc::Status(grpc::INTERNAL, "vocab not available");
    }

    llama_tokens tokens;
    tokens.reserve(request->tokens_size());
    for (int i = 0; i < request->tokens_size(); i++) {
        tokens.push_back(request->tokens(i));
    }

    std::string text = tokens_to_str(vocab, tokens);
    response->set_text(text);

    return grpc::Status::OK;
}

//
// Embeddings - uses CLI task path
//

grpc::Status LlamaServiceImpl::Embeddings(
    grpc::ServerContext* grpc_ctx,
    const llama::grpc::EmbeddingsRequest* request,
    llama::grpc::EmbeddingsResponse* response)
{
    if (grpc_ctx->IsCancelled()) {
        return grpc::Status::CANCELLED;
    }

    auto rd = ctx_server_.get_response_reader();

    server_task task(SERVER_TASK_TYPE_EMBEDDING);
    task.id       = rd.get_new_id();
    task.cli      = true;
    task.cli_prompt = request->content();
    task.cli_files  = extract_images(request->images());
    task.params.embd_normalize = params_.embd_normalize;

    rd.post_task(std::move(task), false);

    auto all_results = rd.wait_for_all([grpc_ctx]() {
        return grpc_ctx->IsCancelled();
    });

    if (all_results.is_terminated) {
        return grpc::Status::CANCELLED;
    }
    if (all_results.error) {
        json err = all_results.error->to_json();
        return grpc::Status(
            grpc::INTERNAL,
            err.value("message", "unknown error"));
    }

    // Extract embedding from first result
    if (all_results.results.empty()) {
        return grpc::Status(grpc::INTERNAL, "no embedding result");
    }

    auto * embd_res = dynamic_cast<server_task_result_embd*>(all_results.results[0].get());
    if (!embd_res || embd_res->embedding.empty()) {
        return grpc::Status(grpc::INTERNAL, "invalid embedding result");
    }

    for (float v : embd_res->embedding[0]) {
        response->add_embedding(v);
    }

    return grpc::Status::OK;
}

//
// Complete - streaming text completion
//

grpc::Status LlamaServiceImpl::Complete(
    grpc::ServerContext* grpc_ctx,
    const llama::grpc::CompleteRequest* request,
    grpc::ServerWriter<llama::grpc::CompletionChunk>* writer)
{
    if (grpc_ctx->IsCancelled()) {
        return grpc::Status::CANCELLED;
    }

    auto rd = ctx_server_.get_response_reader();

    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id        = rd.get_new_id();
    task.cli       = true;
    task.cli_prompt = request->enable_thinking()
        ? request->prompt() + "\n<|im_start|>think\n"
        : request->prompt();
    task.cli_files  = extract_images(request->images());

    task.params = task_params_from_complete_request(*request, params_, params_.n_ctx);

    rd.post_task(std::move(task), false);

    auto should_stop = [grpc_ctx]() { return grpc_ctx->IsCancelled(); };

    auto write_chunk = [&](server_task_result * result,
                           llama::grpc::CompletionChunk & chunk,
                           grpc::ServerWriter<llama::grpc::CompletionChunk> * writer,
                           bool & is_final) {
        is_final = false;
        auto * partial = dynamic_cast<server_task_result_cmpl_partial*>(result);
        if (partial) {
            chunk.set_text(partial->content);
            chunk.set_stop(false);
            chunk.set_tokens_evaluated(partial->n_prompt_tokens);
            chunk.set_tokens_predicted(partial->n_decoded);
            return true;
        }
        auto * final_res = dynamic_cast<server_task_result_cmpl_final*>(result);
        if (final_res) {
            chunk.set_text(final_res->content);
            chunk.set_stop(true);
            switch (final_res->stop) {
                case STOP_TYPE_EOS:  chunk.set_stop_reason("eos");   break;
                case STOP_TYPE_WORD: chunk.set_stop_reason("stop");  break;
                case STOP_TYPE_LIMIT:chunk.set_stop_reason("length");break;
                default:             chunk.set_stop_reason("");      break;
            }
            chunk.set_tokens_evaluated(final_res->n_prompt_tokens);
            chunk.set_tokens_predicted(final_res->n_decoded);
            chunk.set_decode_ms(
                final_res->timings.predicted_ms > 0
                ? (float)(final_res->timings.predicted_ms)
                : 0.0f);
            is_final = true;
            return true;
        }
        return false;
    };

    bool is_final = false;

    // Process all results including the first one
    // (llama-server sends the first result as part of the stream too)
    for (int i = 0; ; i++) {
        server_task_result_ptr result;
        if (i == 0) {
            result = rd.next(should_stop);
        } else if (rd.has_next()) {
            result = rd.next(should_stop);
        } else {
            break;
        }

        if (!result) {
            return grpc::Status::CANCELLED;
        }
        if (result->is_error()) {
            json err = result->to_json();
            return grpc::Status(grpc::INTERNAL,
                err.value("message", "unknown error"));
        }

        llama::grpc::CompletionChunk chunk;
        if (!write_chunk(result.get(), chunk, writer, is_final)) {
            break;
        }
        if (!writer->Write(chunk)) {
            break;
        }
        if (is_final) {
            break;
        }
    }

    return grpc::Status::OK;
}

//
// ChatComplete - streaming chat completion with multimodal support
//

grpc::Status LlamaServiceImpl::ChatComplete(
    grpc::ServerContext* grpc_ctx,
    const llama::grpc::ChatCompleteRequest* request,
    grpc::ServerWriter<llama::grpc::ChatChunk>* writer)
{
    if (grpc_ctx->IsCancelled()) {
        return grpc::Status::CANCELLED;
    }

    auto rd = ctx_server_.get_response_reader();

    std::vector<raw_buffer> all_images = extract_images(request->images());

    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id        = rd.get_new_id();
    task.cli       = true;
    task.cli_prompt = request->enable_thinking()
        ? request->prompt() + "\n<|im_start|>think\n"
        : request->prompt();
    task.cli_files  = std::move(all_images);

    task.params = task_params_from_chat_request(*request, params_, params_.n_ctx);
    task.params.res_type = TASK_RESPONSE_TYPE_NONE;

    rd.post_task(std::move(task), false);

    auto should_stop = [grpc_ctx]() { return grpc_ctx->IsCancelled(); };

    auto write_chunk = [&](server_task_result * result,
                           llama::grpc::ChatChunk & chunk,
                           grpc::ServerWriter<llama::grpc::ChatChunk> * writer,
                           bool & is_final) {
        is_final = false;
        auto * partial = dynamic_cast<server_task_result_cmpl_partial*>(result);
        if (partial) {
            chunk.set_delta_content(partial->content);
            chunk.set_tokens_predicted(partial->n_decoded);
            return true;
        }
        auto * final_res = dynamic_cast<server_task_result_cmpl_final*>(result);
        if (final_res) {
            chunk.set_delta_content(final_res->content);
            switch (final_res->stop) {
                case STOP_TYPE_EOS:  chunk.set_finish_reason("eos");   break;
                case STOP_TYPE_WORD: chunk.set_finish_reason("stop");  break;
                case STOP_TYPE_LIMIT:chunk.set_finish_reason("length");break;
                default:             chunk.set_finish_reason("");      break;
            }
            chunk.set_tokens_predicted(final_res->n_decoded);
            chunk.set_decode_ms(
                final_res->timings.predicted_ms > 0
                ? (float)(final_res->timings.predicted_ms)
                : 0.0f);
            is_final = true;
            return true;
        }
        return false;
    };

    bool is_final = false;

    // Process all results including the first one
    for (int i = 0; ; i++) {
        server_task_result_ptr result;
        if (i == 0) {
            result = rd.next(should_stop);
        } else if (rd.has_next()) {
            result = rd.next(should_stop);
        } else {
            break;
        }

        if (!result) {
            return grpc::Status::CANCELLED;
        }
        if (result->is_error()) {
            json err = result->to_json();
            return grpc::Status(grpc::INTERNAL,
                err.value("message", "unknown error"));
        }

        llama::grpc::ChatChunk chunk;
        if (!write_chunk(result.get(), chunk, writer, is_final)) {
            break;
        }
        if (!writer->Write(chunk)) {
            break;
        }
        if (is_final) {
            break;
        }
    }

    return grpc::Status::OK;
}

//
// Server lifecycle
//

bool LlamaServiceImpl::start() {
    std::string addr = "0.0.0.0:" + std::to_string(port_);
    SRV_INF("starting llama-grpc server on %s\n", addr.c_str());

    grpc::ServerBuilder builder;
    builder.AddListeningPort(addr, grpc::InsecureServerCredentials());
    builder.RegisterService(this);
    builder.SetMaxSendMessageSize(64 * 1024 * 1024);   // 64 MB
    builder.SetMaxReceiveMessageSize(64 * 1024 * 1024);

    server_ = builder.BuildAndStart();
    if (!server_) {
        SRV_ERR("failed to start gRPC server on %s\n", addr.c_str());
        return false;
    }

    SRV_INF("llama-grpc server listening on %s\n", addr.c_str());
    return true;
}

void LlamaServiceImpl::stop() {
    if (server_) {
        SRV_INF("%s", "shutting down llama-grpc server\n");
        server_->Shutdown();
    }
}

//
// Entry point
//

int llama_grpc(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    // Default gRPC port
    if (params.port == 8080) {
        params.port = 9001;
    }

    int grpc_port = params.port;

    // Validate batch size for embeddings
    if (params.embedding && params.n_batch > params.n_ubatch) {
        SRV_WRN("embeddings enabled with n_batch (%d) > n_ubatch (%d)\n",
                params.n_batch, params.n_ubatch);
        SRV_WRN("setting n_batch = n_ubatch = %d\n", params.n_ubatch);
        params.n_batch = params.n_ubatch;
    }

    if (params.n_parallel < 0) {
        params.n_parallel = 4;
        params.kv_unified = true;
    }

    if (params.model_alias.empty() && !params.model.name.empty()) {
        params.model_alias.insert(params.model.name);
    }

    server_context ctx_server;
    LlamaServiceImpl service(ctx_server, params, grpc_port);

    // Signal handling (after server creation, before model load)
    auto clean_up = [&]() {
        service.stop();
        ctx_server.terminate();
        llama_backend_free();
    };

    shutdown_handler = [&](int) {
        ctx_server.terminate();
    };

#if defined(__unix__) || (defined(__APPLE__) && defined(__MACH__))
    struct sigaction sigint_action;
    sigint_action.sa_handler = signal_handler;
    sigemptyset(&sigint_action.sa_mask);
    sigint_action.sa_flags = 0;
    sigaction(SIGINT, &sigint_action, NULL);
    sigaction(SIGTERM, &sigint_action, NULL);
#elif defined(_WIN32)
    auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
        return (ctrl_type == CTRL_C_EVENT) ? (signal_handler(SIGINT), true) : false;
    };
    SetConsoleCtrlHandler(
        reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif

    // Start gRPC server before model loading (for health checks)
    if (!service.start()) {
        clean_up();
        return 1;
    }

    // Set media marker for multimodal images (can be overridden via env var)
    setenv("LLAMA_MEDIA_MARKER", "<__media__>", 0);
    SRV_INF("media_marker: %s\n", getenv("LLAMA_MEDIA_MARKER"));

    // Load model
    SRV_INF("%s", "loading model\n");
    if (!ctx_server.load_model(params)) {
        clean_up();
        SRV_ERR("%s", "exiting due to model loading error\n");
        return 1;
    }
    SRV_INF("%s", "model loaded\n");

    // Start inference loop (blocks main thread)
    ctx_server.start_loop();

    clean_up();

    auto * ll_ctx = ctx_server.get_llama_context();
    if (ll_ctx != nullptr) {
        common_memory_breakdown_print(ll_ctx);
    }

    return 0;
}
