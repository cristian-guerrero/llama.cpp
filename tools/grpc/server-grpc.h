#pragma once

#include "server-context.h"
#include "server-common.h"
#include "server-task.h"
#include "server-queue.h"

#include "llama.grpc.pb.h"

#include <grpcpp/grpcpp.h>
#include <nlohmann/json.hpp>

class LlamaServiceImpl final : public llama::grpc::LlamaService::Service {
public:
    LlamaServiceImpl(server_context & ctx, const common_params & params, int port);

    // Unary
    grpc::Status Health(
        grpc::ServerContext* context,
        const llama::grpc::HealthRequest* request,
        llama::grpc::HealthResponse* response) override;

    grpc::Status Tokenize(
        grpc::ServerContext* context,
        const llama::grpc::TokenizeRequest* request,
        llama::grpc::TokenizeResponse* response) override;

    grpc::Status Detokenize(
        grpc::ServerContext* context,
        const llama::grpc::DetokenizeRequest* request,
        llama::grpc::DetokenizeResponse* response) override;

    grpc::Status Embeddings(
        grpc::ServerContext* context,
        const llama::grpc::EmbeddingsRequest* request,
        llama::grpc::EmbeddingsResponse* response) override;

    // Streaming
    grpc::Status Complete(
        grpc::ServerContext* context,
        const llama::grpc::CompleteRequest* request,
        grpc::ServerWriter<llama::grpc::CompletionChunk>* writer) override;

    grpc::Status ChatComplete(
        grpc::ServerContext* context,
        const llama::grpc::ChatCompleteRequest* request,
        grpc::ServerWriter<llama::grpc::ChatChunk>* writer) override;

    // Start the gRPC server (non-blocking, returns after server starts)
    bool start();

    // Stop the gRPC server
    void stop();

    // Get listening port
    int port() const { return port_; }

private:
    server_context & ctx_server_;
    const common_params & params_;
    int port_;

    std::unique_ptr<grpc::Server> server_;


    std::vector<raw_buffer> extract_images(
        const google::protobuf::RepeatedPtrField<llama::grpc::ImageData> & images) const;
};
