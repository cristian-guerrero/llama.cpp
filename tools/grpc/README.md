# llama-grpc

Servidor gRPC para inferencia de LLMs con llama.cpp. Alternativa a `llama-server` usando
**Protobuf + gRPC** en lugar de HTTP/1.1 + JSON + SSE.

## Requisitos

- **CMake 3.14+**
- **Compilador C++17** (GCC 11+, Clang 14+, MSVC 2022+)
- **gRPC + Protobuf** instalados en el sistema

### Dependencias del sistema

**Linux (Debian/Ubuntu):**
```bash
sudo apt install build-essential cmake git
sudo apt install libgrpc++-dev libprotobuf-dev protobuf-compiler-grpc
```

**Windows (Vulkan + MSVC):**
```bash
# 1. Instalar Vulkan SDK: https://vulkan.lunarg.com/
# 2. En VS Developer Prompt:
vcpkg install grpc protobuf --triplet x64-windows
```

### Backend Vulkan (recomendado, cross-platform)

Vulkan funciona tanto en Linux como en Windows con el mismo binario.

**Linux:**
```bash
sudo apt install vulkan-tools libvulkan-dev
sudo apt install glslc
sudo apt install spirv-headers glslang-tools
```

**Windows:**
```bash
# Ya incluido en el Vulkan SDK
```

## Compilación

### Linux (Vulkan)

```bash
cmake -B build \
    -DLLAMA_BUILD_GRPC=ON \
    -DGGML_VULKAN=ON \
    -DCMAKE_BUILD_TYPE=Release

cmake --build build --target llama-grpc --parallel $(nproc)
```

### Windows (Vulkan + MSVC)

```powershell
# En "Developer Command Prompt for VS 2022"
cmake -B build `
    -DLLAMA_BUILD_GRPC=ON `
    -DGGML_VULKAN=ON `
    -DCMAKE_BUILD_TYPE=Release `
    -DCMAKE_TOOLCHAIN_FILE=<ruta-a-vcpkg>\scripts\buildsystems\vcpkg.cmake

cmake --build build --target llama-grpc --config Release --parallel
```

### macOS (Metal)

```bash
cmake -B build \
    -DLLAMA_BUILD_GRPC=ON \
    -DGGML_METAL=ON \
    -DCMAKE_BUILD_TYPE=Release

cmake --build build --target llama-grpc --parallel $(sysctl -n hw.ncpu)
```

### Sin backend específico (CPU)

```bash
cmake -B build -DLLAMA_BUILD_GRPC=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-grpc --parallel $(nproc)
```

## Uso

### Uso básico (completions)

```bash
./build/bin/llama-grpc \
    -m models/qwen2.5-7b.gguf \
    --ctx-size 4096 \
    --batch-size 2048 \
    --ubatch-size 2048 \
    --n-gpu-layers 99 \
    -fa on
```

### Uso con embeddings + multimodal

```bash
./build/bin/llama-grpc \
    -m models/llava-v1.6-7b.gguf \
    --mmproj models/llava-v1.6-7b-mmproj.gguf \
    --embedding \
    --pooling mean \
    --batch-size 2048 \
    --ubatch-size 2048 \
    --ctx-size 4096 \
    --n-gpu-layers 99 \
    -fa on \
    --cram 0
```

### Parámetros disponibles

| Parámetro | Descripción |
|---|---|
| `-m, --model <file>` | Ruta al modelo GGUF |
| `--mmproj <file>` | Proyector multimodal (para modelos LLaVA/vision) |
| `--embedding` | Habilita el modo embeddings |
| `--pooling <type>` | Tipo de pooling: `mean`, `cls`, `rank`, `none` (def: `mean`) |
| `--batch-size <n>` | Tamaño del batch de procesamiento (def: `2048`) |
| `--ubatch-size <n>` | Tamaño del microbatch (def: `2048`) |
| `--ctx-size <n>` | Tamaño del contexto (def: `512`) |
| `--n-gpu-layers <n>` | Número de capas en GPU (-1 = todas, def: `0`) |
| `-fa, --flash-attn <on/off>` | Flash attention (def: `off`) |
| `--cram <0/1>` | Deshabilita el continuous batching (def: `1`) |
| `-ngl, --n-gpu-layers` | Capas a descargar en GPU |
| `-p, --port <port>` | Puerto gRPC (def: `9001`) |
| `-np, --n-parallel <n>` | Número de slots paralelos (def: `4`) |

## Endpoints gRPC

### `llama.grpc.LlamaService`

| RPC | Tipo | Descripción |
|---|---|---|
| `Health` | Unary | Health check del servidor |
| `Tokenize` | Unary | Convierte texto a tokens |
| `Detokenize` | Unary | Convierte tokens a texto |
| `Embeddings` | Unary | Obtiene embeddings de un texto (con imágenes) |
| `Complete` | Server-streaming | Text completion con streaming |
| `ChatComplete` | Server-streaming | Chat completion con soporte multimodal |

### Ejemplo de uso con `grpcurl`

```bash
# Health check
grpcurl -plaintext localhost:9001 llama.grpc.LlamaService/Health

# Tokenize
grpcurl -plaintext -d '{"content": "Hello world"}' \
    localhost:9001 llama.grpc.LlamaService/Tokenize

# Embeddings
grpcurl -plaintext -d '{"content": "gato negro"}' \
    localhost:9001 llama.grpc.LlamaService/Embeddings

# Completions (streaming)
grpcurl -plaintext -d '{"prompt":"The meaning of life is","n_predict":50}' \
    localhost:9001 llama.grpc.LlamaService/Complete

# Chat completion (prompt must be pre-rendered with chat template)
# Ejemplo: "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
grpcurl -plaintext -d '{
    "prompt": "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n",
    "n_predict": 100
}' \
    localhost:9001 llama.grpc.LlamaService/ChatComplete

# Chat completion con imagen (multimodal)
grpcurl -plaintext -d '{
    "prompt": "<|im_start|>user\nDescribe esta imagen<|im_end|>\n<|im_start|>assistant\n",
    "images": [{"data":"'$(base64 -w0 foto.jpg)'","mime_type":"image/jpeg"}],
    "n_predict": 200
}' \
    localhost:9001 llama.grpc.LlamaService/ChatComplete
```

### Ejemplo con cliente Python

```python
import grpc
import llama_pb2
import llama_pb2_grpc

channel = grpc.insecure_channel("localhost:9001")
stub = llama_pb2_grpc.LlamaServiceStub(channel)

# Embeddings
resp = stub.Embeddings(llama_pb2.EmbeddingsRequest(content="gato negro"))
print(list(resp.embedding))

# Chat streaming (prompt pre-rendered con chat template)
prompt = "<|im_start|>user\nHola<|im_end|>\n<|im_start|>assistant\n"
req = llama_pb2.ChatCompleteRequest(
    prompt=prompt,
    n_predict=100
)
for chunk in stub.ChatComplete(req):
    print(chunk.delta_content, end="", flush=True)
```

## Notas

- **Puerto por defecto:** `9001` (diferente de `llama-server` que usa `8080`)
- **Thread safety:** los handlers de gRPC se ejecutan en el thread pool del
  servidor gRPC; la inferencia corre en el hilo principal via `start_loop()`.
- **Streaming:** `Complete` y `ChatComplete` usan server-side streaming,
  equivalente a SSE en HTTP.
- **Multimodal:** las imágenes se envían como `bytes` en los mensajes Protobuf.
  El servidor las procesa via el pipeline MTMD de llama.cpp.
