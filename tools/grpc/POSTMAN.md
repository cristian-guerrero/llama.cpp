# Postman / grpcurl examples for llama-grpc

Server: `localhost:9001` (plaintext)

## Setup en Postman

1. New → gRPC Request
2. URL: `localhost:9001`
3. Import proto: `.../llama.cpp/tools/grpc/llama.proto`
4. Service: `llama.grpc.LlamaService`

Los ejemplos usan el formato de chat de Qwen (`<|im_start|>`). Si usas otro modelo, ajusta el prompt al formato que corresponda.

> 💡 Para imágenes, el marcador es **`<__media__>`** (fijo). Debe aparecer en el prompt por cada imagen.

---

## 1. Health

```json
{}
```

---

## 2. Tokenize

```json
{
  "content": "Hello world",
  "add_special": true,
  "parse_special": false
}
```

---

## 3. Detokenize

```json
{
  "tokens": [9906, 1917]
}
```

---

## 4. ChatComplete (streaming)

Postman muestra cada chunk en tiempo real.

```json
{
  "prompt": "<|im_start|>system\nEres un asistente útil y breve.<|im_end|>\n<|im_start|>user\n¿Cuál es la capital de Francia?<|im_end|>\n<|im_start|>assistant\n",
  "n_predict": 200,
  "temperature": 0.7,
  "enable_thinking": false
}
```

**Con thinking (razonamiento previo):** el modelo piensa antes de responder. Para Qwen/VL, agregá `"enable_thinking": true`.

```json
{
  "prompt": "<|im_start|>system\nEres un asistente útil.<|im_end|>\n<|im_start|>user\n¿Cuál es la capital de Francia?<|im_end|>\n<|im_start|>assistant\n",
  "n_predict": 200,
  "temperature": 0.6,
  "enable_thinking": true
}
```

**Con imagen (multimodal):** el marcador fijo es **`<__media__>`**. Ponelo en el prompt donde querés que aparezca la imagen.

```json
{
  "prompt": "<|im_start|>user\n<__media__>\nDescribe esta imagen<|im_end|>\n<|im_start|>assistant\n",
  "images": [
    {
      "data": "<base64-de-la-imagen>",
      "mime_type": "image/png"
    }
  ],
  "n_predict": 300,
  "temperature": 0.6,
  "enable_thinking": false
}
```

> 💡 Reemplazá `<base64-de-la-imagen>` con el base64 real (sin cabecera `data:image/...;base64,`). El `data` debe ser **solo el string base64**, sin `<` `>`.

---

## 5. Complete (streaming) — completion directa sin chat

```json
{
  "prompt": "The capital of France is",
  "n_predict": 50,
  "temperature": 0.7
}
```

---

## 6. Embeddings

```json
{
  "content": "gato negro",
  "normalize": true
}
```

Respuesta: un array de floats (`embedding`).

**Multimodal (texto + imagen):** igual que ChatComplete, el prompt necesita marcadores de imagen.

```json
{
  "content": "<|vision_start|><|image_pad|><|vision_end|>\nDescribe esta imagen",
  "images": [
    {
      "data": "<base64-de-la-imagen>",
      "mime_type": "image/png"
    }
  ],
  "normalize": true
}
```

---

## grpcurl (alternativa CLI)

```bash
# Health
grpcurl -plaintext localhost:9001 llama.grpc.LlamaService/Health

# Tokenize
grpcurl -plaintext -d '{"content":"Hello world"}' localhost:9001 llama.grpc.LlamaService/Tokenize

# Detokenize
grpcurl -plaintext -d '{"tokens":[9906,1917]}' localhost:9001 llama.grpc.LlamaService/Detokenize

# Chat streaming
grpcurl -plaintext -d '{
  "prompt": "<|im_start|>system\nEres un asistente útil y breve.<|im_end|>\n<|im_start|>user\n¿Cuál es la capital de Francia?<|im_end|>\n<|im_start|>assistant\n",
  "n_predict": 200
}' localhost:9001 llama.grpc.LlamaService/ChatComplete

# Embeddings
grpcurl -plaintext -d '{"content":"gato negro","normalize":true}' \
  localhost:9001 llama.grpc.LlamaService/Embeddings
```

> ⚠️ `grpcurl` no soporta streaming interactivo. Para imagen, conviene Postman o un script Python.
