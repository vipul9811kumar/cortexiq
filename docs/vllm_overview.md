# vLLM: High-Throughput LLM Serving

vLLM is the most widely used open-source inference server for production LLM deployments.
It was created at UC Berkeley and is the basis for most enterprise self-hosted inference stacks.

## Why vLLM Exists

Before vLLM, GPU memory for the KV cache was allocated statically per request — you reserved the
maximum possible context length upfront even if the actual request used 10% of it.
This caused two problems:
1. Massive memory waste (often 60–80% of KV cache memory unused)
2. Low parallelism — fewer requests could run simultaneously

vLLM introduced **PagedAttention**, which manages KV cache memory like an OS manages RAM pages.
Memory is allocated in small blocks (pages) and only as needed. Unused pages are freed immediately.
This increases effective batch sizes 3–10x versus naive implementations.

## Core Features

**Continuous batching**: Requests are processed as a continuous stream, not in static batches.
New requests join in-flight as others complete. GPU utilization stays consistently high.

**PagedAttention**: KV cache managed in non-contiguous memory pages. Near-zero memory waste.
Also enables efficient KV cache sharing between requests with the same prefix (prefix caching).

**Prefix caching**: If multiple requests share the same system prompt, their KV cache for that
prefix is computed once and reused. Saves significant compute for high-traffic deployments.

**OpenAI-compatible API**: vLLM exposes the same `/v1/chat/completions` endpoint as OpenAI.
Any app using the OpenAI SDK can switch to vLLM by changing one line: the `base_url`.

**Quantization support**: AWQ, GPTQ, and FP8 quantized models work natively.
Load a 4-bit quantized model to fit on smaller GPUs without changing any serving code.

## Starting vLLM

```bash
# Install
pip install vllm

# Serve a model (example: Llama 3.1 8B)
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Meta-Llama-3.1-8B-Instruct \
  --port 8001

# Use it — same as OpenAI SDK
curl http://localhost:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "meta-llama/Meta-Llama-3.1-8B-Instruct",
       "messages": [{"role": "user", "content": "Hello"}],
       "stream": true}'
```

## Swapping vLLM into DocuMind

DocuMind's API layer calls the Groq API using the OpenAI SDK format.
To switch to a self-hosted vLLM instance, change one environment variable:

```bash
# Instead of Groq, point to your vLLM instance
GROQ_API_KEY=EMPTY
GROQ_MODEL=meta-llama/Meta-Llama-3.1-8B-Instruct
# Override the base URL in src/api.py to http://your-vllm-host:8001/v1
```

This is the power of the OpenAI-compatible API standard — your application code doesn't change.

## Benchmarking vLLM

The Phase 4 notebook (`notebooks/vllm_benchmark.ipynb`) covers:
1. Starting vLLM on a Colab T4 GPU
2. Load testing with concurrent requests using `asyncio`
3. Comparing throughput: 1 user vs 10 users vs 50 users
4. Comparing FP16 vs AWQ 4-bit quantization: VRAM usage, throughput, quality

Key insight from benchmarking: vLLM's throughput advantage grows with concurrency.
At 1 concurrent user, it's similar to other servers. At 50 concurrent users, it's 5–10x faster.
This is continuous batching at work.

## When NOT to Use vLLM

- **Very small deployments (1 user)**: Ollama is simpler and sufficient
- **Managed inference**: Groq/Together/Fireworks often cheaper than GPU instances at low volume
- **Smallest models (1B)**: CPU inference with Ollama may be acceptable
- **TensorRT-LLM needed**: For maximum GPU utilization on NVIDIA hardware, TensorRT-LLM beats vLLM
  on raw throughput, but operational complexity is much higher. Use vLLM first.

## GPU Requirements

| Model Size | Min GPU | Recommended |
|------------|---------|-------------|
| 3B FP16 | T4 16GB | T4 16GB |
| 7B FP16 | A10G 24GB | A10G / L4 |
| 7B AWQ 4-bit | T4 16GB | T4 16GB |
| 13B FP16 | A100 40GB | A100 40GB |
| 70B FP16 | 2× A100 80GB | H100 80GB |

For learning: a **T4 16GB** on Google Colab (free tier) or a spot instance (~$0.40/hr) handles
7B AWQ or 3B FP16 models comfortably.
