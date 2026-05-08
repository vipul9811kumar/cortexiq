# LLM Inference: Core Concepts

This document covers the foundational concepts behind large language model inference.
It's also your first test document — after running `ingest.py`, try asking questions about it.

## How Token Generation Works

A language model doesn't generate full sentences at once. It generates one token at a time.
A token is roughly 3–4 characters (e.g., "running" is one token, "infrastructure" is one token).

At each step, the model:
1. Takes the entire conversation history (all previous tokens)
2. Computes attention across every token in that history
3. Outputs a probability distribution over its vocabulary (~32,000 tokens)
4. Samples or picks the highest-probability token
5. Appends it to the history and repeats

This loop continues until the model generates a stop token or hits the max token limit.

## KV Cache

The most important optimization in inference is the KV (Key-Value) cache.

During the attention computation in step 2 above, each token produces a Key vector and a Value vector.
For tokens we've already processed, we don't need to recompute these — they don't change.
The KV cache stores these vectors so the model only computes attention for the *new* token on each step.

Without KV cache: each generation step reprocesses the entire conversation — O(n²) compute per token.
With KV cache: each step only processes one new token — O(n) compute per token.

This is why longer context windows are more expensive: the KV cache grows with context length,
consuming GPU memory. A 7B model with 32K context might use 16GB just for the KV cache.

## Time-to-First-Token (TTFT) vs. Tokens Per Second

Two separate metrics govern the user experience of inference:

**TTFT (Time-to-First-Token):** How long until the first token appears. This is the "perceived latency."
It depends on: network round-trip + prefill time (processing the input prompt) + any queue wait.
The longer the input prompt, the higher the TTFT.

**Tokens/sec (throughput):** How fast tokens stream after the first one. This is a function of
GPU compute, batch size, and model size.

For interactive chat: TTFT dominates the experience.
For batch processing (e.g., document summarization): tokens/sec dominates cost.

## Continuous Batching

Naive inference servers process one request at a time: request arrives → generate full response → next request.
GPU utilization between requests is 0%.

Continuous batching (a.k.a. in-flight batching) solves this. Multiple requests share the GPU simultaneously.
When one request finishes, a new one is slotted in immediately — no idle cycles.

vLLM pioneered continuous batching for open-source models. This is why vLLM can sustain 10x higher
throughput than naive implementations under concurrent load, even with the same model and GPU.

## Quantization

Models are typically trained in FP32 (32-bit floats). Serving in FP32 is memory-wasteful.

Common quantization formats:
- **FP16 / BF16**: Half precision. Near-lossless quality. Halves memory vs FP32. Default for most serving.
- **INT8**: 8-bit integers. ~2x memory savings vs FP16. Slight quality degradation.
- **AWQ (4-bit)**: Activation-aware Weight Quantization. ~4x memory savings vs FP16. Best quality/size tradeoff for 4-bit.
- **GPTQ (4-bit)**: Older 4-bit method. Slightly lower quality than AWQ at same size.

Practical impact: a 7B model in FP16 needs ~14GB VRAM. The same model in AWQ 4-bit needs ~4GB.
This means a 4-bit quantized 7B model fits on a free Colab T4 (16GB) with room for the KV cache.

## GPU Memory Math

Rule of thumb for FP16: model parameters (billions) × 2 = approximate VRAM in GB.
- 3B model → ~6GB
- 7B model → ~14GB
- 13B model → ~26GB
- 70B model → ~140GB (needs 2× A100 80GB)

This is just the model weights. Add KV cache on top, which grows with batch size and context length.
This is why GPU memory is the primary constraint in inference, not compute.

## Retrieval-Augmented Generation (RAG)

RAG addresses a core limitation: models have a training cutoff and can't know your private documents.

The pipeline:
1. **Ingest**: Chunk documents → embed each chunk → store in a vector database
2. **Retrieve**: Embed the user's question → find the k most similar chunks by cosine similarity
3. **Generate**: Stuff the retrieved chunks into the prompt as context → let the model answer

The embedding model converts text to a dense vector (e.g., 384 dimensions for all-MiniLM-L6-v2).
Cosine similarity between vectors measures semantic closeness — "fast inference" and "low latency" are
semantically similar even though they share no words.

Chunking strategy matters. Chunks too large dilute relevance. Chunks too small lose sentence context.
A 512-character chunk with 64-character overlap is a reasonable starting point.
