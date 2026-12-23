# mini-llm-server

A language model inference server written from scratch in PyTorch, small enough to read in one
sitting (about 1,300 lines). It has the core ideas of production servers such as vLLM:

- **Paged KV cache.** Cache memory is split into 16-token blocks, handed out as sequences grow.
- **Prefix caching.** Requests that start with the same text share blocks instead of recomputing
  them.
- **Continuous batching.** Requests join and leave the running batch at every step.
- **Chunked prefill.** Long prompts are processed in pieces, so they do not freeze other streams.
- **Preemption.** When memory runs out, the newest request gives up its blocks and is recomputed
  later.
- **OpenAI-style API.** Streaming chat and text completions that work with the official client.

The model code, cache, scheduler and sampler are all in this repository. Hugging Face libraries only
download the weights and convert between text and tokens. It runs Qwen3, Qwen2 and Llama-style
models.

To learn how it works, start with **[docs/how-it-works.md](docs/how-it-works.md)**.

## Run it

You need [uv](https://docs.astral.sh/uv/). A GPU is optional.

```bash
uv sync
uv run miniserve --model Qwen/Qwen3-0.6B     # downloads about 1.5 GB the first time
```

On Windows, PyPI's PyTorch is CPU-only. For the GPU, use WSL2 or install a CUDA build from
[pytorch.org](https://pytorch.org/get-started/locally/).

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
stream = client.chat.completions.create(
    model="Qwen/Qwen3-0.6B",
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

`GET /metrics` reports queue length, cache usage, prefix cache hits and preemptions in Prometheus
format.

## Is it correct?

A fast server that gives different answers is broken, so correctness comes first.

- In 32-bit precision on a CPU, greedy output is **identical, token for token, to Hugging Face
  Transformers** in every test: on real Qwen3-0.6B and SmolLM2-135M weights, and on small random
  Llama, Qwen2 and Qwen3 models.
- On the small models, that also holds when prompts are split into chunks, and when memory is so
  short that requests are preempted and recomputed.
- A randomized test sends mixed traffic with cancellations through a cache that is far too small.
  Every request must produce what it produces alone, and no memory block may leak.

```bash
uv run pytest -m "not weights"   # fast, no downloads
uv run pytest                    # also compares against real weights
```

## Is it fast?

<!-- results -->
GPU results are not in yet. The scripts are in [bench/](bench): `run_gpu.sh` compares this server
with vLLM using vLLM's own load generator, and `ablation.py` switches ideas off one at a time to
measure what each is worth.
<!-- /results -->

## Limits

This is a project for understanding model serving, not a replacement for vLLM.

- One GPU, one model, 16-bit or 32-bit weights. No quantization, LoRA or speculative decoding.
- The paged cache is gathered into a temporary tensor on every step. vLLM uses GPU kernels that read
  the blocks in place.
- No `n > 1`, log probabilities, penalties or tool calls. Unsupported options return an error instead
  of being ignored.
- No authentication. It listens only on localhost unless you change `--host`.

## Licence

MIT
