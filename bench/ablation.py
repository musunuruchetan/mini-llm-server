"""Measure what each idea in the engine is worth, by switching it off.

Everything runs in one process with the same weights, so the only difference between two rows is
the setting under test. For a comparison with vLLM over HTTP, see run_gpu.sh.
"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM

from miniserve.config import EngineConfig, ModelConfig
from miniserve.engine import Engine
from miniserve.model import Transformer
from miniserve.scheduler import SamplingParams


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(int(p / 100 * len(ordered)), len(ordered) - 1)]


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def mixed_requests(count: int, scale: float, vocab: int) -> list[tuple[list[int], int]]:
    """Prompts of 16-512 tokens and outputs of 16-256, skewed towards short like real chat."""
    rng = random.Random(0)

    def length(low: int, high: int) -> int:
        return max(1, round(low * (high / low) ** rng.random() * scale))

    return [
        ([rng.randrange(1000, vocab - 1000) for _ in range(length(16, 512))], length(16, 256))
        for _ in range(count)
    ]


def serve(model, config: EngineConfig, requests, arrivals: list[float] | None = None) -> dict:
    """Run requests through the engine and time every token."""
    engine = Engine(model, config)
    arrivals = arrivals or [0.0] * len(requests)
    arrived: dict = {}
    times: dict = {}
    next_up = 0
    start = time.perf_counter()
    while next_up < len(requests) or engine.scheduler.has_work:
        now = time.perf_counter() - start
        while next_up < len(requests) and arrivals[next_up] <= now:
            prompt, output = requests[next_up]
            params = SamplingParams(max_tokens=output, temperature=0, ignore_eos=True)
            seq = engine.add(str(next_up), prompt, params)
            arrived[seq], times[seq] = arrivals[next_up], []
            next_up += 1
        if not engine.scheduler.has_work:
            time.sleep(0.0005)
            continue
        progressed = engine.step()
        now = time.perf_counter() - start
        for seq in progressed:
            times[seq].append(now)
    elapsed = time.perf_counter() - start

    first = [times[seq][0] - arrived[seq] for seq in times]
    gaps = [b - a for t in times.values() for a, b in zip(t, t[1:], strict=False)]
    output_tokens = sum(len(t) for t in times.values())
    return {
        "output_tokens_per_s": round(output_tokens / elapsed, 1),
        "seconds": round(elapsed, 2),
        "ttft_ms_p50": round(statistics.median(first) * 1000, 1),
        "ttft_ms_p99": round(percentile(first, 99) * 1000, 1),
        "itl_ms_p50": round(statistics.median(gaps) * 1000, 2),
        "itl_ms_p99": round(percentile(gaps, 99) * 1000, 2),
        "prompt_tokens_cached": engine.scheduler.cached_tokens,
        "preemptions": engine.scheduler.preemptions,
    }


@torch.inference_mode()
def transformers_generate(reference, requests, batch_size: int, device: str) -> dict:
    """The usual script: pad a batch, call generate(), wait for its longest answer."""
    sync(device)
    start = time.perf_counter()
    for i in range(0, len(requests), batch_size):
        group = requests[i : i + batch_size]
        width = max(len(prompt) for prompt, _ in group)
        ids = [[0] * (width - len(prompt)) + prompt for prompt, _ in group]
        mask = [[0] * (width - len(prompt)) + [1] * len(prompt) for prompt, _ in group]
        steps = max(output for _, output in group)
        reference.generate(
            torch.tensor(ids, device=device),
            attention_mask=torch.tensor(mask, device=device),
            min_new_tokens=steps,
            max_new_tokens=steps,
            do_sample=False,
            pad_token_id=0,
        )
    sync(device)
    elapsed = time.perf_counter() - start
    # Only tokens somebody asked for count. The rest is padding work.
    useful = sum(output for _, output in requests)
    return {"output_tokens_per_s": round(useful / elapsed, 1), "seconds": round(elapsed, 2)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--requests", type=int, default=128)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--num-blocks", type=int, default=1600)
    p.add_argument("--scale", type=float, default=1.0, help="shrink all lengths, for a quick run")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    path = snapshot_download(args.model, allow_patterns=["*.json", "*.safetensors"])
    vocab = ModelConfig.from_dir(path).vocab_size
    base = dict(num_blocks=args.num_blocks, max_batch=args.batch)
    requests = mixed_requests(args.requests, args.scale, vocab)
    results: dict[str, dict] = {}

    def record(name: str, run) -> None:
        """Keep the run with the median time, so one hiccup does not decide the result."""
        runs = sorted((run() for _ in range(args.repeats)), key=lambda r: r["seconds"])
        results[name] = runs[len(runs) // 2] | {"all_seconds": [r["seconds"] for r in runs]}
        print(f"{name:34} {json.dumps(results[name])}", flush=True)

    # 1. The baseline most people start from. It runs first, then frees its memory.
    reference = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(args.device).eval()
    transformers_generate(reference, requests[:2], 2, args.device)  # warm up
    record(
        "transformers/generate",
        lambda model=reference: transformers_generate(model, requests, args.batch, args.device),
    )

    del reference
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    model = Transformer.from_dir(path, args.device, dtype)
    serve(model, EngineConfig(**base), requests[:8])  # warm up

    # 2. Batching: all requests arrive at once.
    record(
        "batching/one-at-a-time",
        lambda: serve(
            model, EngineConfig(**base | {"max_batch": 1}), requests[: args.requests // 8]
        ),
    )
    record(
        "batching/static", lambda: serve(model, EngineConfig(**base, continuous=False), requests)
    )
    record("batching/continuous", lambda: serve(model, EngineConfig(**base), requests))

    # 3. Prefix caching: many users share one long system prompt.
    rng = random.Random(1)
    system = [rng.randrange(1000, vocab - 1000) for _ in range(round(1000 * args.scale))]
    chats = [
        (system + [rng.randrange(1000, vocab - 1000) for _ in range(20)], round(32 * args.scale))
        for _ in range(args.requests // 2)
    ]
    for on in (False, True):
        record(
            f"prefix-caching/{'on' if on else 'off'}",
            lambda on=on: serve(model, EngineConfig(**base, prefix_caching=on), chats),
        )

    # 4. Prefill budget: long prompts keep arriving while other requests are generating.
    prompt = round(1500 * args.scale)
    talkers = [
        ([rng.randrange(1000, vocab - 1000) for _ in range(20)], round(200 * args.scale))
        for _ in range(8)
    ]
    long = [([rng.randrange(1000, vocab - 1000) for _ in range(prompt)], 4) for _ in range(6)]
    arrivals = [0.0] * 8 + [0.2 + 0.15 * i for i in range(6)]
    for budget in (128, 512, 4096):
        record(
            f"prefill-budget/{budget}",
            lambda budget=budget: serve(
                model, EngineConfig(**base, prefill_budget=budget), talkers + long, arrivals
            ),
        )

    if args.out:
        device = torch.cuda.get_device_name() if args.device.startswith("cuda") else "cpu"
        setup = {"device": device, "torch": torch.__version__, "dtype": str(dtype)}
        setup |= {k: v for k, v in vars(args).items() if k != "out"}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"setup": setup, "results": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
