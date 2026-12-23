"""How often do we pick the same tokens as Hugging Face Transformers, at the precision we serve?

In 32-bit on a CPU the outputs are identical (see the tests). In 16-bit on a GPU, rounding depends
on the batch shape, so when two tokens are almost tied even one library can disagree with itself.
This script measures that noise floor too: Transformers alone against Transformers in a batch.
"""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from miniserve.config import EngineConfig
from miniserve.engine import Engine
from miniserve.model import Transformer
from miniserve.scheduler import SamplingParams

TOPICS = ["photosynthesis", "the French Revolution", "how a bicycle stays upright", "black holes"]
TOPICS += ["why the sky is blue", "binary search", "the water cycle", "inflation in economics"]
STYLES = ["Explain {} to a ten year old.", "Write a short poem about {}."]
STYLES += ["List five facts about {}.", "What do people often get wrong about {}?"]


def compare(name: str, outputs: list[list[int]], expected: list[list[int]]) -> dict:
    same = [a == b for a, b in zip(outputs, expected, strict=True)]
    prefix = [
        next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), len(b))
        for a, b in zip(outputs, expected, strict=True)
    ]
    result = {
        "identical_outputs": f"{sum(same)}/{len(same)}",
        "mean_tokens_before_first_difference": round(sum(prefix) / len(prefix), 1),
    }
    print(f"{name:44} {json.dumps(result)}", flush=True)
    return result


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--prompts", type=int, default=32)
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    path = snapshot_download(args.model, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
    dtype = getattr(torch, args.dtype)
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": style.format(topic)}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for style in STYLES
        for topic in TOPICS
    ][: args.prompts]
    ids = [tokenizer.encode(text, add_special_tokens=False) for text in prompts]

    reference = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(args.device).eval()
    options = dict(max_new_tokens=args.tokens, do_sample=False, pad_token_id=0)
    # Never stop early. (min_new_tokens would ban the stop token, which changes the text.)
    reference.generation_config.eos_token_id = None

    def generate(batch: list[list[int]]) -> list[list[int]]:
        width = max(map(len, batch))
        tokens = torch.tensor([[0] * (width - len(p)) + p for p in batch], device=args.device)
        mask = torch.tensor(
            [[0] * (width - len(p)) + [1] * len(p) for p in batch], device=args.device
        )
        return reference.generate(tokens, attention_mask=mask, **options)[:, width:].tolist()

    alone = [generate([p])[0] for p in ids]
    batched = [out for i in range(0, len(ids), 8) for out in generate(ids[i : i + 8])]
    reference = None  # free its memory

    engine = Engine(Transformer.from_dir(path, args.device, dtype), EngineConfig())
    params = SamplingParams(max_tokens=args.tokens, temperature=0, ignore_eos=True)
    ours = engine.generate(ids, params)
    results = {
        "transformers_batched_vs_alone": compare(
            "Transformers in batches vs alone", batched, alone
        ),
        "miniserve_vs_transformers_alone": compare("miniserve vs Transformers alone", ours, alone),
    }
    if args.out:
        setup = {k: str(v) for k, v in vars(args).items() if k != "out"}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"setup": setup, "results": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
