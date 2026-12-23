"""Command line: load a model and serve it."""

import argparse
from pathlib import Path

import torch
import uvicorn
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from .api import create_app
from .config import EngineConfig
from .engine import Engine
from .model import Transformer

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}


def parse_args() -> argparse.Namespace:
    d = EngineConfig()
    p = argparse.ArgumentParser(prog="miniserve", description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen3-0.6B", help="Hugging Face id or local folder")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=DTYPES, help="default: bfloat16 on GPU, float32 on CPU")
    p.add_argument("--max-batch", type=int, default=d.max_batch)
    p.add_argument("--max-seq-len", type=int, default=d.max_seq_len)
    p.add_argument("--num-blocks", type=int, default=d.num_blocks, help="KV cache size in blocks")
    p.add_argument("--block-size", type=int, default=d.block_size, help="tokens per block")
    p.add_argument("--prefill-budget", type=int, default=d.prefill_budget)
    p.add_argument("--no-prefix-caching", action="store_true")
    p.add_argument("--static-batching", action="store_true", help="for benchmark comparisons")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    path = args.model
    if not Path(path).is_dir():
        path = snapshot_download(
            path, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"]
        )
    dtype = DTYPES[args.dtype or ("bfloat16" if args.device.startswith("cuda") else "float32")]
    config = EngineConfig(
        block_size=args.block_size,
        num_blocks=args.num_blocks,
        max_batch=args.max_batch,
        max_seq_len=args.max_seq_len,
        prefill_budget=args.prefill_budget,
        prefix_caching=not args.no_prefix_caching,
        continuous=not args.static_batching,
    )
    engine = Engine(Transformer.from_dir(path, args.device, dtype), config)
    cache_mb = sum(t.nbytes for t in engine.cache.keys + engine.cache.values) / 2**20
    print(
        f"{args.model} on {args.device} ({dtype}), KV cache {cache_mb:.0f} MiB "
        f"for {engine.blocks.capacity * config.block_size} tokens"
    )
    app = create_app(engine, AutoTokenizer.from_pretrained(path), args.model)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
