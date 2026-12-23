"""Model and engine settings."""

import json
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_MODELS = ("llama", "qwen2", "qwen3")


@dataclass(frozen=True)
class ModelConfig:
    """The parts of a Hugging Face config.json that the forward pass needs."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    norm_eps: float
    rope_theta: float
    max_position: int
    tie_embeddings: bool
    qkv_bias: bool
    qk_norm: bool
    eos_token_ids: tuple[int, ...]

    @classmethod
    def from_dir(cls, path: str | Path) -> "ModelConfig":
        path = Path(path)
        raw = json.loads((path / "config.json").read_text())
        kind = raw["model_type"]
        if kind not in SUPPORTED_MODELS:
            raise ValueError(f"model_type {kind!r} is not supported; use one of {SUPPORTED_MODELS}")

        # Newer Transformers releases write the rotary settings as one "rope_parameters" object.
        rope = raw.get("rope_parameters") or raw.get("rope_scaling") or {}
        rope_type = rope.get("rope_type", rope.get("type", "default"))
        if rope_type != "default":
            raise ValueError(f"rotary scaling {rope_type!r} is not supported")
        if raw.get("use_sliding_window"):
            raise ValueError("sliding window attention is not supported")
        if raw.get("mlp_bias") or (kind != "qwen2" and raw.get("attention_bias")):
            raise ValueError("bias in the MLP or in Llama/Qwen3 attention is not supported")

        # generation_config.json can list more stop tokens than config.json does.
        eos = raw.get("eos_token_id")
        generation = path / "generation_config.json"
        if generation.exists():
            eos = json.loads(generation.read_text()).get("eos_token_id", eos)
        if eos is None:
            eos = []
        elif isinstance(eos, int):
            eos = [eos]

        heads = raw["num_attention_heads"]
        return cls(
            vocab_size=raw["vocab_size"],
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            num_layers=raw["num_hidden_layers"],
            num_heads=heads,
            num_kv_heads=raw.get("num_key_value_heads") or heads,
            head_dim=raw.get("head_dim") or raw["hidden_size"] // heads,
            norm_eps=raw["rms_norm_eps"],
            rope_theta=raw.get("rope_theta") or rope.get("rope_theta", 10_000.0),
            max_position=raw["max_position_embeddings"],
            tie_embeddings=raw.get("tie_word_embeddings", False),
            qkv_bias=kind == "qwen2",
            qk_norm=kind == "qwen3",
            eos_token_ids=tuple(eos),
        )


@dataclass(frozen=True)
class EngineConfig:
    """Limits and switches for the scheduler and the KV cache."""

    block_size: int = 16  # tokens per KV cache block
    num_blocks: int = 1024  # size of the KV cache, in blocks
    max_batch: int = 32  # sequences that may run at once
    max_seq_len: int = 4096  # prompt plus output, per request
    prefill_budget: int = 512  # prompt tokens (padding included) processed per step
    prefix_caching: bool = True
    # False gives old-style static batching: a new batch starts only when the last one has
    # completely finished. It exists so the benchmark can show what continuous batching buys.
    continuous: bool = True
