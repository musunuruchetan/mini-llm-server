"""The same comparison with Transformers, on real downloaded weights."""

import pytest
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from miniserve.config import EngineConfig
from miniserve.engine import Engine
from miniserve.model import Transformer
from miniserve.scheduler import SamplingParams

PROMPTS = [
    "The capital of France is",
    "Once upon a time in a small village near the river, there was",
    "def fibonacci(n):",
    "List three prime numbers:",
]


@pytest.mark.weights
@pytest.mark.parametrize("name", ["HuggingFaceTB/SmolLM2-135M-Instruct", "Qwen/Qwen3-0.6B"])
def test_real_weights_match_transformers(name):
    path = snapshot_download(name, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
    tokenizer = AutoTokenizer.from_pretrained(path)
    reference = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
    prompts = [tokenizer.encode(p) for p in PROMPTS]
    expected = [
        reference.generate(
            torch.tensor([p]),
            attention_mask=torch.ones(1, len(p), dtype=torch.long),
            max_new_tokens=24,
            do_sample=False,
        )[0].tolist()[len(p) :]
        for p in prompts
    ]
    engine = Engine(Transformer.from_dir(path), EngineConfig(num_blocks=64))
    assert engine.generate(prompts, SamplingParams(max_tokens=24, temperature=0)) == expected
