"""Our forward pass must give the same numbers as Hugging Face Transformers."""

import json

import pytest
import torch

from miniserve.config import EngineConfig, ModelConfig
from miniserve.engine import Engine
from miniserve.scheduler import SamplingParams


def random_prompts(*lengths):
    generator = torch.Generator().manual_seed(1)
    return [torch.randint(0, 257, (n,), generator=generator).tolist() for n in lengths]


@torch.inference_mode()
def test_logits_match_transformers(pair):
    reference, ours = pair
    engine = Engine(ours, EngineConfig(block_size=4, num_blocks=128, prefill_budget=1000))
    seqs = [engine.add(str(i), p, SamplingParams()) for i, p in enumerate(random_prompts(1, 7, 33))]
    # The one-token prompt lands in the decode group and the other two in the prefill group.
    for group in engine.scheduler.schedule():
        logits = engine.model(engine._batch(group), engine.cache)
        for chunk, row in zip(group, logits, strict=True):
            expected = reference(torch.tensor([chunk.seq.prompt])).logits[0, -1]
            torch.testing.assert_close(row, expected, atol=1e-4, rtol=1e-4)
    assert len(seqs) == 3


@pytest.mark.parametrize(
    "settings",
    [
        dict(),
        dict(prefill_budget=5),  # prompts split over many steps
        dict(num_blocks=24),  # too little memory, so sequences get preempted
        dict(continuous=False),
        dict(prefix_caching=False),
    ],
    ids=["default", "chunked", "low-memory", "static", "no-prefix-cache"],
)
def test_greedy_output_matches_transformers(pair, settings):
    reference, ours = pair
    prompts = random_prompts(3, 40, 17, 1, 26)
    expected = [
        reference.generate(
            torch.tensor([p]),
            attention_mask=torch.ones(1, len(p), dtype=torch.long),
            max_new_tokens=24,
            do_sample=False,
            eos_token_id=None,
            pad_token_id=0,
        )[0].tolist()[len(p) :]
        for p in prompts
    ]
    engine = Engine(ours, EngineConfig(**dict(block_size=4, num_blocks=256) | settings))
    params = SamplingParams(max_tokens=24, temperature=0, ignore_eos=True)
    assert engine.generate(prompts, params) == expected
    if "num_blocks" in settings:
        assert engine.scheduler.preemptions > 0, "the test did not cause any preemption"


def test_unsupported_models_are_refused(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gpt2"}))
    with pytest.raises(ValueError, match="not supported"):
        ModelConfig.from_dir(tmp_path)
