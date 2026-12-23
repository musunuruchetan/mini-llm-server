from collections import Counter

import torch

from miniserve.sampling import sample
from miniserve.scheduler import SamplingParams, Sequence

LOGITS = torch.tensor([0.5, 0.2, 0.2, 0.1]).log()


def draw(params: SamplingParams, times: int = 4000) -> Counter:
    seqs = [Sequence(str(i), [0], params) for i in range(times)]
    for i, seq in enumerate(seqs):
        seq.rng.seed(i)
    return Counter(sample(LOGITS.expand(times, -1), seqs))


def test_frequencies_follow_the_probabilities():
    counts = draw(SamplingParams(temperature=1.0))
    for token, p in enumerate([0.5, 0.2, 0.2, 0.1]):
        assert abs(counts[token] / 4000 - p) < 0.03


def test_low_temperature_sharpens():
    # Halving the temperature squares each probability: 0.25 / (0.25 + 0.04 + 0.04 + 0.01).
    counts = draw(SamplingParams(temperature=0.5))
    assert abs(counts[0] / 4000 - 0.735) < 0.03


def test_top_k_and_top_p_cut_the_tail():
    assert set(draw(SamplingParams(top_k=1))) == {0}
    assert set(draw(SamplingParams(top_p=0.4))) == {0}
    assert set(draw(SamplingParams(top_p=0.85))) == {0, 1, 2}


def test_greedy_and_random_rows_can_share_a_batch():
    seqs = [
        Sequence("greedy", [0], SamplingParams(temperature=0)),
        Sequence("random", [0], SamplingParams(temperature=2.0, seed=3)),
    ]
    results = [sample(LOGITS.expand(2, -1), seqs) for _ in range(50)]
    assert {row[0] for row in results} == {0}
    assert len({row[1] for row in results}) > 1
