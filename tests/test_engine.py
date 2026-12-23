import random

import pytest

from miniserve.scheduler import FinishReason, SamplingParams

GREEDY = SamplingParams(max_tokens=12, temperature=0, ignore_eos=True)


def run(engine):
    while engine.scheduler.has_work:
        engine.step()


def test_new_request_joins_while_another_is_running(make_engine):
    engine = make_engine()
    long = engine.add("long", [1, 2, 3], SamplingParams(max_tokens=50, ignore_eos=True))
    for _ in range(5):
        engine.step()
    short = engine.add("short", [4, 5, 6], SamplingParams(max_tokens=2, ignore_eos=True))
    engine.step()
    engine.step()
    assert short.finish_reason is FinishReason.LENGTH
    assert long.finish_reason is None


def test_static_batching_makes_the_new_request_wait(make_engine):
    engine = make_engine(continuous=False)
    engine.add("long", [1, 2, 3], SamplingParams(max_tokens=20, ignore_eos=True))
    engine.step()
    short = engine.add("short", [4, 5, 6], SamplingParams(max_tokens=2, ignore_eos=True))
    for _ in range(19):
        engine.step()
        assert short.num_output == 0
    run(engine)
    assert short.num_output == 2


def test_static_batching_fills_the_whole_batch(make_engine):
    engine = make_engine(continuous=False, max_batch=3, prefill_budget=8)
    seqs = [engine.add(str(i), [i] * 8, GREEDY) for i in range(4)]
    for _ in range(4):
        engine.step()
    assert engine.scheduler.running == seqs[:3]


def test_long_prompt_does_not_stop_generation(make_engine):
    engine = make_engine(prefill_budget=8)
    active = engine.add("active", [1, 2, 3], SamplingParams(max_tokens=50, ignore_eos=True))
    engine.step()
    engine.add("prompt", list(range(100)), GREEDY)
    for expected in range(2, 10):
        engine.step()
        assert active.num_output == expected


def test_prefix_cache_skips_work_and_keeps_the_answer(make_engine):
    engine = make_engine()
    prompt = list(range(30))
    first = engine.generate([prompt], GREEDY)
    seq = engine.add("again", prompt, GREEDY)
    run(engine)
    assert seq.num_cached == 28  # seven full blocks of four
    assert seq.tokens[30:] == first[0]


def test_burst_with_a_shared_prefix_computes_it_once(make_engine):
    """All requests arrive before any of them has filled the cache."""
    engine = make_engine(prefill_budget=16)
    system = list(range(100, 140))
    seqs = [engine.add(str(i), [*system, i, i + 1], GREEDY) for i in range(6)]
    run(engine)
    assert [seq.num_cached for seq in seqs] == [0] + [40] * 5


def test_oldest_request_is_never_preempted(make_engine):
    engine = make_engine(num_blocks=16)
    params = SamplingParams(max_tokens=40, temperature=0, ignore_eos=True)
    seqs = [engine.add(str(i), [i] * 8, params) for i in range(4)]
    run(engine)
    assert engine.scheduler.preemptions > 0
    assert seqs[0].preemptions == 0


def test_stop_token_ends_the_sequence(make_engine, model):
    engine = make_engine()
    [output] = engine.generate([[1, 2, 3]], GREEDY)
    object.__setattr__(model.config, "eos_token_ids", (output[4],))
    try:
        seq = engine.add("x", [1, 2, 3], SamplingParams(max_tokens=12, temperature=0))
        run(engine)
    finally:
        object.__setattr__(model.config, "eos_token_ids", (258,))
    assert seq.finish_reason is FinishReason.STOP
    assert seq.tokens[3:] == output[: output.index(output[4]) + 1]


def test_seeded_sampling_does_not_depend_on_the_batch(make_engine):
    params = SamplingParams(max_tokens=16, temperature=0.9, top_p=0.95, seed=7, ignore_eos=True)
    alone = make_engine().generate([[5, 6, 7]], params)[0]
    engine = make_engine()
    seq = engine.add("a", [5, 6, 7], params)
    for i in range(5):
        engine.add(f"other{i}", [i] * (i + 2), SamplingParams(max_tokens=9, seed=i))
    run(engine)
    assert seq.tokens[3:] == alone


def test_impossible_requests_are_refused(make_engine):
    engine = make_engine(num_blocks=5)  # room for 16 tokens
    with pytest.raises(ValueError, match="empty"):
        engine.add("a", [], GREEDY)
    with pytest.raises(ValueError, match="limit is 16"):
        engine.add("b", [1] * 10, GREEDY)
    with pytest.raises(ValueError, match="token ids"):
        engine.add("c", [9999], GREEDY)


@pytest.mark.parametrize("seed", range(6))
def test_random_traffic(make_engine, seed):
    """Random arrivals, lengths, shared prefixes and cancellations, with very little memory.

    Every request must still produce exactly what it produces alone, and no block may leak.
    """
    rng = random.Random(seed)
    engine = make_engine(num_blocks=22, max_batch=5, prefill_budget=rng.choice([4, 16, 64]))
    shared = [rng.randrange(256) for _ in range(12)]
    todo = []
    for i in range(20):
        prompt = shared[: rng.choice([0, 6, 12])]
        prompt = prompt + [rng.randrange(256) for _ in range(rng.randint(1, 20))]
        params = SamplingParams(
            max_tokens=rng.randint(1, 30),
            temperature=rng.choice([0, 1.0]),
            seed=i,
            ignore_eos=True,
        )
        todo.append((prompt, params))

    seqs = []
    arrivals = list(todo)
    while arrivals or engine.scheduler.has_work:
        if arrivals and rng.random() < 0.4:
            seqs.append(engine.add(str(len(seqs)), *arrivals.pop(0)))
        if seqs and rng.random() < 0.02:
            engine.abort(rng.choice(seqs))
        engine.step()
        in_use = {b for s in engine.scheduler.running for b in s.blocks}
        assert len(in_use) + engine.blocks.num_free == engine.blocks.capacity

    assert engine.blocks.num_free == engine.blocks.capacity
    assert engine.scheduler.preemptions > 0
    for seq, (prompt, params) in zip(seqs, todo, strict=True):
        alone = make_engine(prefix_caching=False).generate([prompt], params)[0]
        output = seq.tokens[len(prompt) :]
        assert output == alone[: len(output)]
        if seq.finish_reason is not FinishReason.ABORT:
            assert len(output) == params.max_tokens
