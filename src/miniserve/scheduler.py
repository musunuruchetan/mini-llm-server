"""Decides what the model computes on each step.

There is one rule: a sequence has `num_computed` tokens in the KV cache, and the rest of its tokens
still have to go through the model. A new prompt has many tokens left. A sequence that is
generating has exactly one: the token it just sampled. Prefill, decode, a prefix cache hit and
recovery after preemption are all the same case with different numbers.
"""

import random
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum

from .blocks import BlockManager
from .config import EngineConfig


@dataclass(frozen=True)
class SamplingParams:
    max_tokens: int = 16
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0  # 0 means no limit
    seed: int | None = None
    ignore_eos: bool = False


class FinishReason(StrEnum):
    STOP = "stop"
    LENGTH = "length"
    ABORT = "abort"


@dataclass(eq=False)
class Sequence:
    id: str
    prompt: list[int]
    params: SamplingParams
    tokens: list[int] = field(init=False)  # prompt plus everything generated so far
    blocks: list[int] = field(default_factory=list)
    block_keys: list[bytes] = field(default_factory=list)  # one per block that is full
    num_computed: int = 0
    num_cached: int = 0  # prompt tokens served from the prefix cache on first admission
    preemptions: int = 0
    finish_reason: FinishReason | None = None
    rng: random.Random = field(init=False)

    def __post_init__(self):
        self.tokens = list(self.prompt)
        # Each request has its own random stream, so the batch it lands in cannot change its draws.
        self.rng = random.Random(self.params.seed)

    @property
    def num_output(self) -> int:
        return len(self.tokens) - len(self.prompt)

    @property
    def num_remaining(self) -> int:
        return len(self.tokens) - self.num_computed


@dataclass(frozen=True)
class Chunk:
    """Run `count` tokens of `seq`, starting at `seq.num_computed`."""

    seq: Sequence
    count: int

    @property
    def samples(self) -> bool:
        """True if this chunk reaches the last token, so its output predicts a new one."""
        return self.count == self.seq.num_remaining


class Scheduler:
    def __init__(self, config: EngineConfig, blocks: BlockManager):
        self.config = config
        self.blocks = blocks
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []  # oldest first
        self.static_open = False  # used by static batching: may requests still join this batch?
        self.preemptions = 0
        self.cached_tokens = 0  # prompt tokens that prefix caching saved from being computed

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Chunk], list[Chunk]]:
        """Pick this step's work: (decode chunks, prefill chunks).

        The two groups run as separate forward passes. In one batch, every one-token decode row
        would be padded to the length of the longest prompt chunk.
        """
        # Generating sequences come first, so a long prompt cannot stop them. The prompt budget
        # caps how long they wait for the next token.
        for seq in list(self.running):
            if seq.num_remaining == 1 and seq in self.running:
                self._reserve(seq, 1)

        prefill: list[Chunk] = []
        for seq in list(self.running):
            if seq in self.running and seq.num_remaining > 1:
                count = min(seq.num_remaining, self.config.prefill_budget)
                if not self._fits_budget(prefill, count):
                    break
                if self._reserve(seq, count):
                    prefill.append(Chunk(seq, count))
        # Reserving memory can preempt a sequence that was already picked.
        prefill = [chunk for chunk in prefill if chunk.seq in self.running]

        self._admit(prefill)
        decode = [Chunk(seq, 1) for seq in self.running if seq.num_remaining == 1]
        return decode, prefill

    def _fits_budget(self, prefill: list[Chunk], count: int) -> bool:
        """Can a chunk of `count` tokens join? The first one always can."""
        # Rows are padded to the longest one, so the real cost is a rectangle.
        longest = max([count, *(chunk.count for chunk in prefill)])
        return not prefill or (len(prefill) + 1) * longest <= self.config.prefill_budget

    def _admit(self, prefill: list[Chunk]) -> None:
        """Start waiting sequences, first come first served, while memory and budget last.

        A sequence is admitted only on the step that starts its prompt. Admitting it earlier would
        look up the prefix cache too soon: in a burst of requests with the same system prompt, the
        first one would not have filled the cache yet and all of them would compute it.
        """
        if not self.config.continuous:
            if not self.running:
                self.static_open = True
            elif not self.static_open:
                return

        # Memory that running prompts will still ask for is not really free.
        promised = sum(
            self.blocks.blocks_for(len(seq.tokens)) - len(seq.blocks) for seq in self.running
        )
        while self.waiting and len(self.running) < self.config.max_batch:
            seq = self.waiting[0]
            matched, keys = self.blocks.match(seq.tokens)
            # A matched block that nobody uses sits in the free list, so using it costs one too.
            revived = sum(self.blocks.refs[block] == 0 for block in matched)
            new = self.blocks.blocks_for(len(seq.tokens)) - len(matched)
            if new + revived + promised > self.blocks.num_free:
                break
            cached = len(matched) * self.blocks.block_size
            count = min(len(seq.tokens) - cached, self.config.prefill_budget)
            if count > 1 and not self._fits_budget(prefill, count):
                return  # there is room, but not on this step

            self.waiting.popleft()
            for block in matched:
                self.blocks.share(block)
            seq.blocks, seq.block_keys, seq.num_computed = matched, keys, cached
            if seq.preemptions == 0:
                seq.num_cached = cached
                self.cached_tokens += cached
            self.running.append(seq)
            self._reserve(seq, count)  # cannot fail: the check above counted these blocks
            promised += self.blocks.blocks_for(len(seq.tokens)) - len(seq.blocks)
            if count > 1:
                prefill.append(Chunk(seq, count))
        self.static_open = False  # a static batch is now complete

    def _reserve(self, seq: Sequence, count: int) -> bool:
        """Give `seq` blocks for its next `count` tokens, preempting others if memory is full.

        Returns False if `seq` itself had to give way.
        """
        needed = self.blocks.blocks_for(seq.num_computed + count)
        while len(seq.blocks) < needed:
            block = self.blocks.allocate()
            if block is not None:
                seq.blocks.append(block)
                continue
            # The newest sequence loses its memory: it has the least work to repeat, and the
            # oldest one always moves forward, so the system cannot get stuck.
            victim = self.running[-1]
            self._preempt(victim)
            if victim is seq:
                return False
        return True

    def _preempt(self, seq: Sequence) -> None:
        """Free a sequence's memory and queue it to be recomputed. Its tokens are kept."""
        self._drop(seq)
        seq.preemptions += 1
        self.preemptions += 1
        self.waiting.appendleft(seq)

    def _drop(self, seq: Sequence) -> None:
        self.running.remove(seq)
        self.blocks.release(seq.blocks)
        seq.blocks, seq.block_keys, seq.num_computed = [], [], 0

    def advance(self, chunk: Chunk) -> None:
        """Record that a chunk is in the cache, and publish blocks that are now full."""
        seq = chunk.seq
        seq.num_computed += chunk.count
        size = self.blocks.block_size
        while (len(seq.block_keys) + 1) * size <= seq.num_computed:
            index = len(seq.block_keys)
            parent = seq.block_keys[-1] if seq.block_keys else b""
            key = self.blocks.key(parent, seq.tokens[index * size : (index + 1) * size])
            seq.block_keys.append(key)
            self.blocks.register(seq.blocks[index], key)

    def finish(self, seq: Sequence, reason: FinishReason) -> None:
        seq.finish_reason = reason
        if seq in self.running:
            self._drop(seq)
        elif seq in self.waiting:
            self.waiting.remove(seq)
