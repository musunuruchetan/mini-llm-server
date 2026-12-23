"""The engine: schedule, run the model, sample, repeat."""

import time
from dataclasses import dataclass, field

import torch

from .blocks import SCRATCH_BLOCK, BlockManager
from .config import EngineConfig
from .model import Batch, KVCache, Transformer
from .sampling import sample
from .scheduler import Chunk, FinishReason, SamplingParams, Scheduler, Sequence


@dataclass
class Stats:
    steps: int = 0
    requests: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    busy_seconds: float = 0.0
    finished: dict[str, int] = field(default_factory=dict)


class Engine:
    """Runs many sequences at once on one model. Not thread safe: use it from one thread."""

    def __init__(self, model: Transformer, config: EngineConfig):
        weight = model.embed_tokens.weight
        self.model = model
        self.config = config
        self.device = weight.device
        self.cache = KVCache(
            model.config, config.num_blocks, config.block_size, self.device, weight.dtype
        )
        self.blocks = BlockManager(config.num_blocks, config.block_size, config.prefix_caching)
        self.scheduler = Scheduler(config, self.blocks)
        self.stats = Stats()

    @property
    def max_request_tokens(self) -> int:
        """The longest prompt plus output that can always finish, even alone in memory."""
        return min(
            self.config.max_seq_len,
            self.model.config.max_position,
            self.blocks.capacity * self.config.block_size,
        )

    def check(self, prompt: list[int], params: SamplingParams) -> None:
        """Raise ValueError if a request can never be served."""
        if not prompt:
            raise ValueError("the prompt is empty")
        vocab = self.model.config.vocab_size
        if not all(0 <= token < vocab for token in prompt):
            raise ValueError(f"token ids must be between 0 and {vocab - 1}")
        total = len(prompt) + params.max_tokens
        if total > self.max_request_tokens:
            raise ValueError(
                f"this request needs {total} tokens ({len(prompt)} prompt + {params.max_tokens} "
                f"output), but the limit is {self.max_request_tokens}"
            )

    def add(self, id: str, prompt: list[int], params: SamplingParams) -> Sequence:
        self.check(prompt, params)
        seq = Sequence(id, prompt, params)
        self.scheduler.add(seq)
        self.stats.requests += 1
        self.stats.prompt_tokens += len(prompt)
        return seq

    def abort(self, seq: Sequence) -> None:
        if seq.finish_reason is None:
            self._finish(seq, FinishReason.ABORT)

    def step(self) -> list[Sequence]:
        """Run one iteration. Returns the sequences that gained a token, some now finished."""
        start = time.perf_counter()
        groups = [group for group in self.scheduler.schedule() if group]
        logits, sampled = [], []
        with torch.inference_mode():
            for group in groups:
                rows = [i for i, chunk in enumerate(group) if chunk.samples]
                output = self.model(self._batch(group), self.cache)
                if rows:
                    logits.append(output if len(rows) == len(group) else output[rows])
                    sampled += [group[i].seq for i in rows]
            tokens = sample(torch.cat(logits), sampled) if sampled else []

        for group in groups:
            for chunk in group:
                self.scheduler.advance(chunk)
        for seq, token in zip(sampled, tokens, strict=True):
            self._append(seq, token)
        self.stats.steps += 1
        self.stats.busy_seconds += time.perf_counter() - start
        return sampled

    def _append(self, seq: Sequence, token: int) -> None:
        seq.tokens.append(token)
        self.stats.output_tokens += 1
        if token in self.model.config.eos_token_ids and not seq.params.ignore_eos:
            self._finish(seq, FinishReason.STOP)
        elif seq.num_output >= seq.params.max_tokens:
            self._finish(seq, FinishReason.LENGTH)

    def _finish(self, seq: Sequence, reason: FinishReason) -> None:
        self.scheduler.finish(seq, reason)
        self.stats.finished[reason.value] = self.stats.finished.get(reason.value, 0) + 1

    def _batch(self, chunks: list[Chunk]) -> Batch:
        """Lay chunks out as one padded rectangle, with their addresses in the KV cache."""
        size = self.config.block_size
        width = max(chunk.count for chunk in chunks)
        depth = max(len(chunk.seq.blocks) for chunk in chunks)
        tokens, positions, writes, tables = [], [], [], []
        for chunk in chunks:
            seq, start, end = (
                chunk.seq,
                chunk.seq.num_computed,
                chunk.seq.num_computed + chunk.count,
            )
            pad = [0] * (width - chunk.count)
            tokens.append(seq.tokens[start:end] + pad)
            positions.append([*range(start, end), *pad])
            writes.append(
                [seq.blocks[p // size] * size + p % size for p in range(start, end)]
                + [SCRATCH_BLOCK * size] * len(pad)
            )
            tables.append(seq.blocks + [SCRATCH_BLOCK] * (depth - len(seq.blocks)))
        last = [chunk.count - 1 for chunk in chunks]
        # One transfer to the GPU per tensor; building them on the GPU would need many.
        return Batch(
            *(torch.tensor(x).to(self.device) for x in (tokens, positions, writes, tables, last))
        )

    def generate(self, prompts: list[list[int]], params: SamplingParams) -> list[list[int]]:
        """Offline use: run prompts to completion and return the generated tokens."""
        seqs = [self.add(str(i), prompt, params) for i, prompt in enumerate(prompts)]
        while self.scheduler.has_work:
            self.step()
        return [seq.tokens[len(seq.prompt) :] for seq in seqs]
