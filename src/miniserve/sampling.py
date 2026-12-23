"""Turn logits into token ids, for a whole batch at once."""

import torch
from torch import Tensor

from .scheduler import Sequence


def sample(logits: Tensor, seqs: list[Sequence]) -> list[int]:
    """Pick the next token of each sequence. Row `i` of `logits` belongs to `seqs[i]`."""
    greedy = logits.argmax(-1)
    if all(seq.params.temperature == 0 for seq in seqs):
        return greedy.tolist()

    def column(values, dtype=torch.float32) -> Tensor:
        return torch.tensor(values, device=logits.device, dtype=dtype)[:, None]

    vocab = logits.shape[-1]
    params = [seq.params for seq in seqs]
    # Greedy rows get a harmless temperature here and are put back at the end.
    temperature = column([p.temperature or 1.0 for p in params])
    top_p = column([p.top_p for p in params])
    top_k = column([p.top_k or vocab for p in params], torch.int64)
    draw = column([seq.rng.random() if seq.params.temperature else 0.0 for seq in seqs])

    ordered, ids = (logits.float() / temperature).sort(-1, descending=True)
    rank = torch.arange(vocab, device=logits.device)
    probs = ordered.masked_fill(rank >= top_k, -torch.inf).softmax(-1)
    # Keep a token if the ones above it have not reached top_p yet. The best is always kept.
    before = probs.cumsum(-1) - probs
    probs = probs.masked_fill((before >= top_p) & (rank > 0), 0.0)

    # Inverse transform sampling: walk up the cumulative sum until it passes the random draw.
    cumulative = probs.cumsum(-1)
    choice = torch.searchsorted(cumulative, draw * cumulative[:, -1:], right=True)
    # Rounding can push the draw onto the total. Fall back to the last token that was kept.
    choice = torch.minimum(choice, (probs > 0).sum(-1, keepdim=True) - 1)
    sampled = ids.gather(-1, choice)[:, 0]
    return torch.where(
        temperature.new_tensor([p.temperature == 0 for p in params]).bool(), greedy, sampled
    ).tolist()
