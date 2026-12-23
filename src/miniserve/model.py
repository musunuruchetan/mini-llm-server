"""The transformer: Llama, Qwen2 and Qwen3, in plain PyTorch.

Shapes use these letters:
    B  sequences in the batch        T  new tokens per sequence
    S  tokens visible in the cache   D  size of one attention head
"""

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import Tensor, nn

from .config import ModelConfig


@dataclass
class Batch:
    """One forward pass. Short rows are padded on the right."""

    tokens: Tensor  # [B, T]
    positions: Tensor  # [B, T] place of each token in its own sequence; 0 for padding
    write_index: Tensor  # [B, T] cache row each new token is stored in
    block_table: Tensor  # [B, blocks] cache blocks of each sequence, in order
    last: Tensor  # [B] column of each row's last real token


class KVCache:
    """Keys and values of every sequence, in one tensor per layer.

    Token `t` of a sequence is in block `block_table[t // block_size]`, row `t % block_size`.
    """

    def __init__(self, config: ModelConfig, num_blocks: int, block_size: int, device, dtype):
        self.block_size = block_size
        shape = (num_blocks * block_size, config.num_kv_heads, config.head_dim)
        self.keys = [
            torch.zeros(shape, device=device, dtype=dtype) for _ in range(config.num_layers)
        ]
        self.values = [torch.zeros_like(k) for k in self.keys]

    def update(self, layer: int, k: Tensor, v: Tensor, batch: Batch) -> tuple[Tensor, Tensor]:
        """Store new keys and values, then gather each sequence's full history: [B, S, heads, D].

        The gather copies memory on every step. That is the price of paging without a custom
        attention kernel; vLLM avoids it with kernels that follow the block table themselves.
        """
        index = batch.write_index.flatten()
        out = []
        for store, new in ((self.keys[layer], k), (self.values[layer], v)):
            store.index_copy_(0, index, new.flatten(0, 1))
            blocks = store.view(-1, self.block_size, *store.shape[1:])
            out.append(blocks[batch.block_table].flatten(1, 2))
        return out[0], out[1]


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(size))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        # Squares overflow or vanish easily in 16 bits, so normalize in 32.
        full = x.float()
        full = full * torch.rsqrt(full.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * full.to(x.dtype)


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotary position embedding: turn each pair of values by an angle set by the position."""
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class Attention(nn.Module):
    def __init__(self, c: ModelConfig, layer: int):
        super().__init__()
        self.layer = layer
        self.head_dim = c.head_dim
        self.kv_heads = c.num_kv_heads
        self.group = c.num_heads // c.num_kv_heads  # query heads that share one key/value head
        self.q_proj = nn.Linear(c.hidden_size, c.num_heads * c.head_dim, bias=c.qkv_bias)
        self.k_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_dim, bias=c.qkv_bias)
        self.v_proj = nn.Linear(c.hidden_size, c.num_kv_heads * c.head_dim, bias=c.qkv_bias)
        self.o_proj = nn.Linear(c.num_heads * c.head_dim, c.hidden_size, bias=False)
        self.q_norm = RMSNorm(c.head_dim, c.norm_eps) if c.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(c.head_dim, c.norm_eps) if c.qk_norm else nn.Identity()

    def forward(self, x: Tensor, rope, mask: Tensor, cache: KVCache, batch: Batch) -> Tensor:
        B, T, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(B, T, -1, self.head_dim))
        k = self.k_norm(self.k_proj(x).view(B, T, -1, self.head_dim))
        v = self.v_proj(x).view(B, T, -1, self.head_dim)
        q, k = rotate(q, *rope), rotate(k, *rope)
        k, v = cache.update(self.layer, k, v, batch)

        # Grouped-query attention. The usual code repeats K and V once per query head, which
        # copies the whole cache. Queries in a group read the same K and V, so they can instead be
        # lined up as extra query rows: [B, kv_heads, T * group, D].
        q = q.view(B, T, self.kv_heads, self.group, self.head_dim)
        q = q.permute(0, 2, 1, 3, 4).flatten(2, 3)
        out = F.scaled_dot_product_attention(q, k.transpose(1, 2), v.transpose(1, 2), mask)
        out = out.view(B, self.kv_heads, T, self.group, self.head_dim).permute(0, 2, 1, 3, 4)
        return self.o_proj(out.flatten(2))


class MLP(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, c: ModelConfig, layer: int):
        super().__init__()
        self.input_layernorm = RMSNorm(c.hidden_size, c.norm_eps)
        self.self_attn = Attention(c, layer)
        self.post_attention_layernorm = RMSNorm(c.hidden_size, c.norm_eps)
        self.mlp = MLP(c)

    def forward(self, x: Tensor, *args) -> Tensor:
        x = x + self.self_attn(self.input_layernorm(x), *args)
        return x + self.mlp(self.post_attention_layernorm(x))


class Transformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(Layer(config, i) for i in range(config.num_layers))
        self.norm = RMSNorm(config.hidden_size, config.norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    @classmethod
    def from_dir(cls, path: str | Path, device="cpu", dtype=torch.float32) -> "Transformer":
        """Load Hugging Face safetensors. The module names above match the names in the file."""
        path = Path(path)
        config = ModelConfig.from_dir(path)
        files = sorted(path.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no .safetensors files in {path}")
        weights: dict[str, Tensor] = {}
        for file in files:
            for name, tensor in load_file(file).items():
                weights[name.removeprefix("model.")] = tensor
        if config.tie_embeddings:
            weights["lm_head.weight"] = weights["embed_tokens.weight"]
        with torch.device("meta"):  # build the module without allocating memory for it
            model = cls(config)
        model.load_state_dict(weights, assign=True)
        if config.tie_embeddings:
            model.lm_head.weight = model.embed_tokens.weight
        return model.to(device=device, dtype=dtype).eval().requires_grad_(False)

    def forward(self, batch: Batch, cache: KVCache) -> Tensor:
        """Return logits for the token after each row's last one: [B, vocab]."""
        x = self.embed_tokens(batch.tokens)
        rope = self._rope(batch.positions, x.dtype)

        # A token sees itself and everything before it. Cache rows past that point hold padding or
        # leftovers from old sequences, and this one comparison hides those too.
        visible = batch.block_table.shape[1] * cache.block_size
        columns = torch.arange(visible, device=x.device)
        mask = columns <= batch.positions[:, :, None]  # [B, T, S]
        group = self.config.num_heads // self.config.num_kv_heads
        mask = mask.repeat_interleave(group, dim=1)[:, None]  # [B, 1, T * group, S]

        for layer in self.layers:
            x = layer(x, rope, mask, cache, batch)

        # The vocabulary projection is large, so apply it only where a prediction is needed.
        x = x[torch.arange(len(x), device=x.device), batch.last]
        return self.lm_head(self.norm(x))

    def _rope(self, positions: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        d = self.config.head_dim
        exponent = torch.arange(0, d, 2, device=positions.device).float() / d
        angles = positions[..., None].float() / self.config.rope_theta**exponent
        # The extra axis broadcasts over attention heads: [B, T, 1, D / 2].
        return angles.cos().to(dtype)[:, :, None], angles.sin().to(dtype)[:, :, None]
