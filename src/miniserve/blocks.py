"""Bookkeeping for the paged KV cache.

The cache is one big tensor cut into fixed-size blocks, like pages of memory in an operating
system. A sequence owns a list of block ids (its page table), so its blocks can be anywhere and
no memory is reserved for tokens it may never generate.

This module only decides *which* block holds what. It never touches a tensor.
"""

import hashlib
from array import array
from collections import OrderedDict

# Padding positions need somewhere to write. They all go to block 0, which nobody reads.
SCRATCH_BLOCK = 0


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int, prefix_caching: bool = True):
        if num_blocks < 2:
            raise ValueError("need at least one block besides the scratch block")
        self.block_size = block_size
        self.capacity = num_blocks - 1
        self.prefix_caching = prefix_caching
        self.refs = [0] * num_blocks
        # Unused blocks, least recently used first. A free block may still hold a cached prefix:
        # its contents stay valid until the block is handed out again.
        self.free: OrderedDict[int, None] = OrderedDict.fromkeys(range(1, num_blocks))
        self.block_by_key: dict[bytes, int] = {}
        self.key_by_block: dict[int, bytes] = {}

    def blocks_for(self, num_tokens: int) -> int:
        return -(-num_tokens // self.block_size)

    @property
    def num_free(self) -> int:
        return len(self.free)

    @property
    def usage(self) -> float:
        return 1 - self.num_free / self.capacity

    def allocate(self) -> int | None:
        """Take the least recently used free block, or return None if memory is full."""
        if not self.free:
            return None
        block, _ = self.free.popitem(last=False)
        key = self.key_by_block.pop(block, None)
        if key is not None:
            del self.block_by_key[key]
        self.refs[block] = 1
        return block

    def share(self, block: int) -> None:
        """Add one more user to a block that holds a cached prefix."""
        if self.refs[block] == 0:
            del self.free[block]
        self.refs[block] += 1

    def release(self, blocks: list[int]) -> None:
        """Drop one user from each block.

        Blocks are released last to first. A prefix is only useful from its start, so the tail
        should be the first part to be evicted.
        """
        for block in reversed(blocks):
            self.refs[block] -= 1
            if self.refs[block] == 0:
                self.free[block] = None

    # Prefix caching

    def key(self, parent: bytes, tokens: list[int]) -> bytes:
        """Name a full block by its tokens and everything before them.

        Attention makes each cached value depend on all earlier tokens, so two blocks with equal
        tokens are interchangeable only if their whole prefixes are equal too.
        """
        return hashlib.sha256(parent + array("q", tokens).tobytes()).digest()

    def register(self, block: int, key: bytes) -> None:
        """Make a filled block findable. The first block with a given content wins."""
        if self.prefix_caching and key not in self.block_by_key:
            self.block_by_key[key] = block
            self.key_by_block[block] = key

    def match(self, tokens: list[int]) -> tuple[list[int], list[bytes]]:
        """Find the longest cached prefix of `tokens`, in whole blocks.

        The last token is never matched. It has to go through the model, because its output is
        what predicts the next token.
        """
        blocks: list[int] = []
        keys: list[bytes] = []
        if not self.prefix_caching:
            return blocks, keys
        parent = b""
        for end in range(self.block_size, len(tokens), self.block_size):
            parent = self.key(parent, tokens[end - self.block_size : end])
            block = self.block_by_key.get(parent)
            if block is None:
                break
            blocks.append(block)
            keys.append(parent)
        return blocks, keys
