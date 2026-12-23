from miniserve.blocks import SCRATCH_BLOCK, BlockManager


def fill(manager: BlockManager, tokens: list[int]) -> list[int]:
    """Allocate and register blocks for `tokens`, as a finished computation would."""
    blocks, parent = [], b""
    for i in range(0, len(tokens), manager.block_size):
        block = manager.allocate()
        parent = manager.key(parent, tokens[i : i + manager.block_size])
        manager.register(block, parent)
        blocks.append(block)
    return blocks


def test_allocate_until_full_and_never_hand_out_the_scratch_block():
    manager = BlockManager(num_blocks=4, block_size=2)
    blocks = [manager.allocate() for _ in range(3)]
    assert SCRATCH_BLOCK not in blocks and len(set(blocks)) == 3
    assert manager.allocate() is None
    assert manager.usage == 1


def test_prefix_survives_release_and_can_be_shared():
    manager = BlockManager(num_blocks=8, block_size=2)
    blocks = fill(manager, [1, 2, 3, 4])
    manager.release(blocks)
    assert manager.num_free == 7
    matched, _ = manager.match([1, 2, 3, 4, 5])
    assert matched == blocks
    for block in matched:
        manager.share(block)
        manager.share(block)
    manager.release(matched)
    assert manager.num_free == 5, "a shared block was freed while still in use"


def test_last_token_is_never_matched():
    manager = BlockManager(num_blocks=8, block_size=2)
    blocks = fill(manager, [1, 2, 3, 4])
    assert manager.match([1, 2, 3, 4])[0] == blocks[:1]


def test_same_tokens_after_a_different_prefix_do_not_match():
    manager = BlockManager(num_blocks=8, block_size=2)
    fill(manager, [1, 2, 3, 4])
    other = fill(manager, [9, 9])
    # [3, 4] is cached, but as the continuation of [1, 2].
    assert manager.match([9, 9, 3, 4, 5])[0] == other


def test_eviction_takes_the_tail_of_a_prefix_first():
    manager = BlockManager(num_blocks=4, block_size=2)
    blocks = fill(manager, [1, 2, 3, 4, 5, 6])
    manager.release(blocks)
    assert manager.allocate() == blocks[2]
    assert manager.match([1, 2, 3, 4, 5, 6, 7])[0] == blocks[:2]


def test_prefix_caching_can_be_turned_off():
    manager = BlockManager(num_blocks=8, block_size=2, prefix_caching=False)
    manager.release(fill(manager, [1, 2]))
    assert manager.match([1, 2, 3])[0] == []
