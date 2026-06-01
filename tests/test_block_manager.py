import pytest
from kv_cache.block_manager import BlockManager

def test_basic_allocation():
    bm = BlockManager(num_gpu_blocks=10, block_size=16)
    assert bm.num_free_blocks() == 10
    
    success = bm.allocate(seq_id=0, num_tokens=32)  # needs 2 blocks
    assert success
    assert bm.num_free_blocks() == 8

def test_cannot_over_allocate():
    bm = BlockManager(num_gpu_blocks=2, block_size=16)
    success = bm.allocate(seq_id=0, num_tokens=48)  # needs 3 blocks, only 2 free
    assert not success

def test_free_returns_blocks():
    bm = BlockManager(num_gpu_blocks=10, block_size=16)
    bm.allocate(seq_id=0, num_tokens=32)
    bm.free(seq_id=0)
    assert bm.num_free_blocks() == 10

def test_multiple_sequences():
    bm = BlockManager(num_gpu_blocks=10, block_size=16)
    bm.allocate(seq_id=0, num_tokens=32)
    bm.allocate(seq_id=1, num_tokens=48)
    assert bm.num_free_blocks() == 5  # used 2 + 3 = 5 blocks
    bm.free(seq_id=0)
    assert bm.num_free_blocks() == 7

def test_block_ids_are_unique():
    bm = BlockManager(num_gpu_blocks=10, block_size=16)
    bm.allocate(seq_id=0, num_tokens=32)
    bm.allocate(seq_id=1, num_tokens=32)
    ids_0 = set(bm.get_block_ids(0))
    ids_1 = set(bm.get_block_ids(1))
    assert ids_0.isdisjoint(ids_1)  # no shared blocks

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
