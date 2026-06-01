import pytest
import torch
from eviction.random_evict import RandomEviction
from eviction.h2o import H2OEviction

def test_random_eviction():
    scores = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])
    policy = RandomEviction(seed=42)
    
    # Keep 3 tokens
    kept = policy.select_tokens_to_keep(scores, budget=3)
    assert len(kept) == 3
    assert torch.all(kept < 5)
    assert torch.all(kept >= 0)
    
    # Test protected indices
    protected = torch.tensor([0])
    kept_protected = policy.select_tokens_to_keep(scores, budget=2, protected_indices=protected)
    assert len(kept_protected) == 2
    assert 0 in kept_protected.tolist()

def test_h2o_eviction():
    # Let's define scores
    # Index 0: 0.9 (Heavy hitter)
    # Index 1: 0.1
    # Index 2: 0.2
    # Index 3: 0.8 (Heavy hitter)
    # Index 4: 0.3 (Recent)
    # Index 5: 0.4 (Recent)
    scores = torch.tensor([0.9, 0.1, 0.2, 0.8, 0.3, 0.4])
    
    # H2O with recent_window = 2, budget = 4
    # The last 2 tokens (indices 4, 5) must be kept.
    # From the remaining tokens (0, 1, 2, 3), the top 2 (budget - 2) heavy hitters are 0 and 3.
    # So kept indices should be [0, 3, 4, 5].
    policy = H2OEviction(recent_window=2)
    kept = policy.select_tokens_to_keep(scores, budget=4)
    assert kept.tolist() == [0, 3, 4, 5]

    # Test with protected indices
    # Protected = index 1
    # Budget = 4
    # Last 2 (indices 4, 5) + Protected (index 1) = 3 indices kept automatically.
    # Remaining budget = 1. Masked scores: index 0 (0.9), index 2 (0.2), index 3 (0.8).
    # Highest is index 0. So kept should be [0, 1, 4, 5] (or sorted [0, 1, 4, 5]).
    protected = torch.tensor([1])
    kept_protected = policy.select_tokens_to_keep(scores, budget=4, protected_indices=protected)
    assert set(kept_protected.tolist()) == {0, 1, 4, 5}
