import pytest
import torch
from engine.attention_store import AttentionStore

def test_store_and_clear():
    store = AttentionStore(num_layers=2)
    # mock weights: [batch, heads, seq, seq]
    weights = torch.randn(1, 2, 8, 8)
    store.store(0, weights)
    
    assert 0 in store.layer_data
    assert torch.equal(store.layer_data[0].weights, weights)
    
    store.clear()
    assert len(store.layer_data) == 0

def test_compute_entropy():
    store = AttentionStore(num_layers=1)
    # 1 batch, 1 head, 2 seq. Let's make one query attend to key 0 with prob 1.0
    # and the other query attend to keys 0 and 1 with prob 0.5 each.
    weights = torch.tensor([[[
        [1.0, 0.0],
        [0.5, 0.5]
    ]]])
    store.store(0, weights)
    
    entropy_val = store.compute_entropy(0)
    # Entropy of [1.0, 0.0] is ~0
    # Entropy of [0.5, 0.5] is - (0.5 * log(0.5) + 0.5 * log(0.5)) = - log(0.5) = log(2) ~= 0.69315
    # Mean of both should be around 0.69315 / 2 ~= 0.34657
    assert abs(entropy_val - 0.34657) < 1e-3

def test_detect_sinks():
    store = AttentionStore(num_layers=1)
    # let's set weights so that key index 0 receives 80% attention from all queries
    weights = torch.tensor([[[
        [0.8, 0.2],
        [0.8, 0.2]
    ]]])
    store.store(0, weights)
    
    # average received by key 0 is 0.8. key 1 is 0.2
    sinks = store.detect_sinks(0, threshold=0.5)
    assert sinks == [0]

def test_get_token_importance():
    store = AttentionStore(num_layers=2)
    # weights layer 0:
    # Query 0 attends to: Key 0 (0.9), Key 1 (0.1)
    # Query 1 attends to: Key 0 (0.4), Key 1 (0.6)
    # Mean received: Key 0: (0.9 + 0.4)/2 = 0.65. Key 1: (0.1 + 0.6)/2 = 0.35.
    w0 = torch.tensor([[[
        [0.9, 0.1],
        [0.4, 0.6]
    ]]])
    
    # weights layer 1:
    # Query 0 attends to: Key 0 (0.1), Key 1 (0.9)
    # Query 1 attends to: Key 0 (0.2), Key 1 (0.8)
    # Mean received: Key 0: (0.1 + 0.2)/2 = 0.15. Key 1: (0.9 + 0.8)/2 = 0.85.
    w1 = torch.tensor([[[
        [0.1, 0.9],
        [0.2, 0.8]
    ]]])
    
    store.store(0, w0)
    store.store(1, w1)
    
    # Mean of means across layers:
    # Key 0: (0.65 + 0.15)/2 = 0.4. Sum over queries is key_mean * seq_len = 0.4 * 2 = 0.8
    # Key 1: (0.35 + 0.85)/2 = 0.6. Sum over queries is key_mean * seq_len = 0.6 * 2 = 1.2
    imp_mean = store.get_token_importance(aggregation="mean")
    assert imp_mean.shape == (2,)
    assert abs(imp_mean[0].item() - 0.8) < 1e-4
    assert abs(imp_mean[1].item() - 1.2) < 1e-4
    
    # last_layer:
    # Key 0: 0.15 * 2 = 0.3
    # Key 1: 0.85 * 2 = 1.7
    imp_last = store.get_token_importance(aggregation="last_layer")
    assert abs(imp_last[0].item() - 0.3) < 1e-4
    assert abs(imp_last[1].item() - 1.7) < 1e-4
