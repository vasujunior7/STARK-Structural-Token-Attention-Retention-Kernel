"""The v1 KVPress presses keep exactly the set the v1 policy chooses, per layer (tiny random Llama)."""
import pytest
import torch

pytest.importorskip("kvpress")
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM  # noqa: E402

from eviction.graph_evict import GraphEviction  # noqa: E402
from eviction.kvpress_presses import GraphEvictionPress, SubKVPress, head_mean_attention  # noqa: E402
from subkv.evict import SubKVEviction  # noqa: E402

S = 256


def tiny(attn_impl):
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=101, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)
    m = LlamaForCausalLM(cfg).float().eval()
    m.config._attn_implementation = attn_impl
    return m


@torch.no_grad()
def full_run(model, ids):
    cache = DynamicCache()
    out = model(ids, past_key_values=cache, output_attentions=True, use_cache=True)
    return out, cache


def test_attention_reconstruction_matches_eager():
    model = tiny("eager")
    ids = torch.randint(0, 101, (1, S))
    captured = {}

    def hook(mod, args, kwargs, output):
        cache = kwargs["past_key_values"]
        keys = cache.layers[mod.layer_idx].keys
        captured["mine"] = head_mean_attention(mod, kwargs["hidden_states"], keys, kwargs["position_embeddings"], q_block=64)
        captured["eager"] = output[1].float().mean(1)

    h = model.model.layers[1].self_attn.register_forward_hook(hook, with_kwargs=True)
    with torch.no_grad():
        model(ids, past_key_values=DynamicCache(), output_attentions=True, use_cache=True)
    h.remove()
    assert torch.allclose(captured["mine"], captured["eager"], atol=1e-5)


@pytest.mark.parametrize("attn_impl", ["eager", "sdpa"])
@pytest.mark.parametrize("make", [
    lambda: (SubKVPress(compression_ratio=0.5, edge_quantile=0.5),
             SubKVEviction(recent_window=32, chunk_size=32, edge_threshold=0.02, edge_quantile=0.5)),
    lambda: (GraphEvictionPress(compression_ratio=0.5, edge_quantile=0.5),
             GraphEviction(recent_window=32, chunk_size=32, edge_threshold=0.02, edge_quantile=0.5)),
])
def test_press_keeps_exactly_the_policy_set(make, attn_impl):
    press, policy = make()
    ref_model = tiny("eager")
    ids = torch.randint(0, 101, (1, S))
    out, full_cache = full_run(ref_model, ids)

    model = tiny(attn_impl)
    cache = DynamicCache()
    with torch.no_grad(), press(model):
        model(ids, past_key_values=cache, use_cache=True)

    n_kept = S // 2
    for layer, att in enumerate(out.attentions):
        a = att[0].float().mean(0)
        kept = torch.as_tensor(policy.select_tokens_to_keep(a.sum(0), n_kept, attn_matrix=a)).sort().values
        assert len(kept) == n_kept
        got = cache.layers[layer].keys
        assert got.shape[2] == n_kept
        want = full_cache.layers[layer].keys[:, :, kept]
        # kvpress keeps top-k order; compare as sets of rows
        got_sorted = got[0, 0].sum(-1).sort().values
        want_sorted = want[0, 0].sum(-1).sort().values
        assert torch.allclose(got_sorted, want_sorted, atol=1e-5), f"layer {layer}"
