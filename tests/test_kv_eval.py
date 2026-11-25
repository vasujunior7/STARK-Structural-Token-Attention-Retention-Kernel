"""Correctness of the real KV-eviction path, on a tiny random-weight Qwen3 (no download)."""
import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

from benchmarks.kv_eval import answer_nll, best_f1, contains, greedy, prune_cache  # noqa: E402
from engine.model_wrapper import ModelWrapper  # noqa: E402
from eviction.registry import ALL_POLICIES, make_policy  # noqa: E402


@pytest.fixture(scope="module")
def wrapper():
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                      max_position_embeddings=512, tie_word_embeddings=False)
    cfg._attn_implementation = "eager"
    model = Qwen3ForCausalLM(cfg).float().eval()
    return ModelWrapper("tiny-random-qwen3", device="cpu", model=model, tokenizer=object())


def full_nll(model, prompt, answer, blocked=None):
    """Reference: one forward over prompt+answer. Positions in `blocked` are hidden from the last
    prompt token and every answer token via an additive 4D mask."""
    ids = torch.cat([prompt, answer])[None]
    T = ids.shape[1]
    mask = torch.full((T, T), torch.finfo(torch.float32).min).triu(1)
    if blocked is not None and len(blocked):
        rows = torch.arange(len(prompt) - 1, T)
        mask[rows[:, None], blocked[None]] = torch.finfo(torch.float32).min
    logits = model(input_ids=ids, attention_mask=mask[None, None]).logits[0].float()
    start = len(prompt) - 1
    return torch.nn.functional.cross_entropy(logits[start:start + len(answer)], answer).item()


def test_hook_captures_causal_attention(wrapper):
    ids = torch.randint(0, 97, (40,))
    pre = wrapper.prefill(ids)
    a = pre["attn_matrix"]
    assert a.shape == (40, 40)
    assert torch.allclose(a.sum(-1), torch.ones(40), atol=1e-4)
    assert a.triu(1).abs().max() < 1e-6  # no attention to the future
    assert pre["importance"].shape == (40,)


def test_keep_all_matches_plain_forward(wrapper):
    torch.manual_seed(1)
    prompt, answer = torch.randint(0, 97, (60,)), torch.randint(0, 97, (5,))
    pre = wrapper.prefill(prompt[:-1])
    cache = prune_cache(pre["past_key_values"], torch.arange(59))
    got = answer_nll(wrapper.model, cache, prompt[-1:], answer, 59)
    assert got == pytest.approx(full_nll(wrapper.model, prompt, answer), abs=1e-4)


def test_pruned_cache_matches_masked_reference(wrapper):
    """Pruning keys/values while keeping original positions == masking those keys out."""
    torch.manual_seed(2)
    prompt, answer = torch.randint(0, 97, (80,)), torch.randint(0, 97, (6,))
    kept = torch.tensor(sorted(set(range(0, 79, 3)) | set(range(70, 79))))
    blocked = torch.tensor([i for i in range(79) if i not in set(kept.tolist())])
    pre = wrapper.prefill(prompt[:-1])
    cache = prune_cache(pre["past_key_values"], kept)
    assert cache.get_seq_length() == len(kept)
    got = answer_nll(wrapper.model, cache, prompt[-1:], answer, 79)
    ref = full_nll(wrapper.model, prompt, answer, blocked)
    assert got == pytest.approx(ref, abs=1e-4)
    assert got != pytest.approx(full_nll(wrapper.model, prompt, answer), abs=1e-3)  # eviction matters


def test_original_cache_untouched_and_crop(wrapper):
    prompt = torch.randint(0, 97, (50,))
    pre = wrapper.prefill(prompt[:-1])
    full = pre["past_key_values"]
    before = full.get_seq_length()
    c = prune_cache(full, torch.arange(0, 49, 2))
    n = c.get_seq_length()
    g1 = greedy(wrapper.model, c, prompt[-1:], 49, 4, stop_ids=())
    assert full.get_seq_length() == before
    c.crop(n)
    g2 = greedy(wrapper.model, c, prompt[-1:], 49, 4, stop_ids=())
    assert g1 == g2  # crop restores the pruned cache exactly


@pytest.mark.parametrize("name", [p for p in ALL_POLICIES if p != "full"])
def test_policies_respect_budget_and_protection(name):
    torch.manual_seed(3)
    n = 300
    attn = torch.rand(n, n).tril()
    attn = attn / attn.sum(-1, keepdim=True)
    imp = attn.sum(0)
    protected = torch.arange(280, n)
    kept = make_policy(name).select_tokens_to_keep(imp, 150, protected_indices=protected, attn_matrix=attn)
    kept = torch.as_tensor(kept)
    assert len(kept) <= 150
    assert len(set(kept.tolist())) == len(kept)
    assert set(protected.tolist()) <= set(kept.tolist())


def test_chunk_topk_keeps_whole_chunks():
    n = 320
    attn = torch.rand(n, n).tril()
    attn = attn / attn.sum(-1, keepdim=True)
    kept = make_policy("chunk_global").select_tokens_to_keep(attn.sum(0), 160, attn_matrix=attn)
    s = set(kept.tolist())
    full_chunks = [c for c in range(n // 32) if all(i in s for i in range(c * 32, c * 32 + 32))]
    assert len(full_chunks) >= 3  # 160 budget minus 32 recent leaves room for whole chunks
    assert len(kept) == 160


def test_scoring():
    assert best_f1("The Eiffel Tower", ["eiffel tower"]) == 1.0
    assert best_f1("Paris", ["London"]) == 0.0
    assert contains("It is Paris, France", ["paris"])
