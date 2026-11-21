# STARK — 10-Day Build Plan
### Structural Token Attention Retention Kernel
**30% AI-assisted · 70% hand-coded · Every day has a working checkpoint**

---

## Ground Rules

**The 30% AI rule — exactly where to use it:**

| ✅ USE AI FOR | ❌ WRITE BY HAND |
|---|---|
| Explaining a paper concept you just read | Block allocator logic |
| Boilerplate: argparse, logging, dataclasses | Attention score extraction |
| Debugging a shape mismatch after 20+ mins | Token graph construction |
| README, docstrings, type hints | Eviction policy scoring |
| Matplotlib/visualization code | The benchmark comparison loop |
| requirements.txt, setup.py | Any function in `eviction/` or `memory/` |

**Rule of thumb:** If it goes into the novel contribution → write it yourself. If it's plumbing → AI is fine.

---

## Environment Setup (Do This Before Day 1)

```bash
# clone and set up
git init stark
cd stark
python -m venv .venv && source .venv/bin/activate

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers accelerate
pip install torch-geometric
pip install networkx matplotlib numpy tqdm pytest
pip install datasets  # for HotpotQA benchmark

# test GPU is visible
python -c "import torch; print(torch.cuda.is_available())"
```

**Model to use throughout:** `meta-llama/Llama-3.2-1B-Instruct`
Small enough to run on your cluster, real enough to produce meaningful attention patterns.

---

## Repository Structure (Final State)

```
stark/
├── kv_cache/
│   ├── __init__.py
│   ├── block.py              # Day 2
│   ├── block_table.py        # Day 2
│   └── block_manager.py      # Day 2
│
├── engine/
│   ├── __init__.py
│   ├── model_wrapper.py      # Day 3
│   └── attention_store.py    # Day 3
│
├── eviction/
│   ├── __init__.py
│   ├── base.py               # Day 4
│   ├── random_evict.py       # Day 4
│   ├── h2o.py                # Day 4
│   └── graph_evict.py        # Day 7
│
├── memory/
│   ├── __init__.py
│   ├── token_graph.py        # Day 5-6
│   └── centrality.py         # Day 6
│
├── benchmarks/
│   ├── __init__.py
│   ├── hotpotqa_runner.py    # Day 8
│   └── perplexity.py         # Day 8
│
├── profiler/
│   ├── __init__.py
│   └── memory_profiler.py    # Day 9
│
├── tests/
│   ├── test_block_manager.py
│   ├── test_attention_store.py
│   ├── test_token_graph.py
│   └── test_eviction.py
│
├── notebooks/
│   └── visualize_graph.ipynb # Day 9
│
├── run_benchmark.py           # Day 9
├── requirements.txt
└── README.md                  # Day 10
```

---

---

# DAY 1 — Transformer Internals + KV Cache Theory
### Goal: Understand what you're building before touching code

---

### Morning Block (3–4 hrs) — Read in this exact order

**Step 1: The attention math (1 hr)**
- Read: Attention Is All You Need — Sections 3.1, 3.2, 3.3 ONLY
- Focus on: how Q, K, V are computed, what the output of scaled dot-product attention is
- Key question to answer: *why does K and V grow but Q doesn't during decoding?*

**Step 2: nanoGPT code read (1.5 hrs)**
- Clone: `git clone https://github.com/karpathy/nanoGPT`
- Open `model.py` — read the `CausalSelfAttention` class line by line
- Add print statements:
```python
# inside CausalSelfAttention.forward(), after k,q,v are computed:
print(f"Layer Q shape: {q.shape}")   # [batch, heads, seq, head_dim]
print(f"Layer K shape: {k.shape}")
print(f"Layer V shape: {v.shape}")
print(f"KV cache would be: {k.shape[0] * k.shape[2] * k.shape[3] * 2 * 2} bytes")
```
- Run it on: `python sample.py` with a short prompt
- Answer before moving on: *where in this code would you store K and V between decode steps?*

**Step 3: PagedAttention concept (45 min)**
- Read PagedAttention paper (arxiv 2309.06180) — Sections 1, 2, 3 only
- Draw on paper: what a physical block looks like, what a logical block table looks like
- Key insight to internalize: *logical blocks are per-sequence, physical blocks are shared memory*

---

### Afternoon Block (3–4 hrs) — Hands-on

**Exercise 1: KV cache size calculator**
Write this script by hand — no AI:
```python
# kv_cache_calculator.py
def compute_kv_size(
    num_layers: int,
    num_heads: int,
    head_dim: int,
    seq_len: int,
    batch_size: int,
    dtype_bytes: int = 2  # fp16
) -> dict:
    """
    Compute KV cache memory requirements.
    Return bytes_per_token, total_bytes, total_gb
    """
    # YOUR CODE HERE
    # hint: each token stores K and V, across all layers and heads
    pass

# test it on Llama 3.2 1B specs:
# num_layers=16, num_heads=32, head_dim=64, seq_len=4096, batch_size=1
result = compute_kv_size(16, 32, 64, 4096, 1)
print(result)
```
Expected output: ~0.5GB for those specs. If your number is way off, recalculate.

**Exercise 2: Attention pattern visualization**
```python
# attention_viz.py
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch, matplotlib.pyplot as plt

model_id = "meta-llama/Llama-3.2-1B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, 
    output_attentions=True, torch_dtype=torch.float16).cuda()

text = "The capital of France is Paris. The Eiffel Tower is in Paris."
inputs = tokenizer(text, return_tensors="pt").to("cuda")

with torch.no_grad():
    outputs = model(**inputs)

# outputs.attentions is a tuple of [batch, heads, seq, seq] per layer
attn_layer_0 = outputs.attentions[0][0]  # [heads, seq, seq]
avg_attn = attn_layer_0.mean(dim=0).cpu()  # [seq, seq]

plt.figure(figsize=(10,8))
plt.imshow(avg_attn, cmap='hot')
plt.colorbar()
plt.title("Layer 0 Average Attention Pattern")
tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
plt.xticks(range(len(tokens)), tokens, rotation=90)
plt.yticks(range(len(tokens)), tokens)
plt.tight_layout()
plt.savefig("attn_pattern_day1.png")
```
Look at the output image. Do you see attention sinks? Do you see diagonal patterns? This is what you'll be turning into a graph.

---

### Day 1 Checkpoint ✅
- [ ] You can explain in one sentence why KV cache memory grows linearly with sequence length
- [ ] You have `attn_pattern_day1.png` and can describe what you see
- [ ] You know the answer to: *why does paged allocation help over contiguous allocation?*

---

---

# DAY 2 — Build the Paged KV Cache Block Manager
### Goal: Your own block allocator — the memory foundation of STARK

---

### Read First (45 min)
- vLLM source: `vllm/core/block_manager.py` lines 1–180
- Focus on: `BlockTable`, `PhysicalTokenBlock`, `can_allocate`, `allocate`
- Do NOT copy — read to understand the pattern, then close the file and build your own

---

### Code: `kv_cache/block.py` (~60 lines) — WRITE BY HAND

```python
# kv_cache/block.py
from dataclasses import dataclass, field
from typing import Optional
import time

@dataclass
class PhysicalBlock:
    """
    A fixed-size physical memory block in the KV cache pool.
    Stores KV vectors for `block_size` tokens.
    """
    block_id: int
    block_size: int
    ref_count: int = 0
    last_accessed: float = field(default_factory=time.time)
    
    def is_free(self) -> bool:
        return self.ref_count == 0
    
    def acquire(self):
        self.ref_count += 1
        self.last_accessed = time.time()
    
    def release(self):
        assert self.ref_count > 0, "Releasing a block with ref_count=0"
        self.ref_count -= 1


@dataclass  
class LogicalBlock:
    """
    A logical block in a sequence's view. Maps to a physical block.
    """
    logical_id: int
    physical_block: Optional[PhysicalBlock] = None
    
    @property
    def is_mapped(self) -> bool:
        return self.physical_block is not None
```

---

### Code: `kv_cache/block_table.py` (~80 lines) — WRITE BY HAND

```python
# kv_cache/block_table.py
from typing import List, Optional
from .block import PhysicalBlock, LogicalBlock

class BlockTable:
    """
    Per-sequence mapping from logical blocks to physical blocks.
    Each sequence maintains its own block table.
    """
    def __init__(self, block_size: int):
        self.block_size = block_size
        self.logical_blocks: List[LogicalBlock] = []
    
    def num_blocks(self) -> int:
        return len(self.logical_blocks)
    
    def num_tokens(self) -> int:
        return len(self.logical_blocks) * self.block_size
    
    def get_physical_block_ids(self) -> List[int]:
        return [
            lb.physical_block.block_id 
            for lb in self.logical_blocks 
            if lb.is_mapped
        ]
    
    def add_block(self, physical_block: PhysicalBlock):
        logical_id = len(self.logical_blocks)
        lb = LogicalBlock(logical_id=logical_id, physical_block=physical_block)
        self.logical_blocks.append(lb)
        physical_block.acquire()
    
    def free_last_block(self) -> Optional[PhysicalBlock]:
        """Free the most recently added block. Returns freed PhysicalBlock."""
        # YOUR IMPLEMENTATION
        pass
```

---

### Code: `kv_cache/block_manager.py` (~150 lines) — WRITE BY HAND

```python
# kv_cache/block_manager.py
from typing import Dict, List, Optional, Tuple
from .block import PhysicalBlock
from .block_table import BlockTable

class BlockManager:
    """
    Manages the pool of physical KV cache blocks.
    Handles allocation, deallocation, and eviction triggers.
    
    Inspired by vLLM's BlockSpaceManager but simplified for STARK.
    """
    
    def __init__(
        self, 
        num_gpu_blocks: int,
        block_size: int = 16,
        num_cpu_blocks: int = 0,
    ):
        self.block_size = block_size
        self.num_gpu_blocks = num_gpu_blocks
        
        # Initialize the free block pool
        self.gpu_free_blocks: List[PhysicalBlock] = [
            PhysicalBlock(block_id=i, block_size=block_size)
            for i in range(num_gpu_blocks)
        ]
        
        # Per-sequence block tables
        self.block_tables: Dict[int, BlockTable] = {}  # seq_id → BlockTable
    
    # ── Allocation ──────────────────────────────────────────────
    
    def can_allocate(self, num_tokens: int) -> bool:
        """Check if we have enough free blocks for num_tokens."""
        import math
        blocks_needed = math.ceil(num_tokens / self.block_size)
        return len(self.gpu_free_blocks) >= blocks_needed
    
    def allocate(self, seq_id: int, num_tokens: int) -> bool:
        """
        Allocate blocks for a new sequence.
        Returns True if successful, False if not enough memory.
        """
        # YOUR IMPLEMENTATION
        # 1. check can_allocate
        # 2. create BlockTable for seq_id
        # 3. pop blocks from gpu_free_blocks
        # 4. add each block to the BlockTable
        pass
    
    def append_token_slots(self, seq_id: int, num_new_tokens: int = 1) -> bool:
        """
        Called during decode: allocate new blocks if current last block is full.
        Returns True if allocation was needed and succeeded.
        """
        # YOUR IMPLEMENTATION
        # hint: check if current last block has room for num_new_tokens
        # if not, allocate a new block
        pass
    
    # ── Deallocation ─────────────────────────────────────────────
    
    def free(self, seq_id: int):
        """Free all blocks for a completed or evicted sequence."""
        # YOUR IMPLEMENTATION
        # 1. get block table for seq_id
        # 2. release all physical blocks back to free pool
        # 3. delete the block table entry
        pass
    
    # ── Stats ─────────────────────────────────────────────────────
    
    def num_free_blocks(self) -> int:
        return len(self.gpu_free_blocks)
    
    def num_allocated_blocks(self) -> int:
        return self.num_gpu_blocks - len(self.gpu_free_blocks)
    
    def utilization(self) -> float:
        return self.num_allocated_blocks() / self.num_gpu_blocks
    
    def get_block_ids(self, seq_id: int) -> List[int]:
        """Get physical block IDs for a sequence (for attention computation)."""
        if seq_id not in self.block_tables:
            return []
        return self.block_tables[seq_id].get_physical_block_ids()
    
    def __repr__(self):
        return (f"BlockManager(total={self.num_gpu_blocks}, "
                f"free={self.num_free_blocks()}, "
                f"util={self.utilization():.1%})")
```

---

### Code: `tests/test_block_manager.py` — WRITE BY HAND

```python
# tests/test_block_manager.py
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
```

Run: `pytest tests/test_block_manager.py -v` — all 5 tests must pass before Day 3.

---

### Day 2 Checkpoint ✅
- [ ] All 5 unit tests pass
- [ ] `BlockManager(num_gpu_blocks=100, block_size=16)` allocates/frees correctly
- [ ] You can explain: *what happens to ref_count when two sequences share a prefix block?*

---

---

# DAY 3 — Attention Hook System
### Goal: Intercept and store attention weights from a live LLM forward pass

---

### Read First (45 min)
- PyTorch docs: `register_forward_hook` — https://pytorch.org/docs/stable/generated/torch.nn.Module.register_forward_hook.html
- HuggingFace LLaMA source: look at `LlamaAttention.forward()` — find where `attn_weights` is returned
- Key question: *in HuggingFace's output, which index holds the attention weight tensor?*

---

### Code: `engine/attention_store.py` (~120 lines) — WRITE BY HAND

```python
# engine/attention_store.py
import torch
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

@dataclass
class LayerAttentionData:
    layer_idx: int
    weights: torch.Tensor      # [batch, heads, seq, seq]
    entropy: Optional[float] = None
    sink_tokens: Optional[List[int]] = None

class AttentionStore:
    """
    Stores attention weights captured via forward hooks.
    Provides methods to compute token importance scores.
    """
    
    def __init__(self, num_layers: int):
        self.num_layers = num_layers
        self.layer_data: Dict[int, LayerAttentionData] = {}
        self._hooks = []
    
    def clear(self):
        """Clear stored attention data between forward passes."""
        self.layer_data.clear()
    
    def store(self, layer_idx: int, attn_weights: torch.Tensor):
        """
        Store attention weights for a layer.
        attn_weights: [batch, heads, seq_q, seq_k]
        """
        self.layer_data[layer_idx] = LayerAttentionData(
            layer_idx=layer_idx,
            weights=attn_weights.detach().cpu()
        )
    
    def compute_entropy(self, layer_idx: int) -> float:
        """
        Compute average attention entropy for a layer.
        High entropy = diffuse attention (local/global heads)
        Low entropy = sharp attention (semantic heads)
        """
        weights = self.layer_data[layer_idx].weights
        # weights: [batch, heads, seq, seq]
        # entropy per query position: -sum(p * log(p + eps))
        # YOUR IMPLEMENTATION
        pass
    
    def detect_sinks(self, layer_idx: int, threshold: float = 0.3) -> List[int]:
        """
        Detect attention sink tokens — positions that receive
        disproportionately high attention from most other tokens.
        Returns list of sink token indices.
        """
        # YOUR IMPLEMENTATION
        # hint: avg attention received per token position
        # positions with avg_received > threshold are sinks
        pass
    
    def get_token_importance(
        self, 
        aggregation: str = "mean",
        layer_weights: Optional[List[float]] = None
    ) -> torch.Tensor:
        """
        Aggregate attention scores into per-token importance vector.
        
        aggregation: "mean" | "last_layer" | "entropy_weighted"
        layer_weights: optional per-layer weighting
        
        Returns: [seq_len] importance tensor
        """
        if not self.layer_data:
            raise ValueError("No attention data stored. Run forward pass first.")
        
        all_layers = sorted(self.layer_data.keys())
        
        # stack all layers: [num_layers, batch, heads, seq, seq]
        stacked = torch.stack([
            self.layer_data[l].weights for l in all_layers
        ])
        
        if aggregation == "mean":
            # average across layers and heads
            # then sum received attention per token (column sum)
            # YOUR IMPLEMENTATION
            pass
        
        elif aggregation == "last_layer":
            # only use the last layer
            # YOUR IMPLEMENTATION  
            pass
        
        elif aggregation == "entropy_weighted":
            # weight layers by inverse entropy
            # (low entropy layers = more informative = higher weight)
            # YOUR IMPLEMENTATION
            pass
        
        raise ValueError(f"Unknown aggregation: {aggregation}")
```

---

### Code: `engine/model_wrapper.py` (~100 lines) — WRITE BY HAND

```python
# engine/model_wrapper.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Optional, Dict, Any
from .attention_store import AttentionStore

class ModelWrapper:
    """
    Wraps a HuggingFace causal LM with attention extraction hooks.
    This is STARK's inference engine — sits on top of HF model.
    """
    
    def __init__(self, model_id: str, device: str = "cuda"):
        self.model_id = model_id
        self.device = device
        
        print(f"Loading {model_id}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map=device,
            output_attentions=True,   # critical: enable attn output
        )
        self.model.eval()
        
        num_layers = self.model.config.num_hidden_layers
        self.attn_store = AttentionStore(num_layers=num_layers)
        
        self._register_hooks()
        print(f"Model loaded. {num_layers} layers hooked.")
    
    def _register_hooks(self):
        """Register forward hooks on all attention layers."""
        # YOUR IMPLEMENTATION
        # For Llama: iterate self.model.model.layers
        # Each layer has a .self_attn module
        # Hook the output — output[1] is attn_weights when output_attentions=True
        pass
    
    def _make_hook(self, layer_idx: int):
        """Create a closure hook for layer_idx."""
        def hook_fn(module, input, output):
            # output is a tuple; output[1] is attn_weights
            if output[1] is not None:
                self.attn_store.store(layer_idx, output[1])
        return hook_fn
    
    def forward(self, text: str) -> Dict[str, Any]:
        """
        Run forward pass, capture attention, return logits + importance scores.
        """
        self.attn_store.clear()
        
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        importance = self.attn_store.get_token_importance(aggregation="mean")
        
        return {
            "logits": outputs.logits,
            "tokens": tokens,
            "importance": importance,
            "num_layers_captured": len(self.attn_store.layer_data),
        }
    
    def remove_hooks(self):
        for h in self.attn_store._hooks:
            h.remove()
```

---

### Test it manually (not a unit test — just run it):

```python
# test_day3.py  (run manually, not pytest)
from engine.model_wrapper import ModelWrapper

wrapper = ModelWrapper("meta-llama/Llama-3.2-1B-Instruct")

result = wrapper.forward(
    "The Eiffel Tower is in Paris. Paris is the capital of France. "
    "Who built the Eiffel Tower? Gustave Eiffel built it."
)

print(f"Tokens: {result['tokens']}")
print(f"Importance shape: {result['importance'].shape}")
print(f"Top 5 important tokens:")

topk = result['importance'].topk(5)
for score, idx in zip(topk.values, topk.indices):
    print(f"  [{idx:3d}] '{result['tokens'][idx]}' → {score:.4f}")
```

Expected: tokens like "Eiffel", "Tower", "Paris", "Gustave" should appear in top 5. If you're getting random stopwords — your aggregation is wrong.

---

### Day 3 Checkpoint ✅
- [ ] `ModelWrapper` loads Llama-3.2-1B and captures attention from all 16 layers
- [ ] `get_token_importance()` returns a `[seq_len]` tensor
- [ ] Top-5 tokens make semantic sense for your input text
- [ ] `compute_entropy()` returns a float for any layer

---

---

# DAY 4 — H2O Baseline Eviction Policy
### Goal: Working baseline to benchmark your novel method against

---

### Read First (1 hr)
- H2O paper (arxiv 2306.14048) — Sections 1, 2, 3
- Core idea: keep tokens with highest cumulative attention score received
- SnapKV paper (arxiv 2404.14469) — Section 3 only (5 min, just get the idea)

---

### Code: `eviction/base.py` (~40 lines) — WRITE BY HAND

```python
# eviction/base.py
import torch
from abc import ABC, abstractmethod
from typing import Optional

class EvictionPolicy(ABC):
    """
    Abstract base for KV cache eviction policies.
    All policies receive importance scores and return indices to KEEP.
    """
    
    @abstractmethod
    def select_tokens_to_keep(
        self,
        importance_scores: torch.Tensor,   # [seq_len] 
        budget: int,                        # how many tokens to keep
        protected_indices: Optional[torch.Tensor] = None  # never evict these
    ) -> torch.Tensor:
        """Returns sorted tensor of token indices to KEEP."""
        pass
    
    def eviction_rate(self, seq_len: int, budget: int) -> float:
        return 1.0 - (budget / seq_len)
    
    @property
    def name(self) -> str:
        return self.__class__.__name__
```

---

### Code: `eviction/random_evict.py` (~30 lines) — WRITE BY HAND
This is your sanity-check baseline. If your method doesn't beat random, something is wrong.

```python
# eviction/random_evict.py
import torch
from .base import EvictionPolicy
from typing import Optional

class RandomEviction(EvictionPolicy):
    def __init__(self, seed: int = 42):
        self.seed = seed
    
    def select_tokens_to_keep(self, importance_scores, budget, protected_indices=None):
        seq_len = importance_scores.shape[0]
        # YOUR IMPLEMENTATION
        # randomly select `budget` indices
        # if protected_indices given, always include them
        pass
```

---

### Code: `eviction/h2o.py` (~60 lines) — WRITE BY HAND

```python
# eviction/h2o.py
import torch
from .base import EvictionPolicy
from typing import Optional

class H2OEviction(EvictionPolicy):
    """
    Heavy-Hitter Oracle eviction.
    Keeps tokens with highest cumulative attention scores received.
    Always keeps the most recent `recent_window` tokens (recency bias).
    
    Reference: Zhang et al. 2023 (arxiv 2306.14048)
    """
    
    def __init__(self, recent_window: int = 32):
        """
        recent_window: always keep the last N tokens regardless of score.
        This mimics H2O's "heavy hitter + recent" strategy.
        """
        self.recent_window = recent_window
    
    def select_tokens_to_keep(
        self,
        importance_scores: torch.Tensor,
        budget: int,
        protected_indices: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Keep top-k by score, always keeping recent window.
        """
        seq_len = importance_scores.shape[0]
        
        if budget >= seq_len:
            return torch.arange(seq_len)
        
        # Step 1: always keep recent window
        recent_start = max(0, seq_len - self.recent_window)
        recent_indices = set(range(recent_start, seq_len))
        
        # Step 2: from remaining budget, keep top scorers
        remaining_budget = budget - len(recent_indices)
        
        # mask out recent tokens from selection
        masked_scores = importance_scores.clone()
        for idx in recent_indices:
            masked_scores[idx] = -float('inf')
        
        if remaining_budget > 0:
            topk = torch.topk(masked_scores, k=remaining_budget)
            heavy_hitter_indices = set(topk.indices.tolist())
        else:
            heavy_hitter_indices = set()
        
        # Step 3: combine and sort
        keep_indices = sorted(recent_indices | heavy_hitter_indices)
        return torch.tensor(keep_indices, dtype=torch.long)
```

---

### Wire it together — `eviction_demo.py`:

```python
# eviction_demo.py — run manually to see eviction in action
from engine.model_wrapper import ModelWrapper
from eviction.h2o import H2OEviction
from eviction.random_evict import RandomEviction

text = """
The Battle of Hastings was fought in 1066. William the Conqueror 
defeated King Harold. Harold was killed by an arrow. William became 
King of England. The Norman conquest changed English culture forever.
Who died at the Battle of Hastings? Harold died. Who won? William won.
"""

wrapper = ModelWrapper("meta-llama/Llama-3.2-1B-Instruct")
result = wrapper.forward(text)

importance = result['importance']
tokens = result['tokens']
seq_len = len(tokens)
budget = seq_len // 2  # keep 50%

h2o = H2OEviction(recent_window=16)
kept_h2o = h2o.select_tokens_to_keep(importance, budget)

print(f"Seq len: {seq_len}, Budget: {budget}")
print(f"\nH2O keeps {len(kept_h2o)} tokens:")
print([tokens[i] for i in kept_h2o[:20]])

evicted = set(range(seq_len)) - set(kept_h2o.tolist())
print(f"\nH2O evicts {len(evicted)} tokens:")
print([tokens[i] for i in sorted(evicted)[:20]])
```

Read the evicted tokens. Are they mostly stopwords and punctuation? Good. Are important content words being evicted? That's the failure mode your graph eviction will fix.

---

### Day 4 Checkpoint ✅
- [ ] `H2OEviction` and `RandomEviction` both work
- [ ] `eviction_demo.py` output shows H2O keeping semantically meaningful tokens
- [ ] You can identify at least one case where H2O evicts something that seems important
- [ ] Unit tests: `pytest tests/test_eviction.py`

---

---

# DAY 5 — Token Graph Builder (Part 1)
### Goal: Build the graph data structure and populate it from attention scores

---

### Read First (1 hr)
- PyG (PyTorch Geometric) `Data` class docs — https://pytorch-geometric.readthedocs.io/en/latest/get_started/introduction.html
- NetworkX: betweenness centrality — https://networkx.org/documentation/stable/reference/algorithms/centrality.html
- Key design decision to understand: *why chunk tokens into groups of 64 instead of using individual tokens as nodes?*

---

### Code: `memory/token_graph.py` (~180 lines) — WRITE BY HAND

```python
# memory/token_graph.py
import torch
import networkx as nx
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

@dataclass
class GraphNode:
    """Represents a chunk of tokens as a graph node."""
    node_id: int
    start_token: int         # first token index in this chunk
    end_token: int           # last token index (exclusive)
    importance_score: float  # average attention received
    centrality: float = 0.0  # betweenness centrality (computed later)
    
    @property
    def chunk_size(self) -> int:
        return self.end_token - self.start_token
    
    def contains_token(self, token_idx: int) -> bool:
        return self.start_token <= token_idx < self.end_token


class TokenGraph:
    """
    Dynamic graph of token chunks constructed from attention patterns.
    
    Nodes: chunks of `chunk_size` tokens
    Edges: weighted by average attention flow between chunks
    
    This is the core data structure of STARK's novel contribution.
    """
    
    def __init__(
        self, 
        chunk_size: int = 64,
        edge_threshold: float = 0.05,
    ):
        self.chunk_size = chunk_size
        self.edge_threshold = edge_threshold
        
        self.G = nx.DiGraph()
        self.nodes: Dict[int, GraphNode] = {}
        
        self._built = False
    
    def build(
        self, 
        attn_matrix: torch.Tensor,
        tokens: Optional[List[str]] = None
    ):
        """
        Build graph from attention matrix.
        
        attn_matrix: [seq_len, seq_len] — averaged across layers and heads
        tokens: optional list of token strings for debugging
        """
        seq_len = attn_matrix.shape[0]
        
        # ── Step 1: Chunk the sequence ──────────────────────────
        n_full_chunks = seq_len // self.chunk_size
        if n_full_chunks == 0:
            raise ValueError(f"Sequence too short ({seq_len}) for chunk_size={self.chunk_size}")
        
        # Use only full chunks (drop remainder tokens for now)
        effective_len = n_full_chunks * self.chunk_size
        attn_matrix = attn_matrix[:effective_len, :effective_len]
        
        # ── Step 2: Aggregate attention to chunk level ──────────
        # Reshape: [n_chunks, chunk_size, n_chunks, chunk_size]
        # Then mean over chunk_size dims → [n_chunks, n_chunks]
        chunk_attn = attn_matrix.reshape(
            n_full_chunks, self.chunk_size,
            n_full_chunks, self.chunk_size
        ).mean(dim=[1, 3])   # → [n_chunks, n_chunks]
        
        # ── Step 3: Create nodes ────────────────────────────────
        self.G.clear()
        self.nodes.clear()
        
        for i in range(n_full_chunks):
            # importance = average attention RECEIVED by this chunk
            importance = chunk_attn[:, i].mean().item()
            
            node = GraphNode(
                node_id=i,
                start_token=i * self.chunk_size,
                end_token=(i + 1) * self.chunk_size,
                importance_score=importance,
            )
            self.nodes[i] = node
            self.G.add_node(
                i,
                importance=importance,
                start=node.start_token,
                end=node.end_token,
            )
        
        # ── Step 4: Create edges ────────────────────────────────
        for i in range(n_full_chunks):
            for j in range(n_full_chunks):
                if i == j:
                    continue
                weight = chunk_attn[i, j].item()
                if weight > self.edge_threshold:
                    self.G.add_edge(i, j, weight=weight)
        
        self._built = True
        return self
    
    def stats(self) -> dict:
        """Summary statistics of the graph."""
        if not self._built:
            return {}
        return {
            "num_nodes": self.G.number_of_nodes(),
            "num_edges": self.G.number_of_edges(),
            "avg_degree": sum(dict(self.G.degree()).values()) / max(self.G.number_of_nodes(), 1),
            "density": nx.density(self.G),
        }
    
    def get_node_for_token(self, token_idx: int) -> Optional[GraphNode]:
        """Find which node contains a given token index."""
        for node in self.nodes.values():
            if node.contains_token(token_idx):
                return node
        return None
    
    def get_neighbors(self, node_id: int, direction: str = "both") -> List[int]:
        """Get neighboring node IDs."""
        if direction == "out":
            return list(self.G.successors(node_id))
        elif direction == "in":
            return list(self.G.predecessors(node_id))
        else:
            return list(set(self.G.successors(node_id)) | 
                       set(self.G.predecessors(node_id)))
```

---

### Test it manually:

```python
# test_day5.py
import torch
from engine.model_wrapper import ModelWrapper
from memory.token_graph import TokenGraph

text = "The quick brown fox jumps over the lazy dog. " * 20  # make it long enough

wrapper = ModelWrapper("meta-llama/Llama-3.2-1B-Instruct")
result = wrapper.forward(text)

# get full attention matrix from layer 8 (mid-network, most informative)
attn_matrix = wrapper.attn_store.layer_data[8].weights[0].mean(dim=0)  # [seq, seq]

graph = TokenGraph(chunk_size=32, edge_threshold=0.02)
graph.build(attn_matrix, tokens=result['tokens'])

print(graph.stats())
# Expected: num_nodes ~= seq_len/32, num_edges > 0, density > 0
```

---

### Day 5 Checkpoint ✅
- [ ] `TokenGraph.build()` completes without error on a 512-token input
- [ ] `stats()` shows non-zero edges and reasonable density (0.01–0.3)
- [ ] You can call `get_node_for_token(idx)` and get the right node back

---

---

# DAY 6 — Centrality Computation + Graph Eviction
### Goal: Compute betweenness centrality and build your novel eviction policy

---

### Code: `memory/centrality.py` (~80 lines) — WRITE BY HAND

```python
# memory/centrality.py
import networkx as nx
import torch
from typing import Dict, Optional
from .token_graph import TokenGraph

class CentralityComputer:
    """
    Computes structural importance of nodes in the token graph.
    Uses betweenness centrality as the primary signal.
    """
    
    def compute_betweenness(
        self, 
        graph: TokenGraph,
        normalized: bool = True,
        k: Optional[int] = None,  # if set, use approximate (sample k nodes)
    ) -> Dict[int, float]:
        """
        Betweenness centrality: fraction of all-pairs shortest paths
        that pass through each node.
        
        High betweenness = structural bridge = important to preserve.
        
        k: number of pivot nodes for approximation.
           Use k = sqrt(num_nodes) for good speed/accuracy tradeoff.
        """
        if k is None and graph.G.number_of_nodes() > 100:
            import math
            k = max(10, int(math.sqrt(graph.G.number_of_nodes())))
        
        centrality = nx.betweenness_centrality(
            graph.G,
            weight='weight',
            normalized=normalized,
            k=k,              # None = exact, int = approximate
        )
        
        # Update nodes in the graph object
        for node_id, score in centrality.items():
            if node_id in graph.nodes:
                graph.nodes[node_id].centrality = score
        
        return centrality
    
    def compute_hybrid_importance(
        self,
        graph: TokenGraph,
        centrality: Dict[int, float],
        alpha: float = 0.5,   # weight for attention frequency
        beta: float = 0.5,    # weight for betweenness centrality
    ) -> Dict[int, float]:
        """
        Combines attention frequency + structural centrality.
        
        hybrid_score(v) = alpha * normalize(attention_freq(v))
                        + beta  * normalize(betweenness(v))
        """
        # Extract raw scores
        attn_scores = {nid: node.importance_score 
                      for nid, node in graph.nodes.items()}
        
        # Normalize to [0, 1]
        def normalize(d: dict) -> dict:
            vals = list(d.values())
            min_v, max_v = min(vals), max(vals)
            if max_v == min_v:
                return {k: 0.5 for k in d}
            return {k: (v - min_v) / (max_v - min_v) for k, v in d.items()}
        
        attn_norm = normalize(attn_scores)
        cent_norm = normalize(centrality)
        
        hybrid = {}
        for node_id in graph.nodes:
            hybrid[node_id] = (
                alpha * attn_norm.get(node_id, 0) +
                beta  * cent_norm.get(node_id, 0)
            )
        
        return hybrid
```

---

### Code: `eviction/graph_evict.py` (~90 lines) — WRITE BY HAND

```python
# eviction/graph_evict.py
import torch
from typing import Optional, Dict
from .base import EvictionPolicy
from memory.token_graph import TokenGraph
from memory.centrality import CentralityComputer

class GraphEviction(EvictionPolicy):
    """
    STARK's novel eviction policy.
    
    Unlike H2O (attention frequency only), this preserves tokens
    that are structurally important in the reasoning graph —
    specifically, tokens with high betweenness centrality that
    act as bridges between reasoning chains.
    
    Key hypothesis: bridge tokens have low attention frequency
    but high betweenness — H2O systematically evicts them,
    causing multi-hop reasoning failures.
    """
    
    def __init__(
        self,
        alpha: float = 0.4,   # attention frequency weight
        beta: float = 0.6,    # betweenness centrality weight
        recent_window: int = 32,
        chunk_size: int = 64,
        edge_threshold: float = 0.05,
    ):
        self.alpha = alpha
        self.beta = beta
        self.recent_window = recent_window
        self.chunk_size = chunk_size
        self.edge_threshold = edge_threshold
        self.centrality_computer = CentralityComputer()
    
    def select_tokens_to_keep(
        self,
        importance_scores: torch.Tensor,
        budget: int,
        protected_indices: Optional[torch.Tensor] = None,
        attn_matrix: Optional[torch.Tensor] = None,  # required for graph
    ) -> torch.Tensor:
        """
        Select tokens to keep using graph-structural importance.
        Falls back to H2O if attn_matrix not provided.
        """
        seq_len = importance_scores.shape[0]
        
        if budget >= seq_len:
            return torch.arange(seq_len)
        
        # ── Fallback: no matrix provided ───────────────────────
        if attn_matrix is None:
            from .h2o import H2OEviction
            return H2OEviction(self.recent_window).select_tokens_to_keep(
                importance_scores, budget
            )
        
        # ── Step 1: Build token graph ───────────────────────────
        graph = TokenGraph(
            chunk_size=self.chunk_size,
            edge_threshold=self.edge_threshold
        )
        try:
            graph.build(attn_matrix)
        except ValueError:
            # sequence too short for chunking — fall back to H2O
            from .h2o import H2OEviction
            return H2OEviction(self.recent_window).select_tokens_to_keep(
                importance_scores, budget
            )
        
        # ── Step 2: Compute centrality ──────────────────────────
        centrality = self.centrality_computer.compute_betweenness(graph)
        
        hybrid_scores = self.centrality_computer.compute_hybrid_importance(
            graph, centrality, alpha=self.alpha, beta=self.beta
        )
        
        # ── Step 3: Map chunk scores back to token scores ───────
        token_hybrid_scores = torch.zeros(seq_len)
        for node_id, score in hybrid_scores.items():
            node = graph.nodes[node_id]
            token_hybrid_scores[node.start_token:node.end_token] = score
        
        # For tokens not in any chunk (remainder), use original importance
        uncovered = token_hybrid_scores == 0
        token_hybrid_scores[uncovered] = importance_scores[uncovered]
        
        # ── Step 4: Always keep recent window ──────────────────
        recent_start = max(0, seq_len - self.recent_window)
        for i in range(recent_start, seq_len):
            token_hybrid_scores[i] = float('inf')
        
        # ── Step 5: Select top-budget tokens ───────────────────
        topk = torch.topk(token_hybrid_scores, k=budget)
        return topk.indices.sort().values
    
    @property
    def name(self) -> str:
        return f"GraphEviction(α={self.alpha},β={self.beta})"
```

---

### Day 6 Checkpoint ✅
- [ ] `CentralityComputer.compute_betweenness()` returns a dict of scores
- [ ] `GraphEviction.select_tokens_to_keep()` runs end-to-end without errors
- [ ] Print top-5 nodes by betweenness. Do they correspond to semantically important positions?
- [ ] Compare GraphEviction vs H2O kept tokens on your test text — do they differ?

---

---

# DAY 7 — Integration + First Benchmark
### Goal: All components wired together, first real comparison numbers

---

### Build the comparison runner — `run_benchmark.py` (~150 lines):

```python
# run_benchmark.py
"""
STARK Benchmark: Compare eviction policies on multi-hop QA.
Produces a comparison table: Full KV | H2O | Random | GraphEviction
"""

import torch
import json
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
from engine.model_wrapper import ModelWrapper
from eviction.h2o import H2OEviction
from eviction.random_evict import RandomEviction
from eviction.graph_evict import GraphEviction

def run_policy_on_example(
    wrapper: ModelWrapper,
    question: str,
    context: str,
    answer: str,
    policy,
    budget_ratio: float = 0.5,
) -> dict:
    """
    Run one eviction policy on one QA example.
    Returns: dict with 'correct' bool and 'kept_tokens' list
    """
    full_text = f"Context: {context}\n\nQuestion: {question}\nAnswer:"
    
    result = wrapper.forward(full_text)
    importance = result['importance']
    tokens = result['tokens']
    seq_len = len(tokens)
    budget = int(seq_len * budget_ratio)
    
    # get attn matrix for graph-based policies
    attn_matrix = None
    if hasattr(policy, 'alpha'):  # GraphEviction
        mid_layer = len(wrapper.attn_store.layer_data) // 2
        attn_matrix = wrapper.attn_store.layer_data[mid_layer].weights[0].mean(0)
    
    kept_indices = policy.select_tokens_to_keep(
        importance, budget, attn_matrix=attn_matrix
    )
    
    # reconstruct text from kept tokens
    kept_tokens = [tokens[i] for i in kept_indices.tolist()]
    kept_text = wrapper.tokenizer.convert_tokens_to_string(kept_tokens)
    
    # check if answer appears in context surviving eviction
    answer_lower = answer.lower().strip()
    kept_lower = kept_text.lower()
    correct = answer_lower in kept_lower
    
    return {
        "correct": correct,
        "kept_ratio": len(kept_indices) / seq_len,
        "seq_len": seq_len,
    }


def main():
    # Load 50 HotpotQA examples
    print("Loading HotpotQA...")
    dataset = load_dataset("hotpot_qa", "distractor", split="validation[:50]")
    
    print("Loading model...")
    wrapper = ModelWrapper("meta-llama/Llama-3.2-1B-Instruct")
    
    policies = {
        "Full KV (no eviction)": None,
        "Random (50% budget)":   RandomEviction(seed=42),
        "H2O (50% budget)":      H2OEviction(recent_window=32),
        "GraphEviction (50%)":   GraphEviction(alpha=0.4, beta=0.6),
    }
    
    results = {name: [] for name in policies}
    
    for example in tqdm(dataset, desc="Evaluating"):
        question = example['question']
        context  = " ".join([f["sentences_str"][0] 
                             for f in example['context']['sentences']][:3])
        answer   = example['answer']
        
        for policy_name, policy in policies.items():
            if policy is None:
                # Full KV: just check if answer in full context
                results[policy_name].append(answer.lower() in context.lower())
            else:
                r = run_policy_on_example(
                    wrapper, question, context, answer, policy
                )
                results[policy_name].append(r['correct'])
    
    # ── Print results table ───────────────────────────────────
    print("\n" + "="*60)
    print("STARK BENCHMARK RESULTS — HotpotQA (50 examples, 50% KV budget)")
    print("="*60)
    print(f"{'Policy':<30} {'Accuracy':>10} {'vs Full KV':>12}")
    print("-"*60)
    
    full_kv_acc = sum(results["Full KV (no eviction)"]) / 50
    
    for name, correct_list in results.items():
        acc = sum(correct_list) / len(correct_list)
        delta = acc - full_kv_acc
        delta_str = f"{delta:+.1%}" if name != "Full KV (no eviction)" else "  baseline"
        print(f"{name:<30} {acc:>10.1%} {delta_str:>12}")
    
    print("="*60)


if __name__ == "__main__":
    main()
```

Run this. Get the numbers. That table is your result.

---

### Day 7 Checkpoint ✅
- [ ] `run_benchmark.py` completes on 50 HotpotQA examples
- [ ] All 4 policies produce accuracy numbers
- [ ] GraphEviction ≥ H2O (even by 1–2%) → you have a result
- [ ] If GraphEviction < H2O → go back and tune alpha/beta weights

---

---

# DAY 8 — Perplexity Benchmark + Profiling
### Goal: Second evaluation metric + measure your system's overhead

---

### Code: `benchmarks/perplexity.py` (~80 lines) — WRITE BY HAND

```python
# benchmarks/perplexity.py
"""
Measures perplexity degradation under each eviction policy.
Lower perplexity = better language model quality preserved.
"""
import torch
import math
from engine.model_wrapper import ModelWrapper
from eviction.base import EvictionPolicy

def compute_perplexity_with_eviction(
    wrapper: ModelWrapper,
    text: str,
    policy: EvictionPolicy,
    budget_ratio: float = 0.5,
) -> float:
    """
    Approximate perplexity after eviction.
    Uses cross-entropy loss on the tokens that survive eviction.
    """
    # YOUR IMPLEMENTATION
    # 1. tokenize text
    # 2. run forward pass to get importance scores
    # 3. apply eviction policy to get kept indices
    # 4. compute loss only on kept token positions
    # 5. return exp(mean_loss) as perplexity
    pass
```

---

### Code: `profiler/memory_profiler.py` (~70 lines) — WRITE BY HAND

```python
# profiler/memory_profiler.py
import torch
import time
from contextlib import contextmanager
from dataclasses import dataclass

@dataclass
class ProfileResult:
    wall_time_ms: float
    gpu_memory_allocated_mb: float
    gpu_memory_reserved_mb: float
    graph_construction_ms: float = 0.0
    centrality_computation_ms: float = 0.0

@contextmanager
def timer(label: str, results: dict):
    start = time.perf_counter()
    yield
    end = time.perf_counter()
    results[label] = (end - start) * 1000  # ms

class MemoryProfiler:
    def profile_eviction(self, policy, importance, budget, attn_matrix=None):
        """Profile time breakdown for an eviction policy."""
        timings = {}
        
        with timer("total", timings):
            if attn_matrix is not None and hasattr(policy, 'alpha'):
                with timer("graph_build", timings):
                    from memory.token_graph import TokenGraph
                    g = TokenGraph()
                    g.build(attn_matrix)
                
                with timer("centrality", timings):
                    from memory.centrality import CentralityComputer
                    CentralityComputer().compute_betweenness(g)
            
            policy.select_tokens_to_keep(importance, budget, 
                                          attn_matrix=attn_matrix)
        
        mem = torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else 0
        
        return ProfileResult(
            wall_time_ms=timings.get("total", 0),
            gpu_memory_allocated_mb=mem,
            gpu_memory_reserved_mb=torch.cuda.memory_reserved() / 1e6 if torch.cuda.is_available() else 0,
            graph_construction_ms=timings.get("graph_build", 0),
            centrality_computation_ms=timings.get("centrality", 0),
        )
```

Run profiling on GraphEviction and report:
- Total overhead vs H2O (target: <5% of inference time)
- Graph construction time alone
- Centrality computation time alone

---

### Day 8 Checkpoint ✅
- [ ] Perplexity scores for all 4 policies on WikiText-2 (200 samples)
- [ ] Profiling table: time breakdown for H2O vs GraphEviction
- [ ] Graph overhead is <10% of total inference time (if not, tune chunk_size up)

---

---

# DAY 9 — Visualization + Full Integration Test
### Goal: Make results visible and verify everything works end-to-end

---

### `notebooks/visualize_graph.ipynb` — OK to use AI for matplotlib boilerplate

Key visualizations to produce:

**Viz 1: Token importance heatmap**
- X-axis: token position, Y-axis: importance score
- Show both H2O score and Graph centrality score side by side
- Highlight where they disagree (these are the "bridge tokens" you're preserving)

**Viz 2: Token graph network plot**
```python
import networkx as nx
import matplotlib.pyplot as plt

# node color = betweenness centrality (red = high, blue = low)
# node size = attention frequency
# edge width = attention weight

pos = nx.spring_layout(graph.G, seed=42)
centrality_values = [graph.nodes[n].centrality for n in graph.G.nodes()]
attn_values = [graph.nodes[n].importance_score * 500 for n in graph.G.nodes()]

nx.draw_networkx(
    graph.G, pos,
    node_color=centrality_values, cmap='RdYlBu_r',
    node_size=attn_values,
    with_labels=True, font_size=6,
    edge_color='gray', alpha=0.7, arrows=True
)
plt.colorbar(plt.cm.ScalarMappable(cmap='RdYlBu_r'), label='Betweenness Centrality')
plt.title("STARK Token Graph — Node color=centrality, size=attention freq")
plt.savefig("token_graph.png", dpi=150, bbox_inches='tight')
```

**Viz 3: Side-by-side eviction comparison**
Show which tokens each policy keeps/evicts on the same input.

---

### Day 9 Checkpoint ✅
- [ ] `token_graph.png` saved — graph is visually readable
- [ ] Importance comparison plot saved
- [ ] `python run_benchmark.py` runs clean from scratch with no errors
- [ ] All pytest tests pass: `pytest tests/ -v`

---

---

# DAY 10 — README + Final Polish
### Goal: Repo is presentable to anyone — advisor, interviewer, conference reviewer

---

### README.md structure (AI-assisted is fine here):

```markdown
# STARK
### Structural Token Attention Retention Kernel

> A transformer KV cache framework that replaces frequency-based eviction 
> with graph-structural importance scoring.

## The Problem

Existing KV cache eviction methods (H2O, SnapKV) make local decisions:
keep the tokens that got attended to most often. This systematically discards
"bridge" tokens — tokens with low attention frequency but high structural
importance in multi-hop reasoning chains.

## Our Approach

STARK constructs a dynamic token graph from live attention patterns and uses
betweenness centrality to identify and preserve bridge tokens.

## Results

| Policy | HotpotQA Accuracy | Perplexity | Overhead |
|---|---|---|---|
| Full KV (baseline) | XX% | XX | — |
| Random (50% budget) | XX% | XX | <1ms |
| H2O (50% budget) | XX% | XX | ~2ms |
| STARK Graph Eviction | XX% | XX | ~Xms |

## Quick Start
...

## Architecture
[embed the STARK diagram]

## Implementation Notes
Days 1–10 build plan, what each module does...
```

---

### Final checklist before calling it done:

- [ ] `git log` shows daily commits with meaningful messages
- [ ] `pytest tests/ -v` — 0 failures
- [ ] `python run_benchmark.py` — runs in <5 min, produces table
- [ ] README has the actual result numbers filled in
- [ ] `token_graph.png` and `attn_pattern_day1.png` in repo
- [ ] Every function in `eviction/` and `memory/` has a docstring
- [ ] `requirements.txt` is complete and pinned

---

---

## Summary Table

| Day | Build | Core Skill Practiced | Checkpoint |
|---|---|---|---|
| 1 | Study + visualization | Transformer attention mechanics | attn_pattern_day1.png |
| 2 | Block allocator | Systems design, Python dataclasses | 5 unit tests pass |
| 3 | Attention hooks | PyTorch hooks, HF internals | Top-5 tokens make sense |
| 4 | H2O eviction | Algorithm implementation | eviction_demo.py works |
| 5 | Token graph builder | Graph construction, PyG | stats() shows edges |
| 6 | Centrality + GraphEviction | Graph algorithms, novel policy | Scores differ from H2O |
| 7 | Integration + benchmark | End-to-end wiring | Results table printed |
| 8 | Perplexity + profiling | Evaluation methodology | Overhead measured |
| 9 | Visualization | Scientific communication | token_graph.png saved |
| 10 | README + polish | Research presentation | Repo is shareable |

---

## The One Number That Matters

After Day 7 you will have this table. If this one cell is green:

```
GraphEviction accuracy ≥ H2O accuracy at 50% KV budget
```

You have a real result. Everything else is presentation.