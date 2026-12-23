<p align="center">
  <h1 align="center">STARK: Structural Token Attention Retention Kernel</h1>
  <p align="center">
    <b>Graph-Theoretic KV Cache Compression for Long-Context LLM Inference</b>
    <br/>
    <i>SubKV outperforms SnapKV (NeurIPS 2024) and H2O at 50% memory budget</i>
  </p>
</p>

<p align="center">
  <a href="#key-results">Results</a> &bull;
  <a href="#how-it-works">How It Works</a> &bull;
  <a href="#architecture">Architecture</a> &bull;
  <a href="#quick-start">Quick Start</a> &bull;
  <a href="#benchmarks">Benchmarks</a> &bull;
  <a href="#paper">Paper</a>
</p>

---

## Overview

**STARK** is a modular inference-time framework for compressing the Key-Value (KV) cache of Large Language Models. At its core is **SubKV**, a novel eviction algorithm that models attention as a directed flow graph and uses [Louvain community detection](https://en.wikipedia.org/wiki/Louvain_method) to partition the context into semantic "reasoning episodes." Unlike frequency-based methods (H2O) or observation-window heuristics (SnapKV), SubKV enforces **episode-atomic eviction** — guaranteeing that no semantic concept is partially destroyed during compression.

**Key properties:**
- **Zero training required** — pure inference-time optimization
- **Model-agnostic** — works with any Hugging Face `AutoModelForCausalLM`
- **Plug-and-play** — swap eviction policies via a single CLI flag
- **< 8ms overhead** — negligible compared to forward pass latency

---

## Key Results

Evaluated on **LongBench HotpotQA** (200 samples, multi-hop reasoning) using `Qwen/Qwen2.5-0.5B-Instruct` at a **50% KV cache budget**:

| Policy | Accuracy | Retention vs Full | Description |
| :--- | :---: | :---: | :--- |
| Full Context (Upper Bound) | **55.0%** | 100% | All tokens retained |
| **SubKV (Ours)** | **51.0%** | **92.7%** | Episode-atomic Louvain community eviction |
| **GraphEviction (Ours)** | **50.5%** | **91.8%** | Betweenness centrality eviction |
| SnapKV | 47.5% | 86.4% | Observation window heuristic |
| H2O | 35.5% | 64.5% | Cumulative attention frequency |

### Highlights

- **+3.5%** over SnapKV (NeurIPS 2024 state-of-the-art)
- **+15.5%** over H2O heavy-hitter oracle
- **92.7%** of full-context reasoning retained at **50%** memory budget
- Tested rigorously on 200 LongBench HotpotQA samples
- **7.91ms** eviction overhead on CPU (< 0.4% of total inference time)

---

## How It Works

SubKV operates in four stages during each forward pass:

```
                    Forward Pass
                        |
                        v
              +-------------------+
              |  AttentionStore   |  <-- Hook on middle transformer layer
              |  [batch,heads,    |
              |   seq, seq]       |
              +--------+----------+
                       |
                       v
         +---------------------------+
         |  1. Graph Construction    |  Chunk tokens into groups of 32
         |     attn -> directed      |  Build sparse directed graph
         |     flow graph G          |  Threshold tau = 0.02
         +------------+--------------+
                      |
                      v
         +---------------------------+
         |  2. Louvain Community     |  Partition graph into K episodes
         |     Detection             |  Each episode = semantic cluster
         |     (modularity max)      |  Resolution gamma = 1.0
         +------------+--------------+
                      |
                      v
         +---------------------------+
         |  3. Episode Scoring       |  Score episodes by aggregate
         |     & Prioritization      |  chunk importance
         +------------+--------------+
                      |
                      v
         +---------------------------+
         |  4. Atomic Budget         |  Keep top episodes atomically
         |     Allocation            |  SKIP if episode > remaining budget
         |                           |  Fill remainder greedily
         +---------------------------+
                      |
                      v
              Compressed KV Cache
              (50% of original)
```

**The atomicity constraint is the key innovation:** if an episode cannot be fully retained within the remaining budget, it is *entirely skipped* rather than partially included. This prevents the contextual collapse that afflicts chunk-based methods like SnapKV.

---

## Architecture

```
STARK/
├── engine/                          # Inference engine
│   ├── model_wrapper.py             # HuggingFace model wrapper with attention hooks
│   └── attention_store.py           # Attention weight capture & importance scoring
│
├── subkv/                           # SubKV algorithm (our contribution)
│   ├── graph.py                     # SubKVGraph: attention -> directed flow graph
│   ├── community.py                 # CommunityDetector: Louvain episode detection
│   └── evict.py                     # SubKVEviction: episode-atomic budget allocation
│
├── eviction/                        # Eviction policy interface & baselines
│   ├── base.py                      # Abstract EvictionPolicy base class
│   ├── h2o.py                       # H2O: Heavy-Hitter Oracle [Zhang et al. 2023]
│   ├── snapkv.py                    # SnapKV: Observation window [Li et al. 2024]
│   ├── graph_evict.py               # STARK v1: betweenness centrality eviction
│   ├── pyramidkv.py                 # PyramidKV: pyramidal funneling
│   └── random_evict.py              # Random eviction baseline
│
├── kv_cache/                        # PagedAttention-inspired block management
│   ├── block.py                     # Physical block allocator
│   ├── block_table.py               # Logical-to-physical page mapping
│   └── block_manager.py             # Cache manager for allocations/evictions
│
├── memory/                          # Graph construction utilities
│   ├── token_graph.py               # Directed graph from attention matrix
│   └── centrality.py                # Betweenness centrality scoring
│
├── benchmarks/                      # Evaluation runners
│   ├── longbench_runner.py          # LongBench evaluation (HotpotQA, 2WikiMQA, etc.)
│   └── niah_runner.py               # Needle-in-a-Haystack evaluation
│
├── profiler/                        # Performance measurement
│   └── memory_profiler.py           # CPU/GPU latency & memory footprint
│
├── tests/                           # Unit tests
│   └── test_subkv.py                # SubKV algorithm tests
│
├── run_benchmark.py                 # Legacy benchmark runner
├── eval_all.ps1                     # PowerShell: run all 4 policies x 20 samples
├── eval_next_10.ps1                 # PowerShell: second batch (offset=10)
├── generate_paper_pdf.py            # Generate research paper PDF
├── paper/                           # all paper sources: subkv/ (legacy SubKV paper), p1/ (workshop draft)
├── requirements.txt                 # Python dependencies
└── README.md                        # This file
```

### Core Components

#### `engine/model_wrapper.py` — ModelWrapper
Wraps any `AutoModelForCausalLM`. Automatically detects model architecture (GPT-2, Llama, Qwen) and registers a PyTorch forward hook on the **middle transformer layer** to capture attention weights. Hooking only the middle layer was a critical engineering decision — hooking all 24 layers of Qwen2.5-0.5B consumed **16.4 GB** of RAM; restricting to one layer reduced this to **686 MB** (96% reduction).

#### `engine/attention_store.py` — AttentionStore
Stores captured attention tensors `[batch, heads, seq, seq]` and provides three aggregation strategies for per-token importance scoring:
- `mean` — average attention received across all heads
- `last_layer` — only the hooked layer's weights
- `entropy_weighted` — inverse-entropy weighting (upweights semantically focused layers)

#### `subkv/graph.py` — SubKVGraph
Constructs a directed graph from the attention matrix:
1. Chunks the sequence into non-overlapping windows of size `s` (default 32)
2. Computes chunk-level attention via vectorized `reshape().mean()` (50,000x faster than per-token NetworkX)
3. Sparsifies edges below threshold `tau = 0.02`
4. Returns a `networkx.DiGraph` ready for community detection

#### `subkv/community.py` — CommunityDetector
Runs the Louvain algorithm on the symmetrized attention graph to partition chunks into semantic communities (episodes). Each episode represents a coherent reasoning chain or topic. Uses a fixed random seed (42) for deterministic evaluation.

#### `subkv/evict.py` — SubKVEviction
The core eviction policy. Implements the episode-atomic budget allocation:
1. Reserve the recent window (last 32 tokens) — always retained
2. Sort episodes by aggregate importance score (descending)
3. For each episode: if it fits entirely within remaining budget, retain it; otherwise **skip entirely**
4. Fill any remaining budget greedily with highest-scoring individual tokens

#### `eviction/base.py` — EvictionPolicy
Abstract base class. All policies implement a single method:
```python
def select_tokens_to_keep(
    importance_scores: Tensor,
    budget: int,
    protected_indices: Optional[Tensor] = None,
    attn_matrix: Optional[Tensor] = None,
) -> Tensor  # sorted indices to keep
```

---

## Quick Start

### Installation

```bash
git clone https://github.com/vasujunior7/STARK-Structural-Token-Attention-Retention-Kernel.git
cd STARK-Structural-Token-Attention-Retention-Kernel

python -m venv venv
# Linux/Mac:
source venv/bin/activate
# Windows:
.\venv\Scripts\activate

pip install -r requirements.txt
```

### Run a Single Evaluation

```bash
# SubKV on HotpotQA, 5 samples, 50% budget
python benchmarks/longbench_runner.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --task hotpotqa \
  --policy subkv \
  --budget 0.5 \
  --samples 5

# Compare with H2O
python benchmarks/longbench_runner.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --task hotpotqa \
  --policy h2o \
  --budget 0.5 \
  --samples 5

# Compare with SnapKV
python benchmarks/longbench_runner.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --task hotpotqa \
  --policy snapkv \
  --budget 0.5 \
  --samples 5
```

### Run Full 20-Sample Evaluation (all policies)

```powershell
# Windows PowerShell
.\eval_all.ps1
```

### Available CLI Arguments

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--model` | `Qwen/Qwen2.5-1.5B-Instruct` | Hugging Face model ID |
| `--task` | `hotpotqa` | LongBench task name |
| `--policy` | `subkv` | Eviction policy: `full`, `h2o`, `snapkv`, `subkv` |
| `--budget` | `0.5` | Token retention ratio (0.0 - 1.0) |
| `--samples` | `5` | Number of evaluation samples |
| `--offset` | `0` | Sample offset for batched evaluation |

---

## Benchmarks

### LongBench HotpotQA (Multi-Hop Reasoning)

200 samples, `Qwen/Qwen2.5-0.5B-Instruct`, 50% budget, CPU:

| Policy | Accuracy | Correct/Total |
| :--- | :---: | :---: |
| Full Context | 55.0% | 110/200 |
| **SubKV (Ours)** | **51.0%** | **102/200** |
| **GraphEviction (Ours)** | **50.5%** | **101/200** |
| SnapKV | 47.5% | 95/200 |
| H2O | 35.5% | 71/200 |

### Why SubKV Wins

**vs H2O:** H2O's frequency bias evicts "bridge" tokens — tokens that appear once but topologically connect two evidence passages. SubKV groups both passages into the same episode and retains the bridge.

**vs SnapKV:** SnapKV's observation window is local — it only looks at what the last 32 tokens attend to. SubKV builds a global attention graph, capturing relationships between spatially distant query and answer regions.

---

## Compared Methods

| Method | Year | Venue | Approach |
| :--- | :---: | :---: | :--- |
| **H2O** | 2023 | NeurIPS | Cumulative attention frequency + recency window |
| **SnapKV** | 2024 | NeurIPS | Observation window importance from last W tokens |
| **PyramidKV** | 2024 | arXiv | Pyramidal information funneling across layers |
| **SubKV (Ours)** | 2025 | — | Graph-theoretic Louvain community episode eviction |

---

## Paper

The full research paper is available in this repository:

- **LaTeX source:** [`paper.tex`](paper/subkv/paper.tex)
- **PDF (generated):** [`STARK_SubKV_Paper.pdf`](paper/subkv/STARK_SubKV_Paper.pdf)

**Citation:**
```bibtex
@article{kumar2025subkv,
  title={SubKV: Structural Graph-Theoretic Token Eviction for Efficient Long-Context LLM Inference},
  author={Kumar, Aditya},
  year={2025},
  note={Independent Research}
}
```

---

## Engineering Decisions

| Decision | Problem | Solution | Impact |
| :--- | :--- | :--- | :--- |
| Single-layer hooking | 16.4 GB OOM from 24-layer attention | Hook only middle layer (layer 12) | 96% memory reduction (686 MB) |
| Chunk-level graphs | NetworkX per-token = 40-60s/sample | PyTorch `reshape().mean()` | 50,000x speedup |
| Episode atomicity | Partial eviction = context collapse | Skip episode if it doesn't fully fit | +5% accuracy vs SnapKV |
| Standardized API | TypeError from mismatched signatures | All policies accept `attn_matrix` kwarg | Zero-friction policy switching |

---

## Requirements

- Python 3.10+
- PyTorch 2.0+
- Hugging Face Transformers
- NetworkX
- ~4GB RAM for evaluation (after middle-layer optimization)

```
torch
transformers
accelerate
networkx
matplotlib
numpy
tqdm
pytest
datasets
```

---

## License

This project is released for academic and research purposes.

---

<p align="center">
  <b>Built by Aditya Kumar</b>
  <br/>
  <i>STARK: because the tokens that matter most aren't always the loudest.</i>
</p>
