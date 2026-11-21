# LLM Inference & Graph Memory Framework
## Complete Build Plan, Learning Roadmap & Architecture Blueprint

---

## 🧭 What You're Actually Building (Clarified)

This is NOT a fine-tuning project. This is a **systems project** at the intersection of:
- **Compiler/runtime engineering** (how transformers execute)
- **Memory systems** (how data is stored, evicted, compressed)
- **Graph algorithms** (how attention patterns become semantic graphs)
- **Research ML** (novel KV cache strategies)

Think: vLLM + MemGPT + PyG, fused into one coherent framework.

---

## 📚 PHASE 0 — Knowledge Prerequisites (Read First)

### Tier 1 — Foundations (Non-Negotiable)

| Topic | Resource | Why |
|---|---|---|
| Transformer internals | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | KV cache only makes sense if you deeply understand multi-head attention |
| KV Cache mechanics | [Efficient Memory Management for LLM Serving (PagedAttention)](https://arxiv.org/abs/2309.06180) | The canonical paper; vLLM is built on this |
| FlashAttention | [FA2 paper](https://arxiv.org/abs/2307.08691) + [FA3](https://arxiv.org/abs/2407.08608) | Tiling, SRAM reuse — core to your serving engine |
| Python + CUDA basics | [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) | You will need this the moment you touch custom kernels |
| PyTorch internals | [PyTorch Internals blog (Edward Yang)](http://blog.ezyang.com/2019/05/pytorch-internals/) | Understand autograd, memory allocator, dispatch |

### Tier 2 — KV Cache Research Papers (Core of your project)

| Paper | ArXiv ID | What It Contributes |
|---|---|---|
| **H2O: Heavy-Hitter Oracle** | 2306.14048 | Attention-frequency-based eviction — your first eviction algorithm |
| **SnapKV** | 2404.14469 | Observation-based KV compression; clusters important positions |
| **ScissorHands** | 2305.17118 | Pivot tokens + persistence = structured eviction |
| **StreamingLLM** | 2309.17453 | Attention sinks; infinite-length inference without full KV |
| **PyramidKV** | 2406.02069 | Layer-wise KV allocation based on attention entropy |
| **MagicPIG / LCKV** | 2410.16179 | LSH-based approximate KV retrieval |
| **InfLLM** | 2402.04617 | Offloading KV to CPU, semantic retrieval back to GPU |
| **KVSharer** | 2408.01890 | Cross-layer KV sharing — compression without quality loss |
| **RazorAttention** | 2407.15891 | Remote/local token distinction for compression |
| **GQA** | 2305.13245 | Grouped-query attention; reduces KV cache size natively |

### Tier 3 — Graph + Memory Systems Papers

| Paper | ArXiv ID | What It Contributes |
|---|---|---|
| **MemGPT** | 2310.08560 | Hierarchical memory abstraction for LLM agents |
| **GraphRAG (Microsoft)** | 2404.16130 | Graph-structured retrieval over text; your long-term memory layer |
| **TokenGraph** | 2405.xxxxx | Token-level graph construction from attention |
| **LongMem** | 2306.07174 | Persistent memory banks for transformers |
| **Landmark Attention** | 2305.16300 | Block-level retrieval via landmark tokens |
| **Focused Transformer** | 2307.03170 | Cross-context attention for long documents |
| **Mamba (SSM)** | 2312.00752 | Alternative to attention; understand why graph memory differs |

### Tier 4 — Systems & Implementation Resources

| Resource | Link | Purpose |
|---|---|---|
| **vLLM codebase** | github.com/vllm-project/vllm | Read the scheduler, block manager, worker files |
| **vLLM internals blog** | vllm.ai/blog | Explains PagedAttention implementation decisions |
| **FlashAttention repo** | github.com/Dao-AILab/flash-attention | Study the CUDA kernel organization |
| **LightLLM** | github.com/ModelTC/lightllm | Simpler than vLLM; easier to read for internals |
| **TensorRT-LLM** | github.com/NVIDIA/TensorRT-LLM | Production-grade; too complex to start with, good to study later |
| **Triton language** | triton-lang.org/main/getting-started | Write custom GPU kernels in Python syntax |
| **nanoGPT** | github.com/karpathy/nanoGPT | Start here to understand a minimal transformer runtime |
| **PyTorch Geometric** | pyg.org/docs | Your graph library; used for token graph construction |
| **DGL (Deep Graph Library)** | docs.dgl.ai | Alternative to PyG; better for dynamic graphs |

### Tier 5 — Blogs, Tutorials, Lecture Series

| Resource | URL | What You Get |
|---|---|---|
| Lilian Weng — LLM Memory | lilianweng.github.io/posts/2023-10-25-adv-attack-llm | Comprehensive survey-style coverage |
| Chip Huyen — LLM Production | huyenchip.com/2024/07/25/llm-reasoners.html | Real systems thinking |
| Sebastian Raschka — LLMs from Scratch | github.com/rasbt/LLMs-from-scratch | Chapter-by-chapter implementation |
| Andrej Karpathy — Let's build GPT | youtube.com (search "build GPT karpathy") | Best transformer internals from scratch |
| **vLLM Internals walkthrough** | youtube: "vLLM internals" by the vLLM team | Production scheduler design |
| **Triton tutorials** | triton-lang.org/main/getting-started/tutorials | Custom CUDA-class kernels in Python |
| **GPU MODE Discord/lectures** | github.com/gpu-mode/lectures | Cutting-edge GPU programming for ML |
| **Hazy Research blog** | hazyresearch.stanford.edu/blog | FlashAttention team's deeper dives |

---

## 🏗️ SYSTEM ARCHITECTURE

```
┌─────────────────────────────────────────────────────────────────┐
│                    LLM MEMORY FRAMEWORK                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  INPUT TOKENS                                                    │
│       │                                                          │
│       ▼                                                          │
│  ┌─────────────┐    ┌──────────────────┐                        │
│  │  Tokenizer  │───▶│  Prefill Engine  │                        │
│  └─────────────┘    │  (chunked prefil)│                        │
│                     └────────┬─────────┘                        │
│                              │                                   │
│                              ▼                                   │
│  ┌───────────────────────────────────────────┐                  │
│  │         PAGED KV CACHE MANAGER            │                  │
│  │  ┌──────────┐  ┌──────────┐  ┌─────────┐ │                  │
│  │  │ Block 0  │  │ Block 1  │  │  ...    │ │                  │
│  │  │ (16 tok) │  │ (16 tok) │  │         │ │                  │
│  │  └──────────┘  └──────────┘  └─────────┘ │                  │
│  │  Free Block Pool ◀──── Eviction Engine   │                  │
│  └────────────────────┬──────────────────────┘                  │
│                       │                                          │
│          ┌────────────▼────────────┐                            │
│          │  ATTENTION ANALYZER     │                            │
│          │  • Score aggregation    │                            │
│          │  • Entropy per layer    │                            │
│          │  • Sink detection       │                            │
│          └────────────┬────────────┘                            │
│                       │                                          │
│          ┌────────────▼────────────┐                            │
│          │  TOKEN GRAPH BUILDER    │                            │
│          │  • Nodes = token chunks │                            │
│          │  • Edges = attn weight  │                            │
│          │  • Semantic clustering  │                            │
│          └────────────┬────────────┘                            │
│                       │                                          │
│    ┌──────────────────┼──────────────────┐                     │
│    │                  │                  │                      │
│    ▼                  ▼                  ▼                      │
│  ┌──────────┐  ┌────────────┐  ┌──────────────┐               │
│  │  Graph   │  │  Semantic  │  │  Eviction    │               │
│  │Compressor│  │  Retrieval │  │  Ranker      │               │
│  │(prune    │  │(BFS/DFS on │  │(importance   │               │
│  │ edges)   │  │ token graph│  │ scoring)     │               │
│  └──────────┘  └────────────┘  └──────────────┘               │
│                       │                                          │
│          ┌────────────▼────────────┐                            │
│          │   CONTINUOUS BATCHER    │                            │
│          │   • Iteration-level     │                            │
│          │   • Preemption support  │                            │
│          │   • Prefill/Decode split│                            │
│          └────────────┬────────────┘                            │
│                       ▼                                          │
│                 OUTPUT TOKENS                                    │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🗺️ IDEATION MAP

```
[Core Problem: LLM Memory is Flat & Dumb]
    │
    ├── Root Cause 1: KV cache is append-only, no structure
    │       └── Solution A: PagedAttention (already done by vLLM)
    │       └── Solution B: Graph-aware block grouping (YOUR CONTRIBUTION)
    │
    ├── Root Cause 2: Eviction is naive (LRU, random, frequency)
    │       └── Solution A: Attention-score-based (H2O)
    │       └── Solution B: Graph-topology-based eviction (YOUR CONTRIBUTION)
    │           └── Preserve high-betweenness nodes in the reasoning graph
    │
    ├── Root Cause 3: No semantic retrieval — it's all positional
    │       └── Solution A: Retrieve by embedding similarity (InfLLM)
    │       └── Solution B: Retrieve by graph proximity + attention path (YOUR CONTRIBUTION)
    │
    └── Opportunity Gap: No system combines inference efficiency + graph memory
            └── THIS PROJECT'S POSITION:
                "vLLM-compatible serving engine with a graph memory layer on top"
```

**Adjacent Pivots (if you need to scope down)**
- Just the graph-based eviction module (publishable as a standalone contribution)
- Just the attention analyzer + token graph builder (publishable + reusable by others)
- Just the semantic retrieval layer (direct competitor to InfLLM but cleaner)

**Risk Corners**
- Graph construction overhead may dominate latency gains — profile aggressively
- Attention weights are not perfect proxies for semantic importance (test this assumption early)
- Dynamic graphs are expensive to maintain at token granularity — use chunk granularity instead

**Expansion Vectors**
- Persistent memory across sessions (MemGPT-style but graph-indexed)
- Cross-request KV reuse for shared context (prefix caching 2.0)
- Distilling the graph structure into a smaller model

---

## 🛠️ IMPLEMENTATION PLAN

### Layer Table

| Layer | Component | Tech Choice | Notes |
|---|---|---|---|
| Inference Runtime | Transformer forward pass | PyTorch + Triton kernels | Start with HuggingFace, migrate hot paths to Triton |
| KV Management | Paged block allocator | Pure Python first, then Cython | Replicate vLLM's block_manager.py |
| Attention Analysis | Score aggregation | PyTorch scatter ops | Accumulate per-head, per-layer attention weights |
| Graph Construction | Token graph builder | PyTorch Geometric (PyG) | Use `torch_geometric.data.Data`; nodes=chunks, edges=attention |
| Graph Algorithms | Eviction + retrieval | NetworkX (offline) → DGL (online) | Betweenness centrality for importance; BFS for retrieval |
| Batching | Continuous batcher | Pure Python scheduler | Replicate vLLM's `LLMEngine` scheduler logic |
| Memory Profiling | Profiler | PyTorch Profiler + nsight | Profile CUDA memory, KV footprint, graph overhead |
| Serving API | OpenAI-compatible API | FastAPI | Match vLLM's `/v1/completions` interface |
| Monitoring | Metrics | WandB + Prometheus | Track hit rates, eviction rates, graph density over time |

---

## 🚀 STEP-BY-STEP BUILD ROADMAP

### Phase 0 — Foundations (Weeks 1–3)
**Goal: You can run a transformer and see the KV cache**

- [ ] Clone nanoGPT; instrument it to print KV cache shapes at each layer
- [ ] Read vLLM's `block_manager.py` and `scheduler.py` line by line; write notes
- [ ] Implement a minimal PagedAttention block allocator from scratch (Python only)
- [ ] Run FlashAttention-2 via HuggingFace Transformers, profile memory usage
- [ ] Read H2O paper (2306.14048) — implement the heavy-hitter eviction on top of nanoGPT
- [ ] **Checkpoint**: You can serve GPT-2 with your own paged KV cache and H2O eviction

### Phase 1 — Core Inference Engine (Weeks 4–7)
**Goal: Production-quality serving runtime**

- [ ] Port your paged block allocator to support LLaMA-style GQA (grouped-query attention)
- [ ] Implement continuous batching scheduler (iteration-level, not request-level)
- [ ] Add chunked prefill support (split long prompts into chunks to interleave with decode)
- [ ] Integrate FlashAttention-2 as the attention backend
- [ ] Write an OpenAI-compatible FastAPI server wrapping your engine
- [ ] **Checkpoint**: Serve Llama 3.2 3B at >1000 tokens/sec on a single A100

### Phase 2 — Attention Analyzer (Weeks 8–10)
**Goal: Extract semantic signal from attention patterns**

- [ ] Hook into every attention layer; accumulate attention score matrices (averaged across heads)
- [ ] Implement entropy computation per-layer to identify which layers are "informative"
- [ ] Detect attention sinks (tokens that absorb disproportionate attention, per StreamingLLM)
- [ ] Build an attention profile: for each token position, its average received attention across layers
- [ ] Implement the SnapKV observation window — which positions in the prompt do decoding tokens attend to?
- [ ] **Checkpoint**: For any input, you can produce an attention importance score per token position

### Phase 3 — Token Graph Construction (Weeks 11–14)
**Goal: Build a live graph of token relationships**

- [ ] Define the node representation: each node = a chunk of 16–64 tokens (not individual tokens — too expensive)
- [ ] Define edge construction: edge (u→v) exists if avg attention from chunk u to chunk v > threshold τ
- [ ] Use PyG's `Data` class to store the graph; update incrementally as new tokens arrive
- [ ] Implement graph pruning: remove edges below threshold; merge nodes with high mutual attention
- [ ] Add semantic edges: embed each chunk with a small model (sentence-transformers); connect by cosine similarity
- [ ] Implement betweenness centrality approximation (exact is O(VE), approximate is fine)
- [ ] **Checkpoint**: For a 10K-token document, you can produce and visualize the token graph

### Phase 4 — Graph-Based Memory Strategies (Weeks 15–19)
**Goal: Replace naive eviction with graph-aware policies**

**Eviction:**
- [ ] Replace H2O with graph-betweenness eviction: nodes with low betweenness + low attention score get evicted first
- [ ] Preserve "bridge" nodes (high betweenness) even if they have low recent attention
- [ ] Implement a hybrid score: `importance = α * attention_freq + β * betweenness + γ * recency`
- [ ] Compare vs. H2O and SnapKV on RULER benchmark (long-context benchmark)

**Retrieval:**
- [ ] Implement graph-guided retrieval: given a query token, BFS from its nearest graph node to find related chunks
- [ ] Offload cold KV blocks to CPU; retrieve back to GPU when their graph node is activated
- [ ] Compare vs. InfLLM on RULER + LongBench

**Compression:**
- [ ] Merge highly similar adjacent nodes in the graph (similarity > 0.9)
- [ ] When merging, average their KV vectors (approximate but effective)
- [ ] Track compression ratio vs. perplexity degradation

### Phase 5 — Evaluation & Research (Weeks 20–24)
**Goal: Demonstrate clear wins over baselines**

- [ ] Benchmark on RULER (retrieval, multi-hop, aggregation tasks at 32K–128K context)
- [ ] Benchmark on LongBench (summarization, QA, code)
- [ ] Ablation: attention-only eviction vs. graph-only vs. hybrid
- [ ] Ablation: chunk size 16 vs. 64 vs. 256 tokens
- [ ] Ablation: edge threshold sensitivity
- [ ] Memory profiling: KV footprint reduction % vs. baseline full KV
- [ ] Latency profiling: graph construction overhead as % of total inference time
- [ ] Write up results as a short research paper (target: EMNLP 2026 system track or MLSys)

---

## 📦 RECOMMENDED TECH STACK

| Layer | Tool | Reason |
|---|---|---|
| Language | Python 3.11 + Rust (hot paths later) | Python for iteration speed; Rust for block allocator performance |
| Deep Learning | PyTorch 2.3+ | `torch.compile` support; best ecosystem |
| Custom Kernels | Triton | Write FlashAttention-style tiled matmuls without CUDA C++ |
| Graph Library | PyTorch Geometric (PyG) | Native GPU tensor support; dynamic graph updates |
| Serving | FastAPI + uvicorn | OpenAI-compatible REST API |
| Profiling | PyTorch Profiler + NVIDIA Nsight | GPU memory + kernel timeline |
| Experiment Tracking | WandB (your existing workspace) | You're already set up on `vasudeo118-lnmiit` |
| Benchmarks | RULER, LongBench, LM-Evaluation-Harness | Standard long-context evaluation suite |
| Model Format | HuggingFace Transformers → GGUF | Start with HF; export to GGUF for portable deployment |

---

## 🗂️ REPOSITORY STRUCTURE

```
llm-memory-engine/
├── engine/
│   ├── runtime/
│   │   ├── tokenizer.py
│   │   ├── forward_pass.py        # Transformer forward with attention hooks
│   │   └── continuous_batcher.py  # Iteration-level scheduler
│   ├── kv_cache/
│   │   ├── block_manager.py       # Paged block allocator
│   │   ├── block_table.py         # Per-sequence logical→physical mapping
│   │   └── eviction/
│   │       ├── base.py
│   │       ├── h2o.py             # Baseline: heavy-hitter oracle
│   │       ├── snapkv.py          # Baseline: SnapKV
│   │       └── graph_evict.py     # YOUR CONTRIBUTION
│   └── serving/
│       ├── api.py                 # FastAPI OpenAI-compat server
│       └── worker.py
├── memory/
│   ├── attention_analyzer.py      # Hook-based attention aggregation
│   ├── token_graph/
│   │   ├── builder.py             # Construct PyG graph from attention
│   │   ├── pruner.py              # Edge/node pruning
│   │   ├── compressor.py          # Node merging + KV averaging
│   │   └── retriever.py           # BFS-based semantic retrieval
│   └── profiler.py                # Memory + latency profiler
├── kernels/
│   ├── paged_attention.py         # Triton paged attention kernel
│   └── flash_attention_wrapper.py
├── benchmarks/
│   ├── ruler/                     # RULER benchmark runner
│   ├── longbench/                 # LongBench runner
│   └── throughput/                # Tokens/sec profiling
├── experiments/
│   ├── ablations/
│   └── paper_results/
├── tests/
└── README.md
```

---

## ⚙️ READING ORDER (Week-by-Week)

| Week | Read | Build |
|---|---|---|
| 1 | Attention Is All You Need + nanoGPT codebase | Instrument nanoGPT to log KV shapes |
| 2 | PagedAttention paper (vLLM) + vLLM block_manager.py | Minimal Python block allocator |
| 3 | FlashAttention-2 paper + triton getting started | Run FA2 via HF; profile memory |
| 4 | H2O paper + StreamingLLM paper | Implement H2O eviction |
| 5 | SnapKV + PyramidKV papers | Implement SnapKV; compare to H2O |
| 6 | vLLM scheduler.py + LightLLM source | Build continuous batcher |
| 7 | GQA paper + chunked prefill blog posts | Add GQA support + chunked prefill |
| 8 | Lilian Weng memory blog + LongMem paper | Design attention analyzer |
| 9 | PyG documentation + DGL intro | Build token graph (static first) |
| 10 | InfLLM + Landmark Attention papers | Implement CPU offload + retrieval |
| 11 | GraphRAG paper + MemGPT paper | Design graph-based retrieval |
| 12–14 | Betweenness centrality algorithms + RULER paper | Graph eviction + benchmark |
| 15–20 | Your ablation results | Write paper sections |

---

## 💡 THE CORE RESEARCH BET

The idea this framework is testing: **graph topology is a better proxy for semantic importance than attention frequency alone.**

Specifically:
- H2O says: "keep tokens that get attended to most often" → misses context bridges
- StreamingLLM says: "always keep attention sinks" → brittle heuristic
- **Your bet**: "keep tokens that are structurally important in the reasoning graph" (high betweenness) even if they received low recent attention

This is testable, falsifiable, and novel enough to publish if the numbers hold.

---

## 🎯 IF I HAD TO PICK A START

Start with **Phase 0 + Phase 1 only** for the first 6 weeks. Get a working inference engine that serves LLaMA. Don't touch graphs yet. The temptation is to jump to the interesting part (graphs), but without a solid runtime underneath, you'll be fighting infrastructure problems while trying to do research.

Then in weeks 7–10, add the attention analyzer and token graph on top of your working engine. That's when the research becomes interesting.

**First paper target**: Show that graph-betweenness eviction on 32K context outperforms H2O and SnapKV on RULER's multi-hop retrieval tasks. That's enough for a strong workshop paper at NeurIPS 2026 Memory/Efficiency workshop.