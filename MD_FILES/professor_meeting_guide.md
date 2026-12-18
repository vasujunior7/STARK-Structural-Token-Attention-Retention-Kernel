# STARK / SubKV: Guide for the Professor Meeting

This guide is for explaining the project to a professor and asking for research guidance.
It is written from the paper (`paper.tex`), the code in this repo, and the results file.

**Read Section 1 first.** It changes how you should present the results.

---

## 1. Important: what the current numbers really measure

The paper says the numbers are "QA accuracy of the model's generated answer".
The code does something different. In `benchmarks/longbench_runner.py`:

1. The context is cut to the first **2,000 tokens** (the paper says 3,500).
2. The model does one forward pass, only to get attention weights.
3. The policy picks which tokens to keep (50%).
4. The kept tokens are turned back into text.
5. A sample is "correct" if **the gold answer string appears in the kept text**.

The model never generates an answer, and nothing is removed from a real KV cache.

So the metric is **answer-span retention**: "after dropping 50% of the tokens, is the answer text still there?"
"Full Context 44.5%" roughly means the answer string is inside the first 2,000 tokens in 44.5% of samples (samples that crash are also counted as wrong).

Why this matters for the meeting:

- A professor will ask "how did you evaluate?" in the first five minutes. If you say "accuracy" and they open the code, you lose their trust.
- If you say "this is a proxy metric, the real evaluation is my next step", you look careful, and that is what a professor wants in a student.

**So present this as: a clear idea, a working prototype, early proxy results, and a concrete plan. Do not present it as "we beat SOTA and it is ready for a top venue".** That pitch is honest and it is also the stronger pitch.

One thing to confirm before the meeting: that the code in this repo is what produced the 7B table. There are no raw logs for that run in the repo.

---

## 2. One-line summary

> Current KV cache eviction methods score each token alone. I treat the context as a graph built from attention, find groups of chunks that attend to each other ("reasoning episodes"), and keep or drop each group as a whole.

---

## 3. Two-minute spoken pitch

You can say this almost word for word.

> "Sir/Ma'am, I am working on memory-efficient inference for long-context LLMs.
>
> When an LLM generates text, it stores keys and values for every past token. This is the KV cache. It grows with the context length and it becomes the main memory cost for long inputs.
>
> Methods like H2O and SnapKV reduce this by dropping tokens with low attention scores. But they score each token separately. My concern is multi-hop questions, where the answer needs two or three facts from different places. A token that connects two facts may get low attention and be dropped, and then the chain breaks.
>
> My idea is to use graph structure. I build a small graph where each node is a chunk of 32 tokens and each edge is the attention between chunks. I run Louvain community detection to find groups of chunks that belong together. Then I keep or evict each group as one unit, so a fact is never half-kept.
>
> I have a working prototype with my two methods and the H2O and SnapKV baselines in one framework. I ran a first test on three LongBench tasks with Qwen2.5-7B. I want to be honest that this test uses a proxy metric, which checks whether the answer text survives eviction. On this proxy my methods are clearly ahead of H2O and about equal to SnapKV.
>
> The real test, with actual KV eviction and generation, is not done yet. I have a plan for it, and I would like your guidance on the experiments and on which venue is realistic."

---

## 4. The problem, explained simply

**What is the KV cache?**
An LLM writes one token at a time. For each new token it must look back at all earlier tokens. To avoid recomputing, it saves two vectors per token, per layer: a Key and a Value. This saved store is the KV cache.

**Why is it a problem?**
Size = 2 × layers × heads × head_dim × tokens × bytes per number.
It grows linearly with the number of tokens. For long documents it can take many GB of GPU memory, sometimes more than the model weights.

**What is eviction?**
Throwing away the K and V of tokens that seem unimportant, to stay inside a memory budget. A "50% budget" means keeping half the tokens.

**What do existing methods do?**

| Method | How it scores tokens | Weak point |
| :--- | :--- | :--- |
| H2O (NeurIPS 2023) | Total attention each token has received ("heavy hitters"), plus recent tokens | Token-by-token; ignores links between tokens |
| SnapKV (NeurIPS 2024) | Attention from the last few prompt tokens (the "observation window") | Depends on the end of the prompt only |
| PyramidKV | Like SnapKV, but different budget per layer | Still token-level |
| StreamingLLM | Keep first few tokens and the recent window | Drops the middle of the document |

**The gap I am targeting (my hypothesis):**
All of these give each token one score and keep the top ones. They do not look at structure. In multi-hop reasoning, "bridge" tokens connect fact A to fact B. They may not have high attention, so they can be dropped. Also, a fact can be half-kept, which may mislead the model.

This is a hypothesis. My current experiments do not prove it yet (see Section 8).

---

## 5. The method (as the code actually does it)

### 5.1 Pipeline diagram

```
   Prompt (context + question), cut to 2,000 tokens
                     |
                     v
   +-----------------------------------+
   |  LLM forward pass (Qwen2.5)       |   engine/model_wrapper.py
   |  hook on the MIDDLE layer         |
   +-----------------------------------+
                     |  attention [heads, N, N]
                     v
   +-----------------------------------+
   |  AttentionStore                   |   engine/attention_store.py
   |  mean over heads -> A [N, N]      |
   |  token importance = column sum    |
   +-----------------------------------+
                     |
                     v
   +-----------------------------------+
   |  Chunk graph                      |   subkv/graph.py (SubKV)
   |  (same rule in both files)        |   memory/token_graph.py (GraphEviction)
   |  node  = 32 consecutive tokens    |
   |  C[i,j] = mean attention          |
   |           chunk i -> chunk j      |
   |  edge kept if C[i,j] > 0.02       |
   +-----------------------------------+
            |                         |
            v                         v
   +--------------------+   +------------------------+
   | SubKV              |   | GraphEviction          |
   | subkv/community.py |   | memory/centrality.py   |
   | subkv/evict.py     |   | eviction/graph_evict.py|
   |                    |   |                        |
   | Louvain -> episodes|   | betweenness centrality |
   | score each episode |   | score = 0.4*attention  |
   | keep whole episodes|   |       + 0.6*centrality |
   | best first; skip   |   | keep top chunks        |
   | any that do not fit|   |                        |
   | then fill leftover |   |                        |
   | budget with top    |   |                        |
   | single tokens      |   |                        |
   +--------------------+   +------------------------+
            |                         |
            +------------+------------+
                         v
         Indices of tokens to keep (50%)
         (last 32 tokens are always kept)
```

### 5.2 The steps in words

**Step 1: get attention.** One forward hook on the middle layer (layer L/2) captures the attention weights. Averaging over heads gives one N×N matrix.

**Step 2: build the chunk graph.** Group tokens into chunks of 32. The weight from chunk i to chunk j is the average attention from tokens in i to tokens in j. Keep only edges above the threshold 0.02. This makes the graph about 1,000 times smaller than a token-level graph (32² = 1,024).

**Step 3a: SubKV.**
- Run Louvain on the graph. Each community is called a "reasoning episode".
- Episode score = sum of the importance of its chunks.
- Sort episodes by score. Add each one fully if it fits in the budget. If it does not fit, skip it fully. This is the **atomicity** rule.
- If budget is left over, fill it with the highest-scoring single tokens.

**Step 3b: GraphEviction.**
- Compute betweenness centrality for each chunk (how many shortest paths go through it).
- Final score = 0.4 × normalized attention + 0.6 × normalized centrality.
- Keep the top-scoring chunks.

### 5.3 What is new in my idea

- The **unit of eviction** is a community found from attention, not a token, a fixed chunk, or a sentence.
- **All-or-nothing retention** of each community.
- **Betweenness centrality** as a direct signal for bridge chunks.
- No training and no change to model weights.

---

## 6. Glossary

| Term | Simple meaning |
| :--- | :--- |
| Token | A piece of text (a word or part of a word) that the model reads |
| Context window | The maximum number of tokens the model can read at once |
| Attention | How much one token "looks at" another token; each row sums to 1 |
| Attention head / layer | A model has many layers; each layer has many heads; each head has its own attention pattern |
| Key (K), Value (V) | Two vectors saved per token per layer so they are not recomputed |
| KV cache | The store of all saved K and V vectors |
| Eviction | Removing some tokens' K and V to save memory |
| Budget (ρ) | Fraction of tokens kept. ρ = 0.5 means keep 50% |
| Heavy hitter | A token that has received a lot of attention in total (H2O's idea) |
| Observation window | The last few prompt tokens, used by SnapKV to score the rest |
| Attention sink | A token (often the first one) that receives a lot of attention for no semantic reason |
| Recent window | The last tokens of the prompt, always kept |
| Chunk | A block of 32 consecutive tokens; one node in my graph |
| Directed graph | Nodes joined by edges that have a direction (i → j) |
| Sparsification | Removing weak edges so only strong ones remain |
| Community | A group of nodes with many edges inside and few edges going out |
| Modularity (Q) | A score for how good a split into communities is |
| Louvain algorithm | A fast method that finds communities by increasing modularity |
| Reasoning episode | My name for a community of chunks |
| Atomicity | All-or-nothing: an episode is kept whole or dropped whole |
| Betweenness centrality | How often a node lies on shortest paths between other nodes; high means "bridge" |
| Bridge token | A token that connects two facts in a reasoning chain |
| Multi-hop QA | Questions needing two or more facts combined (HotpotQA, 2WikiMQA) |
| LongBench | A standard benchmark of long-context tasks |
| Forward hook | A PyTorch tool to read a layer's output during a forward pass |
| Answer-span retention | My current proxy metric: is the answer string still in the kept text? |
| F1 / exact match | Standard QA metrics that compare the generated answer to the gold answer |
| Needle-in-a-haystack (NIAH) | A test that hides one fact in a long text and asks for it |
| Quantization (e.g. KIVI) | Storing the cache with fewer bits; can be combined with eviction |

---

## 7. What is actually built

- One framework with a common `EvictionPolicy` interface.
- Policies: H2O, SnapKV, GraphEviction, SubKV and random. PyramidKV is implemented as a layer-budget wrapper but is not in the evaluation yet.
- Attention capture through hooks that work for GPT-2 style and Llama/Qwen style models.
- A LongBench runner, a HotpotQA runner, a needle-in-a-haystack runner (this one does generate), and a perplexity script.
- Unit tests in `tests/`.
- A Gradio demo app (`app.py`) and graph visualizations.
- A paper draft.

This is real work and it is a good base for the experiments in Section 11.

---

## 8. Results, stated honestly

**Setup:** Qwen2.5-7B-Instruct, 200 samples per task, context cut to 2,000 tokens, 50% budget, metric = answer-span retention (Section 1).

| Policy | HotpotQA | 2WikiMQA | NarrativeQA | Average |
| :--- | :---: | :---: | :---: | :---: |
| Full context (ceiling) | 44.5 | 63.0 | 10.0 | 39.17 |
| GraphEviction (mine) | 42.0 | 56.5 | 9.5 | 36.00 |
| SubKV (mine) | 41.5 | 57.0 | 9.0 | 35.83 |
| SnapKV | 41.0 | 56.0 | 8.5 | 35.17 |
| H2O | 35.5 | 49.5 | 8.0 | 31.00 |

**How to read it:**

| Comparison | HotpotQA | 2WikiMQA | NarrativeQA | Meaning |
| :--- | :---: | :---: | :---: | :--- |
| SubKV vs SnapKV | +0.5 pp (1 sample) | +1.0 pp (2 samples) | +0.5 pp (1 sample) | **A tie.** Too small to claim a win at n = 200 |
| SubKV vs H2O | +6.0 pp (12 samples) | +7.5 pp (15 samples) | +1.0 pp (2 samples) | A clear gap on the two multi-hop tasks |
| SubKV vs full | 93% | 90% | 90% | About 90% of answer spans survive at 50% budget |

**What you can say:**
- "On a proxy metric, my graph methods keep the answer span much more often than H2O and about as often as SnapKV."
- "This tells me the idea is not broken and is worth a real evaluation."

**What you should not say yet:**
- "We beat SnapKV." The gap is 1 to 2 samples.
- "We keep 92.7% of accuracy" or "+15.5 pp over H2O". Those numbers are from an older run on the 0.5B model and do not match the 7B table.
- "This proves the bridge-token hypothesis." The metric checks if a string survives. It does not test reasoning.

**Three cautions a professor may raise:**

1. **Chunk bias.** My methods keep blocks of 32 neighbouring tokens. H2O and SnapKV here pick single tokens. A substring check naturally favours kept blocks, because a multi-word answer must survive whole. Part of the gap over H2O may come from this and not from the graph. The fix is to add "chunked H2O" and "chunked SnapKV" baselines.
2. **Simplified baselines.** My SnapKV and H2O use one middle layer, averaged over heads. The real SnapKV selects per head and per layer and uses pooling. Real H2O accumulates scores during generation.
3. **Short contexts.** 2,000 tokens is not really "long context". NarrativeQA is at 10% even with no eviction, because the answer is usually cut off.

One odd detail to check: H2O is 35.5% in both the old 0.5B results and the 7B table.

---

## 9. Fix these before giving the PDF to the professor

The paper draft does not match the code and the data in several places. A careful reader will find them.

**Numbers and setup**
- The abstract and table use the 7B model. The Setup, Findings, Limitations and Conclusion still describe the 0.5B model with 51.0 / 47.5 / 35.5, 92.7%, and z = 3.13.
- The paper says inputs are 3,500 tokens. The code uses 2,000.
- The paper says the metric is generated-answer accuracy "following the LongBench protocol". It is answer-span retention with no generation. LongBench uses F1 for these QA tasks.
- In `evaluation_results_200_samples.md` the "Key Takeaways" use the old 0.5B numbers, and `README.md` also shows the old numbers. (The line "Samples per dataset: 0" means "all"; each file has 200 rows. Write 200 to avoid confusion.)

**Method description**
- The abstract says budget is spread "proportionally across all episodes" so "no semantic concept is entirely erased". The algorithm and code do the opposite: they skip whole episodes.
- The paper gives a SubKV score with α = 0.5. The code has no such score. It does atomic selection, then fills leftover budget with single tokens. That fill step is not in the paper's algorithm.
- The paper says GraphEviction is pure betweenness. The code is a 0.4 / 0.6 mix with attention.
- The paper says edge weights are summed when making the graph undirected. NetworkX `to_undirected` does not sum them.
- The paper says graph building is one vectorized GPU operation. The chunk averaging is, but the edges are added in a Python double loop.

**Possible bugs to check**
- **The graph may be almost empty.** Each attention row sums to 1, so the chunk weight C[i,j] can never be above 1/c. For c = 32 that is 0.031. The threshold 0.02 then needs about 64% of a chunk's attention to go to one other chunk. Very few pairs will pass. With the class defaults (c = 64, threshold 0.05) no edge can pass at all. Print the number of edges, the number of communities, and their sizes on some samples. Two bad shapes are possible: mostly single-chunk communities (then SubKV is really "top chunks by attention"), or one huge community around an attention sink (then it gets skipped). A threshold relative to 1/c, or row-normalizing C, would fix this.
- **Betweenness uses weights as distances.** The edge weight is raw attention, and NetworkX treats `weight` as path length, so strong attention looks like a long path. Use a distance such as 1/weight or −log(weight).
- **Memory and speed claims.** The model is loaded with `output_attentions=True`, so all layers' attention is still created during the forward pass. This is why the context had to be cut to 2,000 tokens. The "96% memory reduction" and "under 8 ms" are not measured for the 7B setup.

**References and metadata**
- GraphKV is cited as "Anonymous" and described as GNN-based concurrent work. It is by Li, Jin and Zhang (EMNLP 2025 main, arXiv 2509.00388, August 2025). It uses similarity edges and decay-signal propagation. Treat it as prior work and compare against it.
- The middle-layer claim cites a vision-transformer paper (DINO). Find a correct source or show it with your own ablation.
- Check every bibliography entry for authors, year and venue.
- The paper has one author name, the app footer has another, the git account has a third, and the email is a placeholder. Make these consistent.

Simplest option for the meeting: bring this guide and a short slide deck, and tell the professor the paper draft is being rewritten.

---

## 10. Related work you must know

| Paper | What it does | How mine differs |
| :--- | :--- | :--- |
| H2O (NeurIPS 2023) | Keeps heavy-hitter tokens | I use structure, not a per-token score |
| SnapKV (NeurIPS 2024) | Scores by observation-window attention | Same |
| PyramidKV | Layer-wise budgets | Can be combined with mine |
| **ChunkKV (NeurIPS 2025)** | Treats semantic chunks as the unit of compression | Closest on "do not split meaning". My groups come from attention communities and can join chunks that are far apart |
| **SentenceKV** | Organizes the cache at sentence level | Same point as above |
| **GraphKV (EMNLP 2025)** | Token graph with similarity edges; propagates importance | Closest on "use a graph". I use attention edges, community detection, and all-or-nothing groups |
| **EpiCache (Apple)** | Episodic KV management for long conversations | Also uses the word "episode"; read it and explain the difference |
| KIVI | Quantizes the cache | Different axis; can be stacked |

The professor will likely ask "what is new compared with ChunkKV and GraphKV?" Your answer:
"ChunkKV keeps local chunks. GraphKV re-scores single tokens. Neither finds non-contiguous groups from attention and keeps them as a unit. That is my contribution, and I need to show with experiments that it matters."

Read these three papers fully before the meeting.

---

## 11. Roadmap to a publishable paper

**Phase 1: make the evaluation real (most important)**
1. Real eviction: slice `past_key_values` to the kept indices, then generate the answer from the compressed cache.
2. Official LongBench metrics (F1 for QA, ROUGE for summarization), full test sets.
3. Stop truncating to 2,000 tokens. Capture attention without creating all layers (hook one layer only, or compute the chunk matrix directly from pooled queries and keys).
4. Use the official SnapKV, PyramidKV, H2O and ChunkKV code as baselines, and GraphKV if its code is released.

**Phase 2: show when and why it works**
5. Budgets of 10%, 20%, 30%, 50%. Differences between methods usually appear at low budgets.
6. Ablations: atomic vs non-atomic; Louvain vs fixed chunks vs sentences; with and without the fill step; chunk size; threshold; which layer; chunked versions of H2O and SnapKV.
7. A direct test of the bridge-token hypothesis: on HotpotQA, use the labelled supporting facts and measure how often each method keeps **all** of them. The LongBench file does not have these labels; take them from the original HotpotQA release.
8. More models: Llama-3.1-8B, Mistral-7B, Qwen2.5-7B.
9. More tasks: all LongBench QA tasks, MuSiQue, RULER, needle-in-a-haystack.

**Phase 3: systems evidence**
10. Measure peak GPU memory, added latency and tokens per second, for all methods.
11. Scale to 16k–32k tokens.
12. Report means with confidence intervals or several seeds.

**Later ideas (good to mention as future work)**
- Update episodes during generation instead of once before it.
- Chunks that follow sentence boundaries.
- A threshold that adapts to the attention statistics.
- Faster graph signals such as PageRank or spectral clustering.
- Combine with KIVI quantization and PyramidKV layer budgets.
- Multi-turn agents and RAG, where episodes map to documents or tool calls.
- A theory link between modularity and information kept.

---

## 12. Venues: what is realistic

Be honest with the professor here. It shows maturity.

| Stage of the work | Realistic target |
| :--- | :--- |
| Today (prototype + proxy metric) | Not ready to submit. Good as a project proposal or thesis topic |
| After Phase 1 and part of Phase 2, if results hold | Workshop papers at NeurIPS / ICLR / ICML (efficient ML, long-context, systems for ML workshops), or an arXiv preprint |
| After Phases 1–3 with clear wins at low budgets on 2–3 models | Main tracks of ACL / EMNLP / NAACL, or MLSys |
| Same, plus strong analysis of why it works and comparisons with ChunkKV and GraphKV | NeurIPS / ICLR / ICML |

Why a top venue is possible in principle:
- The topic is active. H2O, SnapKV and ChunkKV were at NeurIPS; GraphKV was at EMNLP.
- The method needs no training, so experiments are cheap enough for a small team.
- The idea has a clear hypothesis that can be tested.

Why it is not there yet:
- No real end-to-end evaluation.
- The result against the main baseline is a tie.
- Two close papers already exist, so "first graph method" cannot be the claim.

Do not quote deadlines from memory. Check the current call for papers of each venue and ask the professor which one fits.

---

## 13. Questions the professor may ask

**"How did you measure accuracy?"**
"It is a proxy. I check whether the gold answer string is still in the tokens kept after eviction. The model does not generate yet. Real generation with a compressed cache is my next step."

**"Then what do your results show?"**
"That the graph policies keep answer spans much more often than H2O and about as often as SnapKV. It is a sanity check, not a final result."

**"Is the gain over SnapKV significant?"**
"No. It is 1 to 2 samples out of 200. I treat it as a tie."

**"Why should communities in attention mean anything?"**
"Chunks about the same entity or fact tend to attend to each other. Louvain groups them without supervision. I still need to verify this, for example against HotpotQA supporting facts."

**"Why the middle layer?"**
"It was a practical choice to save memory. I need a layer ablation to justify it."

**"What does the graph cost? SnapKV only needs a small window of attention."**
"Right now I need the full N×N attention of one layer, which is expensive. I plan to compute chunk-level attention directly from pooled queries and keys, and to measure latency and memory properly."

**"What if an important episode is too big for the budget?"**
"It is skipped, which is a weakness of strict atomicity. I will test softer versions, such as splitting large episodes into sub-communities."

**"Is 2,000 tokens long context?"**
"No. It was a memory limit of my prototype. Removing it is in Phase 1."

**"What is new compared with ChunkKV and GraphKV?"**
See Section 10.

**"Why 50% budget only?"**
"It was the first setting I tried. I will add 10–30%, where methods usually separate."

---

## 14. What to ask the professor for

1. Feedback on the idea: is "attention communities as the unit of eviction" a strong enough contribution?
2. Advice on the experimental plan in Section 11: what is missing, what can be dropped.
3. GPU access for 7B–8B models with longer contexts.
4. Which venue and timeline are realistic.
5. Whether they would supervise or co-author, and how often to meet.

---

## 15. Checklist before the meeting

- [ ] Confirm which code produced the 7B table.
- [ ] Print edge count, number of communities and community sizes on about 20 samples (Section 9).
- [ ] Fix or set aside the paper draft; update the README numbers.
- [ ] Read ChunkKV, GraphKV and SnapKV fully.
- [ ] Prepare 6–8 slides: problem, idea, pipeline diagram, prototype, honest results, plan, asks.
- [ ] Have the Gradio demo ready to show.
- [ ] If time allows, run real generation on 50 HotpotQA samples. Even a small real result is worth more than the full proxy table.
