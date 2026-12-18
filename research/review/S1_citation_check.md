# Stage 1 — Citation check of the research plan

Date: 2026-11-20. Scope: every reference cited in `research/*.md` (the plan documents, not the
old manuscript). Method follows the Research Desk citation-check skill; labels follow
Research integrity.

## How entries were looked up

1. **arXiv API (primary).** All arXiv identifiers in the documents were extracted by regex
   (97 distinct IDs, 230 occurrences, 11 files) and fetched in batches from
   `https://export.arxiv.org/api/query?id_list=…` (title, authors, date, abstract, comment).
2. **Name-to-record match.** For each occurrence, the words immediately before the ID (the name
   the document gives the paper, e.g. "SnapKV", "LU-KV") were compared with the record's title,
   abstract and authors.
3. **Hosted Research Desk checker:** tried for non-arXiv entries; it returned "the checker is
   busy" and OpenAlex HTTP 429 (rate limit) on 5 of 6 calls. One call answered. Per the skill,
   those entries moved to route 4.
4. **Direct page checks:** OpenReview search API (`api2.openreview.net/notes/search`), the
   transformer-circuits.pub pages, and the ACL Anthology page.

**Failure controls (both behaved as required):**
- A planted non-existent ID (`2611.99999`) came back missing from the arXiv API → `not_found`.
- A planted mislabel (SnapKV's ID `2404.14469` attributed to "PyramidKV") was flagged by the
  matcher; the correct label ("SnapKV") passed.

## Result

| Group | Count | Verdict |
|---|---|---|
| arXiv IDs whose record title/abstract/authors contain the name the docs use | 84 | `verified` |
| arXiv IDs with no usable name next to the ID, checked by hand against the record | 5 (2402.02750 KIVI, 2407.15891 RazorAttention, 2503.24000 Gao et al., 2601.17668 Fast KVzip, 2509.04479 Liu) | `verified` |
| arXiv IDs flagged by the matcher, checked by hand | 8 | 7 `verified` (Knorm = L2-norm paper 2406.11430; GraphKV 2509.00388; S3-Attention; KV² 2610.03198; survey 2603.20397; 2607.20524; 2512.12008), 1 `partial` (below) |
| IDs that do not exist | 0 | — |
| Additional IDs checked for head-level / interpretability work (not all cited yet) | 16 | all exist; titles and venues below |

Record URL pattern for every arXiv entry: `https://arxiv.org/abs/<id>`.

### Entries needing a fix

| Entry | Where used | Issue | Fix |
|---|---|---|---|
| 2611.07605 | `KV_CACHE_SOTA.md` §3.4, §4.3 ("IndexMem++"); `NOVELTY_AUDIT.md`, `RESEARCH_HYPOTHESES.md` ("The Gating Mechanism of KV Cache Eviction") | `partial`: the record's title is *The Gating Mechanism of KV Cache Eviction* (Gu, Yang, Li, …). "IndexMem++" appears only in the record's comment (repo `github.com/Chooovy/IndexMem`), not in title or abstract | Cite by title; give "IndexMem++" only as the repository's method name |
| 2509.04479 | `GOODFIRE_ANALYSIS.md` §6 ("earlier co-activation graphs with community detection") | `verified` paper, description too generous: title *No Clustering, No Routing: How Transformers Actually Process Rare Tokens*; the abstract reports "graph-based clustering" among other analyses | Describe as "neuron influence and graph-based clustering analyses (GPT-2 XL, Pythia)"; do not call it a community-detection pipeline |

### Venue claims spot-checked against the arXiv comment field or OpenReview

| Paper | Venue claimed in docs | Record | Verdict |
|---|---|---|---|
| Retrieval Head Mechanistically Explains Long-Context Factuality (2404.15574) | ICLR 2025 oral | OpenReview `EytBpUGB1Z`: venue "ICLR 2025 Oral" (arXiv comment says "Preprint") | `verified` |
| CriticalKV (2502.03805) | ICML 2026 | arXiv comment "ICML 2026" | `verified` |
| LaProx (2605.07234) | NeurIPS 2026 | arXiv comment "Accepted to NeurIPS 2026" | `verified` |
| Semantic Integrity Matters / ShotKV (2502.01941) | ICML 2026 | arXiv comment "ICML 2026" | `verified` |
| Task-Circuit Quantization (2504.07389) | COLM 2025 | arXiv comment "COLM 2025 Camera Ready" | `verified` |
| QRHead (2506.09944) | EMNLP 2025 | arXiv comment "EMNLP 2025" | `verified` |
| Geva et al., Dissecting Recall (2304.14767) | EMNLP 2023 | arXiv comment "Accepted at EMNLP 2023" | `verified` |
| NACL (2408.03675) | ACL 2024 | arXiv comment | `verified` |
| SepLLM (2412.12094) | ICML 2025 | arXiv comment | `verified` |
| LLM-Microscope (2502.15007) | NAACL 2025 | arXiv comment | `verified` |
| What Survives Eviction? | TMLR | OpenReview `eAMLpW74rV`: "Accepted by TMLR" | `verified` (record only; content still abstract-level) |
| Binding Breaks First | ICLR 2027 submission | OpenReview `IhsolEaSIb` | `verified` (record only) |
| How Active Readout Paths Shape KV-Cache Sensitivity | ICLR 2027 withdrawn | OpenReview `t8K5QVa4lU`: "ICLR 2027 Conference Withdrawn Submission" | `verified` (record only) |
| SWIFT | ICLR 2027 submission | OpenReview `mzHYHjcJev`: "SWIFT: Second-order Weighted Importance For Tokens" | `verified` (record only) |
| Same Memory, Better Answers | ICLR 2027 submission | OpenReview `YRA5w87sYs` | `verified` (record only) |
| Tracing Attention Computation Through Feature Interactions | Anthropic 2025 | page title at transformer-circuits.pub/2025/attention-qk/ | `verified` (exists) |
| Circuit Tracing (attribution graphs, methods) | Anthropic 2025 | page title at transformer-circuits.pub/2025/attribution-graphs/methods.html | `verified` (exists) |
| SCTS, ACL 2026 | ACL 2026 main | ACL Anthology `2026.acl-long.1282` page title (checked earlier, `NOTES.md`) | `verified` |

### Left `unchecked` (page blocked, rate-limited, or not an indexed paper)

KVgrad (OpenReview `cg1wTCJjjk`; forum page blocked, existence agent-reported via icml.cc);
DropKV's OpenReview forum (its arXiv record 2610.22130 is `verified`); AnDPro (NeurIPS 2025
poster per a search result; no arXiv record found); AOPS (ICASSP 2026, PDF only); Afterglow
(alphaXiv); Focus-KV (GitHub only); CaM (PMLR v235, page not re-opened in this check);
EMNLP 2026 venue for Behavior-Preserving KV (journal-ref reported by an agent, not re-opened).

### Support (does each source say what the sentence attributes to it?)

Checked only where the source passage was read directly in this project (`NOTES.md` lists them):
Goodfire 2611.23112 (final-position attribution, App. B numbers, coverage), Behavior-Preserving
KV 2610.06479 (method, tables, ablation, from LaTeX source), Expected Attention 2510.00636
(Gaussian model, score), Arora et al. 2601.22594 (cross-position nodes, frozen attention),
EchoPress 2610.00412 (abstract claim), KVPress leaderboard cells (recomputed from
`metrics.json`). **Every other sentence's support is `unverified`**: it rests on a research
agent's reading, sample-checked but not re-read here.

## New record found during this check

Recomputed from the KVPress leaderboard `metrics.json` (Llama-3.1-8B-Instruct, RULER-4k,
question hidden):

| Run | niah_single_3 | niah_multikey_3 | cwe | mean |
|---|---|---|---|---|
| Expected Attention, 0.75 removed | 11.4 | 28.2 | 95.9 | 75.94 |
| **LU-KV head budgets on Expected Attention, 0.75** | **100.0** | **99.8** | 98.7 | **95.06** |
| Expected Attention, 0.875 | 0.0 | 0.2 | 45.7 | 45.13 |
| **LU-KV on Expected Attention, 0.875** | **92.6** | **95.2** | 83.3 | **91.83** |
| KVzip, 0.875 | 100.0 | 97.8 | 84.3 | 92.80 |
| DuoAttention, on-the-fly gates, 0.75 | 99.8 | 99.6 | 95.2 | 93.71 |

Claim: Expected Attention's needle failure on this leaderboard is almost entirely removed by
offline-profiled per-head budgets.
Status: numerical. Access: repository (recomputed from the leaderboard's `metrics.json`).
Not claimed: that this holds under a uniform physical per-head budget (LU-KV's budgets are
non-uniform and evaluated by masking), at longer contexts, or on other benchmarks.
