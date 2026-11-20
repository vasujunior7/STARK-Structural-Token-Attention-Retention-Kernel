# Publication Strategy

Date: 2026-11-20. Dates are labelled **CONFIRMED** (on an official page) or **ESTIMATE** (last
cycle's actual dates, because the next cycle is not announced). Estimates are not commitments by
the venue. Re-check every date on the official page before planning around it.

I verified two pages myself: ICML 2027 dates (https://icml.cc/Conferences/2027/Dates) and ACL 2027
(https://2027.aclweb.org/). The rest were read by a research agent whose fetch tool summarises
pages, so quoted lines there are agent-reported.

---

## 1. Recommendation

| Role | Venue | Deadline | Status |
|---|---|---|---|
| **Primary** | NeurIPS 2027 | early May 2027 | ESTIMATE (2026 cycle: abstract 4 May, paper 6 May) |
| Early feedback, non-archival | ICML 2027 Mechanistic Interpretability workshop | ≈ early May 2027 | ESTIMATE (2026 edition: 8 May); next edition not announced |
| Fallback 1 | ARR late-May cycle → EMNLP 2027 | ≈ late May 2027 | ESTIMATE (2026: ARR 25 May, commitment 2 Aug) |
| Fallback 2 | ICLR 2028 | ≈ late Sept 2027 | ESTIMATE (2027 cycle: 18 / 25 Sept 2026) |
| Any time | TMLR | rolling | CONFIRMED model |
| Stretch, only if ahead of schedule | COLM 2027 | ≈ end of March 2027 | ESTIMATE (2026: 26 / 31 March) |

Reasoning:

- **No experiment in the plan has been run.** The repo audit shows the evaluation harness itself
  must be rebuilt first.
- **Hardware is 3–4 V100 32 GB.** Two 7–8B model families and contexts up to 16k are within
  reach; 70B and 128k are not (§4). That weakens a pure method paper at NeurIPS more than it
  weakens an analysis-led one. A realistic path to a complete paper is 4–5 months (see
  `MASTER_RESEARCH_PLAN.md`), which lands in April 2027.
- **ICML 2027 (22 Jan 2027, CONFIRMED) is nine weeks away and not realistic.** Submitting a thin
  paper there would also burn the idea in a crowded area.
- **NeurIPS is where this line of work is concentrated** (H2O, SnapKV, KVzip oral, KeyDiff, Ada-KV,
  and at least 20 KV-cache posters in 2026) and the estimated date matches the timeline.
- **COLM has the best stated scope match** ("memory efficient methods", "interpretability",
  "inference algorithms for LMs") and has accepted an interpretability-guided compression paper,
  but its estimated deadline is five weeks earlier than NeurIPS. Treat it as an option only if the
  go/no-go pilot (Phase 0) finishes early and positive. COLM forbids concurrent conference
  submission, so it is COLM *or* NeurIPS, not both.
- **Architecture venues (ASPLOS, ISCA, MICRO, HPCA) are a poor fit** unless the paper gains a
  hardware or OS-level contribution. Not recommended.
- **MLSys** expects integration into a real serving system (e.g. vLLM). Possible for a later
  systems-focused follow-up; 2027 deadline has passed.

---

## 2. Venue table

| Venue | Next deadline | Status + source | Notification | Conference | Pages | Fit |
|---|---|---|---|---|---|---|
| ICML 2027 | Abstract 14 Jan 2027; paper 22 Jan 2027 (AoE) | **CONFIRMED**, verified by me: https://icml.cc/Conferences/2027/Dates | First-stage rejections 23 Feb; final 3 May 2027 | 31 Jul – 6 Aug 2027, Rio de Janeiro | 8 | Strong; too early |
| NeurIPS 2027 | not announced | ESTIMATE from 2026: abstract 4 May, paper 6 May. https://neurips.cc/Conferences/2026/Dates ; 2027 listed only as "Europe": https://neurips.cc/Conferences/FutureMeetings | 2026: 24 Sep | 2027: Europe, dates TBA | 9 (2026) | **Strong; primary** |
| ICLR 2027 | passed (18 / 25 Sep 2026) | CONFIRMED: https://iclr.cc/Conferences/2027/Dates | 16 Dec 2026 | 26–30 Apr 2027 | 9 | — |
| ICLR 2028 | not announced | ESTIMATE: late Sep 2027 | — | — | 9 | Strong; fallback |
| COLM 2027 | not announced | ESTIMATE from 2026: abstract 26 Mar, paper 31 Mar. https://colm.cc/Conferences/2026/Dates | 2026: 8 Jul | 2026: 6–9 Oct, San Francisco | 9 | Very strong scope |
| ACL 2027 (ARR) | ARR 4 Jan 2027; commitment TBA | **CONFIRMED**, verified by me: https://2027.aclweb.org/ | TBA | 17–22 Aug 2027, Kyoto | 8 long / 4 short | Good; too early |
| ARR later cycles | not announced past January | ESTIMATE from 2026: 16 Mar, 25 May, 3 Aug, 12 Oct. https://aclrollingreview.org/dates | ≈9.5 weeks after deadline | — | 8 / 4 | — |
| EMNLP 2027 | not announced | ESTIMATE: ARR late May, commitment early Aug. Tentative location note: https://www.aclweb.org/portal/node/14548 | 2026: 20 Aug | tentatively early Nov 2027 | 8 / 4 | Good; fallback |
| NAACL 2027 | ARR deadline passed (12 Oct 2026); commitment 23 Dec 2026 needs existing reviews | CONFIRMED: https://2027.naacl.org/calls/main_conference_papers/ | 10 Feb 2027 | 1–5 Jun 2027, San Francisco | 8 / 4 | Closed for us |
| MLSys 2027 | passed (30 Oct 2026) | CONFIRMED: https://mlsys.org/Conferences/2027/Dates | 28 Feb 2027 | 21–25 Jun 2027, Bellevue | 10 (2026) | Needs systems integration |
| TMLR | rolling | CONFIRMED: https://jmlr.org/tmlr/ | reviews 2–4 weeks after assignment | journal; optional conference presentation | any | Strong for a careful analysis paper |
| AAAI-28 | not announced | ESTIMATE from AAAI-27: 21 / 28 Jul 2026. https://aaai.org/conference/aaai/aaai-27/main-technical-track-call/ | — | — | 7 + 2 | Moderate |
| ASPLOS 2028 | not announced | 2027 cycles (15 Apr, 9 Sep 2026) passed. https://www.asplos-conference.org/?p=8512 | — | — | 11 | Weak |
| ISCA 2027 | main track passed (9 / 16 Nov 2026); industry track 6 / 13 Dec 2026 requires mostly industry authors | CONFIRMED: https://iscaconf.org/isca2027/ | 26 Mar 2027 | 5–9 Jun 2027, Atlanta | not found | Weak |
| MICRO 2027 | not announced | ESTIMATE from 2026: 31 Mar / 7 Apr. https://microarch.org/micro59/ | — | — | not found | Weak |
| HPCA 2028 | not announced | 2027 (24 / 31 Jul 2026) passed. https://conf.researchr.org/track/hpca-2027/hpca-2027-main-conference | — | — | 11 | Weak |
| ICLR 2027 workshops | suggested contribution deadline 1 Feb 2027; workshop list due 29 Nov 2026 | CONFIRMED timeline: https://iclr.cc/Conferences/2027/WorkshopGuidelines | by 26 Feb 2027 | 29–30 Apr 2027 | per workshop | Possible for a pilot-results paper |
| ICML 2027 workshops | not announced | ESTIMATE: 2026 suggested 24 Apr; mech-interp workshop used 8 May. https://mechinterpworkshop.com/cfp/ | — | 5–6 Aug 2027, Rio | 4 or 8 | Very strong for the interpretability half |

---

## 3. Submission requirements that can block us

Agent-reported from official CFPs; confirm before submitting.

- **Reciprocal reviewing.** ICML 2027 and ICLR 2027 require each submission to designate an author
  as reviewer, and limit authors to one submission that lacks an eligible reviewer. ARR (from
  October 2026) requires a "qualified service contributor" per submission; papers without one enter
  a lottery for spare review capacity. COLM expects each submission to contribute a reviewer.
  **Action:** identify which author qualifies as a reviewer at each target venue now.
- **ARR:** all authors need OpenReview profiles with ORCID; a "Limitations" section is mandatory
  (desk reject without it); Responsible NLP checklist; AI assistance in writing or coding must be
  disclosed.
- **NeurIPS (2026 handbook):** 9 pages, anonymised, paper checklist, preprints allowed, at least
  one author registers in person.
- **ICML 2027:** 8 pages, double-blind, AI disclosure statement and impact statement.
- **AI-use disclosure** is now required in some form at ICML, ICLR, ARR, COLM and HPCA. This
  project uses AI assistance for literature search and planning; keep a record so disclosure is
  accurate.

---

## 4. What reviewers will expect (from accepted papers)

Agent-reported from arXiv versions of accepted papers.

| Paper (venue) | Models | Benchmarks | Budgets |
|---|---|---|---|
| SnapKV (NeurIPS 2024) | 5, incl. a 35B model | LongBench 16 tasks, NIAH to 380K | 1024 / 2048 / 4096 tokens |
| KVzip (NeurIPS 2025 oral) | Qwen2.5-7B/14B, Llama-3.1-8B, Gemma-3-12B | 12 datasets (SQuAD, GSM8K, NIAH, SCBench) | ratios 0.1–1.0 |
| Ada-KV (NeurIPS 2025) | Llama-3.1-8B, Mistral-7B, Llama-3.1-70B | RULER 13 tasks, LongBench 16 | 20–80%; 128–2048 |
| KeyDiff (NeurIPS 2025) | Llama-3.1-8B, 3.2-3B, Qwen2.5, DeepSeek-R1 distills | LongBench, NIAH, Math-500 | 2K–8K |
| DuoAttention (ICLR 2025) | 6 variants up to Llama-3-70B | NIAH, LongBench, MMLU, MBPP, MT-Bench | 25% / 50% |
| HeadKV (ICLR 2025) | Llama-3-8B, Mistral-7B | LongBench QA, LooGLE, NIAH, reasoning-in-a-haystack | 64–1024 |
| PyramidKV (COLM 2025) | Llama-3-8B, Mistral-7B, Llama-3-70B | LongBench, NIAH | 64–2048 |

The floor for a main-track submission:

- **Models:** 3+ open models across two families, mostly 7–8B, ideally one larger.
- **Benchmarks:** full LongBench plus one of RULER / SCBench / ∞Bench, plus a needle test; recent
  papers add a reasoning set.
- **Budgets:** 3–5 points from extreme (10–20%) to mild (≥50%).
- **Baselines:** H2O, SnapKV, PyramidKV, Ada-KV, StreamingLLM/TOVA, plus the strongest 2025–26
  methods in the same setting.
- **Efficiency:** measured peak memory and decode latency on a named GPU.
- **Ablations** for each component.

The current repo meets none of these. `EXPERIMENTAL_PLAN.md` is built toward this floor, but the
available hardware (3–4 V100 32 GB) caps what it can reach:

| Floor item | Reachable on V100s? |
|---|---|
| 3+ models, two families | Two families at 7–8B; a 14B model on two cards, end-task only, if capacity remains |
| One larger (≈70B) model | **No** |
| Full LongBench + RULER/SCBench + needle | Yes, with contexts ≤ 16k (32k if the smoke test allows); no 128k |
| 3–5 budgets | Yes (sweeps on subsets, reported cells at full size) |
| Baselines | Yes; all KVPress presses run with `sdpa`. Official KVzip code needs FlashAttention, so its KVPress port is used |
| Efficiency | Peak memory: yes. Latency and throughput: only on V100 without FlashAttention, so relative numbers only |
| Ablations | Yes, on subsets and on one model |

Consequence: a *method* paper will meet the scale objection at a main-track venue. The *analysis*
contribution (C1, C2) depends less on scale. This is why §1's recommendation holds only if the
paper leads with the analysis; the decision is listed for the project owner in
`MASTER_RESEARCH_PLAN.md` §6.

---

## 5. Positioning

- **The area is saturated with "a better eviction score" papers.** Searches for "KV cache" hit the
  result cap at ICML 2026, NeurIPS 2026 and among ICLR 2027 submissions. A paper whose only claim
  is a higher LongBench average will be hard to distinguish.
- **Interpretability is the differentiator, but only if it does work in the paper.** The closest
  precedent for an interpretability-led cache paper at a top venue is *Retrieval Head
  Mechanistically Explains Long-Context Factuality* (ICLR 2025 oral) and its descendants
  DuoAttention and HeadKV. Reviewers will compare against those.
- **Two framings, depending on Phase 0 results:**
  1. *Method paper* (NeurIPS/ICLR main track): a mechanistically derived score that beats
     same-setting baselines, with causal analysis explaining why.
  2. *Analysis paper* (TMLR, mech-interp workshop, EMNLP interpretability track): what eviction
     breaks, in terms of functional units, with a causal benchmark of existing scores. This is
     publishable even if the derived score does not win.
  The experimental plan is ordered so that the analysis results exist before the method claim is
  attempted; a negative method result still leaves framing 2.

---

## 6. Relevant accepted papers, by venue

Agent-reported; venues taken from OpenReview venue fields, official proceedings or ACL Anthology
IDs unless marked. Use these to judge fit and expected depth.

| Venue | KV-cache eviction / compression papers accepted there | What it says about fit |
|---|---|---|
| **NeurIPS** | 2023: H2O, Scissorhands, Dynamic Context Pruning. 2024: SnapKV, ArkVale, KVQuant, ZipCache, MInference. 2025: KVzip (oral), KeyDiff, Ada-KV. 2026: at least 20 posters, including "The risk of KV cache compression" and "Global Importance Estimation for KV Cache Eviction" (PRKV) | The centre of this literature; method and theory papers both land. Crowded. |
| **ICML** | 2024: KIVI, CaM, Quest. 2025: LaCache, RocketKV, "Dialogue Without Limits: Constant-Sized KV Caches…". 2026: "Which Heads Matter for Reasoning? RL-Guided KV Cache Compression", EntroKV and STAR-KV (spotlights), CriticalKV, HARD-KV | Strong; next deadline too early for us. |
| **ICLR** | 2024: "Model Tells You What to Discard" (oral), StreamingLLM. 2025: DuoAttention, HeadKV, CAKE, SqueezeAttention, Palu, and **"Retrieval Head Mechanistically Explains Long-Context Factuality" (oral)**. 2026: FreeKV, "Cache What Lasts" | The clearest precedent for an interpretability-led paper about long-context memory being rated highly. |
| **COLM** | 2025: PyramidKV, SQuat, SentenceKV, KVSink, and **"Task-Circuit Quantization: Leveraging Knowledge Localization and Interpretability for Compression"**. 2026: MomentKV, SideQuest | Explicit scope match; has accepted interpretability-guided compression. |
| **ACL** | 2024: NACL; PyramidInfer (Findings). 2025: SCOPE, MadaKV, RefreshKV, SpindleKV; MiniKV (Findings) | Good; typically two models, fewer benchmarks. |
| **EMNLP** | 2024: L2-norm strategy, CItruS, InfiniPot. 2025: a Lookahead Q-Cache paper; LAVa and DynamicKV (Findings). 2026: Behavior-Preserving KV (per arXiv journal-ref, unverified) | Good; has an "Interpretability and Analysis" track for the analysis framing. |
| **NAACL** | 2025: MEDA (multimodal) only | Thin record. |
| **MLSys** | 2024: Keyformer. 2025: LServe. 2026: FlexiCache, Kitty, OPKV, SkipKV | Expects serving-system integration (FlexiCache reports results inside vLLM). |
| **TMLR** | Locret; CentroidKV; **"What Survives Eviction? Information Recall Locality in Transformer KV Caches"** (analysis-style); a KV-cache survey. Several KV-cache submissions also show as rejected | Suits the analysis paper; not automatic. |
| **AAAI** | KeepKV (year inferred from the volume number) | Thin record. |
| **ISCA / MICRO** | ALISA (ISCA 2024), Kelle (MICRO 2025) — both from secondary sources | Hardware co-design only. |
| **ASPLOS / HPCA** | none verified | — |

Expected depth, by venue family: NeurIPS / ICML / ICLR papers evaluate 3–5 models over LongBench
plus RULER or SCBench at 3–5 budgets with efficiency measurements; *ACL papers typically use two
models; MLSys expects end-to-end serving numbers.

---

## 7. Not checked

NAACL 2028, EACL 2028, AACL 2027, COLING; 2027 editions of BlackboxNLP and efficiency workshops
(none announced). OpenReview pages were blocked for the agent, so ICLR 2027 submissions on this
topic were not surveyed in detail — a novelty risk recorded in `NOVELTY_AUDIT.md`.
