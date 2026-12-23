# P1 — Workshop paper outline (writable NOW from committed results)

**Decision (2026-11-27):** a 2-paper plan. **P1** = this diagnostic + methodology paper, submitted to a
**non-archival** workshop so it does not block **P2** (the main-track *carrier-aware eviction* method, needs new
experiments). See `PUBLICATION_STRATEGY.md §0`.

**Status:** every number/figure below is already committed on `research/interp-kv-eviction`
(`research/FINDINGS_REPORT.md`, `results/`, `configs/gates.yaml` v2.5.6). Drafting is mechanical — no new runs.

---

## Framing (locked, honest)

- **Contribution type:** a *certified, portable methodology* + a *diagnostic finding*. NOT a method that
  improves eviction (that is P2) and NOT a mechanism (that is P3/future).
- **One-line claim:** *what internal component carries the training-free KV-eviction residual — MLP neurons or
  attention heads — is model-dependent, not universal.*
- **Do NOT claim:** "MLP neurons mediate KV eviction" (Mistral refutes it); any accuracy/memory win; anything
  about Qwen beyond "ambiguous, exploratory, press+depth-controlled"; a mechanism.
- **Selling point for reviewers:** the *rigor* — certified replay oracle, organism ground-truth validation,
  pre-registration, clean nulls, adversarial self-review. This is above field average and is the reason a
  diagnostic result is still worth a workshop slot.

## Title options

1. *What Carries the KV-Cache Eviction Residual Is Model-Dependent*
2. *Neurons or Heads? A Certified Mediation Audit of Training-Free KV-Cache Eviction*
3. *Not Universal: the Carrier of the KV-Eviction Residual Dissociates Across Models*

## Abstract (draft, ~150 words)

Training-free KV-cache eviction (SnapKV/H2O/KVzip/…) drops key–value entries to save memory; the strongest such
"rival" presses still leave a small but measurable answer-token residual. We ask **which internal component
carries that residual** — MLP neurons or attention heads — and answer it with a *certified* instrument: a replay
oracle that reproduces the model's tail forward under the eviction gate (validated to equal the HF forward), a
mediation measure that restores each family's units to their clean values and reads the fraction of eviction
ΔNLL recovered at full capacity (its *ceiling*), and a battery of hand-wired "organism" models with known ground
truth on which the instrument is validated (6/6 correct, a broken-instrument control fails). Thresholds are
pre-registered. Across three protocol-matched models the carrier **dissociates**: MLP neurons in Llama-3.1-8B and
Yi-1.5-9B, attention heads in Mistral-7B-v0.3. A fourth model (Qwen2.5-7B) is ambiguous under press- and
depth-controlled follow-ups. So there is **no universal "neurons mediate" story** — the carrier is a property of
the model. We release the oracle + instrument.

## Section skeleton (4 pages + refs; page budget in [ ])

1. **Introduction** [0.75 pg] — KV eviction & training-free repairs; the residual; the interpretability-to-eviction
   question; our answer (model-dependent) + the methodological contribution. End with a 3-bullet contributions list.
2. **Setup: the two-axis audit** [0.5 pg] — models, RULER tasks (aggregation cwe/fwe focus), question-hidden
   eviction regime (budget 0.875, masked), best-rival keep-set. Axis 1 (is there a residual?) / Axis 2 (what
   carries it?). Cite `FINDINGS_REPORT §2`.
3. **Method** [1.0 pg] — *the core novelty.* (a) certified replay oracle (`stark/oracle/replay.py`; group-generic;
   anchor-KL validation, G1b PASS); (b) mediation instrument — restore neurons (down_proj) vs heads (o_proj)
   around the unmodified replay tail; the **ceiling** measure (all-neurons-in-band vs full-attn-rank) that is
   immune to sparse-arm saturation; carrier = higher ceiling, non-overlapping 95% CI; (c) organism validation
   (6/6 on 5/5 seeds; broken control fails; hook-transparency proofs). Cite `§3.1–3.3`, `results/g3`.
4. **Results** [1.25 pg]
   - **Axis 1** [0.25]: a residual survives the best rivals in late-layer aggregation/QA, not needles
     (`cwe 0.162, fwe 0.022, qa_1 0.115`; needles ≈ floor). `§4`.
   - **Axis 2 — the dissociation** [0.75]: **the figure** (`results/figures/carrier_dissociation.png`). Llama
     neurons 0.39 vs 0.10; Yi 0.57 vs 0.33; Mistral heads 0.65 vs 0.22. Pre-registered marginal-CI carrier rule;
     clean nulls. `§6.1`.
   - **Qwen + controls** [0.25]: ambiguous by the rule; fp32 oracle validated; press ruled out (Llama·ea stays
     neuron) and depth-resolved (head ceilings rise with depth in both models; paired Qwen−Llama gap persists but
     narrows). Label exploratory/not-pre-registered. `§6.4`.
5. **Limitations & what we do not claim** [0.25 pg] — diagnostic not a method; 3–4 models, mostly Llama-family,
   aggregation only, one regime; Yi pilot-scale & a substitution; Qwen magnitudes non-comparable; no mechanism.
   `§7`.
6. **Conclusion** [0.25 pg] — carrier is model-dependent; a portable certified audit; P2 teaser (carrier-aware
   eviction) in one sentence.

## Figures / tables

- **Fig 1 (hero):** `results/figures/carrier_dissociation.png` (the 6-bar carrier + control figure).
- **Table 1:** the gate chain (`§3.5`) — shows the validation ladder in one glance.
- **(optional) Fig 2:** organism validation summary (6/6, broken control fails) if space allows.

## Target venues (non-archival; re-check deadlines on official pages)

- A **NeurIPS / ICLR / ICML mechanistic-interpretability workshop** (these are typically non-archival — ideal).
- An **efficient-inference / long-context workshop** (ENLSP-style).
- Fallback archival B-tier only if a non-archival option is missed — but then P2 must differ substantially.
- *(`PUBLICATION_STRATEGY.md §2` has the early venue table; re-verify every date.)*

## Pre-submission checklist

- [ ] Confirm the chosen workshop is **non-archival** (protects P2).
- [ ] Every number traces to a committed artifact (already true — keep the evidence labels).
- [ ] Keep the honest scope; do not inflate Qwen or imply a method.
- [ ] Anonymize; strip server paths/account names from any released code.
- [ ] Release plan for the oracle + instrument (what subset of `stark/` to open-source).
