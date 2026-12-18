# G2 coverage screen — owner decision (2026-11-23): option (b), drop the community arm

**Decision.** Do NOT keep iterating on positive-control templates (option a). Take the
"drop community, keep neurons" path: the audit's primary unit stays the **unclustered
attribution-selected MLP neurons on the Instruct model**; Goodfire's released communities are
NOT used as a unit; the word "community" leaves the title and the C1 claims; the non-transfer of
the released communities to Instruct is itself a **reported finding**.

**Evidence this rests on (smoke tests only; not a full gate run):**
- The released communities were found on the **base** Llama-3.1-8B on web text; the audit must run
  on **Instruct** (the KV-eviction leaderboard/benchmarks are Instruct-only; G0 reproduced them).
- Positive control (community 180900, "copy the title term", on planted title-term copies, Instruct):
  whole-community necessity ~1e-5; even "off" (all L23-27 members except hubs zeroed) <= ~0.006.
  On the base model the same community reproduces on 9/9 uncut released prompts (necessity 0.77-3.98),
  and random size-matched sets stay <= 0.0025 — so the machinery is correct; the community does not
  transfer to Instruct at these positions.
- Diagnostic: 180900 is necessary on only 2/9 uncut prompts on Instruct.

**Status in the gate framework.** A failed positive control makes the screen VOID, not a clean
"coverage-below-floor FAIL" (configs/gates.yaml G2_coverage: void_rule / pass_requires, S5 E1).
The owner elects not to repair the instrument (no more templates) and to proceed on the neuron arm.
This is a pre-registered branch of the plan (S5 §2.4b: "drop community, keep neurons"; Stage 4 named
this outcome as likely). It can be revisited if a community positive control is later shown to
transfer to Instruct.

**Consequences.**
- Axis 2 proceeds with arms: (a) head-output directions, (b) unclustered MLP neurons [PRIMARY],
  (d) same-space PLS/PCA. The community arm (c) is dropped.
- G2_coverage is reported as a measurement ("released communities do not cover answer positions on
  Instruct"), not used to license a community claim.
- Still owner-set before any community *measurement* is reported as such: coverage floor, primary
  statistic, null-failure criterion (now only needed if communities are revisited).
