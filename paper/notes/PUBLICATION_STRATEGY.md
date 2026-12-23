# Publication Strategy

Date: 2026-11-20. Revised 2026-11-21 from the Stage 5 change specification
(`paper/review/S5_CHANGE_SPEC.md`, "the spec" below): the venue choice is now conditional on a Phase 0
trigger (§1); §2–§5 and §7 follow. Updated the same day for the lead's second, third and fourth
(last) sets of resolutions (spec §10.1, R18–R38; §10.2, R39–R50; §10.3, R51–R61; lead
resolutions, owner sign-off pending), `configs/gates.yaml` version 2.4.1 and
`configs/data_pools.yaml` version 1.4. The
Stage 1–4 reports cited here (`paper/review/S1_*` to `paper/review/S4_*`, "S1"–"S4") are each an in-project AI
reading, not peer review.

Dates are labelled **CONFIRMED** (on an official page) or **ESTIMATE** (last cycle's actual
dates, because the next cycle is not announced). Estimates are not commitments by
the venue. Re-check every date on the official page before planning around it.

I verified two pages myself: ICML 2027 dates (https://icml.cc/Conferences/2027/Dates) and ACL 2027
(https://2027.aclweb.org/). The rest were read by a research agent whose fetch tool summarises
pages, so quoted lines there are agent-reported.

---

## 0. CURRENT PLAN — post-results, owner-confirmed 2026-11-27 (supersedes the §1 recommendation)

The experiments are done, so the conditional §1 rule below is resolved: the project produced a **rigorous
diagnostic finding but no method win** (no carrier-aware eviction yet). The "Phase 0 trigger" for a NeurIPS main
track therefore did **not** fire. Owner chose a **2-paper plan**:

| Paper | Contribution | Status | Target |
|---|---|---|---|
| **P1** | Certified mediation audit + finding: *the carrier of the training-free KV-eviction residual is model-dependent* (Llama/Yi neurons, Mistral heads; Qwen ambiguous, press+depth-controlled) | **Writable now** from committed results — outline in `research/P1_WORKSHOP_OUTLINE.md` | **Non-archival** workshop (mech-interp / efficient-inference) |
| **P2** | *Carrier-aware* eviction/repair that beats the best training-free rival, with a memory/accuracy number | Needs new experiments | Main track (NeurIPS / ICML / ICLR / MLSys) |

**Rule that makes the split legitimate:** publish P1 at a **non-archival** venue so it is not prior publication;
P2 is then free to build on it. If P1 goes archival, P2 must be a substantially different contribution (the
method win clears that bar). Never have the same core result under review at two venues at once.

A mechanism paper (*why* the carrier differs; "P3") is upside only — pursue it only if the mechanism is clean, to
avoid salami-slicing. The early venue research below (§2–§7) still applies for picking concrete deadlines;
re-verify every date.

---

## 1. Recommendation (original, pre-results — superseded by §0)

**Venue rule** (`paper/review/S5_CHANGE_SPEC.md` §1, from the Stage 4 council — an in-project AI
reading, not peer review; adopted as the default, owner sign-off pending). It replaces the
unconditional NeurIPS 2027 recommendation of 2026-11-20.

NeurIPS 2027 main track only if the Phase 0 trigger holds. Otherwise TMLR (best fit), ICLR 2028
(late Sept 2027, estimated) with 16k / LongBench and a second model family, and an ICML 2027
workshop paper from the rival-repair table plus the coverage measurement.

| Role | Venue | Deadline | Status |
|---|---|---|---|
| Main track, **only if the Phase 0 trigger holds** | NeurIPS 2027 | about early May 2027 | ESTIMATE (2026 cycle: abstract 4 May, paper 6 May) |
| Trigger fails: best fit | TMLR | rolling | CONFIRMED model |
| Trigger fails, with 16k / LongBench and a second model family | ICLR 2028 | ≈ late Sept 2027 | ESTIMATE (2027 cycle: 18 / 25 Sept 2026) |
| Trigger fails: workshop paper from the rival-repair table plus the coverage measurement | an ICML 2027 workshop | not announced | ESTIMATE from 2026: suggested 24 Apr; the mech-interp workshop used 8 May and was non-archival |

COLM 2027, ARR → EMNLP 2027 and the ICLR 2027 workshops are outside the rule; their rows stay in
§2 for information.

**The trigger** (`configs/gates.yaml`, `G4_residual.venue_trigger`) is evaluated at the Phase 0
decision meeting, on fresh-seed pool G under V100 fp16. Items 1 and 2 are read on the
G4-residual pilot and the Step 0 pilot, which "also define the venue trigger" (spec §3.2;
`G4_residual.pilot`: pool G, question hidden, 0.75 and 0.875 removed); item 3 comes from the G3
pilot (organisms and power pilot on pool G; spec §3.2, §5), and "reachable n" is computed from the
pilots under the trigger rules, including the Axis-2 item set and the rule for cells whose best
rival B3 cannot label (spec §10.2 R40, §10.3 R52; table below). The best rival b* is selected on
half A of pool G; the trigger residual (item 1) and any "rivals suffice" interval are read at the
decision meeting on half B, outside the reserved slices of the re-run rule (§5); the confirmatory
residual is the pool-P table, whose 4k cells come from reserved-seed RULER-4k items that G0 did
not run (spec §10.3 R56, R59; `G4_residual.best_rival_halves`). All three must hold:

1. the best-rival residual exceeds the measured noise floor in ≥ 2 task families with reachable n;
2. Step 0 shows the residual is recoverable by a subset keep-set;
3. a testable neuron arm remains.

Item 1 is decided on the 95% CI: the lower bound of the best-rival residual must clear the noise
floor by the margin below (a reading: `configs/gates.yaml` `global_rules.decision` applies to
every gate, and `G4_residual` states no exception); the residual's endpoint and unit, the noise
floor's definition and measurement procedure, and the form of the per-item margin relative to that
floor are trigger rules fixed in the week-1 gates commit, before the noise floor is measured in
Phase 0 week 2 (table below; spec §10.2 R44, §10.3 R51, which supersedes R44's event for these).
Item 2 also needs Step 0's positive control to
pass: on the same pool-G items the search recovers at least as much as LU-KV + EA's keep-set at
the same budget; a search that loses is broken and is fixed before Axis 2 (spec §2.3b;
`G4_residual.step0`, `G4_residual.on_fail`), under the re-run rule in §5 (spec §10.2 R49, §10.3 R54). In item 3, communities are not required (S4 App. B;
a failed G2 screen drops the community arm and keeps the neuron arm, spec §2.4b).

The trigger **rules** are fixed in a flagged commit before the G4-residual pilot runs (Phase 0
week 3), except three that are fixed earlier, in the week-1 gates commit, before the noise floor
is measured (week 2): the floor's definition and measurement procedure, the residual's endpoint
and unit, and the form of the per-item margin relative to the floor (spec §10.3 R51). The pilots
(weeks 3–4) supply the values; the decision meeting (week 5) only applies the
rules (spec §10.1 R19, §10.2 R40, R42, R44, §10.3 R51, R52; `configs/gates.yaml` version 2.4.1,
`G4_residual.venue_trigger`). The earlier event for the rules, "before the decision meeting", fell
after the pilots whose results the rules judge. One value, not a rule, is signed later: reachable
n (= n_max), computed under the fixed rules from the pilots, is signed in a flagged commit before
the decision meeting (week 5), and pool P's n_max is that signed value (R40). The venue-trigger
items get one look, at the signed n (spec §10.3 R57; `global_rules.look_schedule`).

| Rule (source) | Status | `configs/gates.yaml` key |
|---|---|---|
| Margin of the residual above the noise floor, item 1 (R19) | unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3) | `G4_residual.venue_trigger.residual_margin_over_noise_floor` |
| The residual's endpoint and unit (task-score points per sub-task, or per-item answer-token ΔNLL) and the noise floor's definition and measurement procedure, item 1; the form of the per-item ΔNLL margin relative to the noise floor, items 1 and 3 (R44, R51) | unset (set by the owner in a flagged commit before the noise floor is measured, Phase 0 week 2: the week-1 gates commit). R51 supersedes R44's event ("before the G4-residual pilot runs") for these | `G4_residual.venue_trigger.residual_endpoint_and_floor` |
| What counts as a task family, item 1 (R19) | unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3). Lead proposal: RULER's own task categories (from memory; to be checked against the RULER paper) | `G4_residual.venue_trigger.task_family_definition` |
| How "reachable n" (= n_max) is computed, items 1 and 3: the power rule (target power, α, effect size) and the per-item answer-token ΔNLL margin over the fp16 floor that decides which items count toward n (distinct from the residual margin of item 1 above) (R19, R40) | unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3). R40 makes both trigger rules and supersedes R21's "before the G3 pilot". The margin's form relative to the noise floor is fixed earlier, in the week-1 gates commit (R51; endpoint-and-floor row above) | `G3_mediation.phase0_pilot.power_rule`; `G3_mediation.phase1_decisive.item_margin_over_fp16_floor` (pointer: `G4_residual.venue_trigger.power_rule_and_item_margin`) |
| The Axis-2 item set: which items count toward n, items 1 and 3 (R52) | unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3). Reachable n is computed under it | `G4_residual.venue_trigger.axis2_item_set` |
| The rule for cells whose best rival B3 cannot label, items 1 and 3 (R52) | unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3). Reachable n is computed under it | `G4_residual.venue_trigger.unlabellable_best_rival_cells` |
| Value, not a rule: reachable n (= n_max), items 1 and 3 (R40, R52) | unset (set by the owner in a flagged commit before the decision meeting, Phase 0 week 5). It is the value computed under the rules in the three rows above from the pilots; pool P's n_max is that signed value | `G4_residual.venue_trigger.reachable_n`; `G3_mediation.phase1_decisive.n_max` |
| What counts as a "testable neuron arm", item 3 (R19) | unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3) | `G4_residual.venue_trigger.testable_neuron_arm` |
| How cells are aggregated for item 2 (R19) | unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3) | `G4_residual.venue_trigger.cell_aggregation_for_item_ii` |
| Order of the pre-declared move: 0.9375 removal, or 16k fresh-seed RULER / LooGLE on pool G (R20, R46) | unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3). Lead proposal: 0.9375 removal, then 16k / LongBench only if still empty; under R46 the 16k branch reads pool-G 16k items, and LongBench is pool-P reporting only | `G4_residual.move_order`; `G4_residual.pre_declared_move` |
| Whether a residual seen only after the pre-declared move counts for item 1 (R42) | unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3) | `G4_residual.venue_trigger.post_move_residual_counts` |
| Best-rival selection rule: endpoint (teacher-forced answer-token ΔNLL or task score) and tie rule (R23) | unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3). Already fixed (R56): b* is selected on half A of pool G, and the trigger residual is read on half B, outside the reserved slices | `G4_residual.best_rival_selection_rule`; `G4_residual.best_rival_halves` |
| Step 0 search procedure, item 2 (spec §2.3b) | unset (set by the owner in a flagged commit before Phase 0 week 3) | `G4_residual.step0.search_procedure` |
| "Recoverable" in item 2: the share of an item's damage the search must recover (R24) | unset (set by the owner in a flagged commit before Phase 0 week 3, with the Step 0 search procedure) | `G4_residual.step0.recoverable_share` |

A gate with an unset value cannot be evaluated, so the trigger cannot be applied until every rule
in the table is set and the value of reachable n is signed. Under R40 that value is signed in a
flagged commit before the decision meeting (table above), so it is set when the trigger is
applied. A trigger that cannot be evaluated has not held, so the fallback venues apply
(`G4_residual.on_fail.venue_trigger`); the lead has recorded this rule (spec §10.3 R60;
`G4_residual.venue_trigger.evaluability`), which replaces this file's earlier reading of spec
§1's "only if". For the venue, Phase 0 decides only the trigger; the
decisive held-out G3 test (two-sided mediation test) runs on pool P in Phase 1.

**Gaps in the trigger, now resolved by the lead.** The four gaps flagged here for the lead
(timing, task family, setting, amount) are resolved in spec §10.1 (R18–R20, R24), §10.2 (R40,
R42–R44) and §10.3 (R51, R52, R56) and carried into `configs/gates.yaml` version 2.4. The
question left open after §10.1 (end of *Setting*) is now a trigger rule, still unset (R42). No
rule is supplied here:

- *Timing* (R19, R40, R51, R52). The rules were to be set "before the decision meeting" (week 5),
  after the G4-residual pilot (week 3) and the G3 pilot (week 4) whose results they judge. They are now
  fixed before the G4-residual pilot runs (table above), in line with the `configs/gates.yaml`
  header rule that thresholds are fixed before any gated result is computed. R51 fixes three of
  them earlier still, in the week-1 gates commit, before the noise floor is measured (week 2): the
  floor's definition and measurement procedure, the residual's endpoint and unit, and the form of
  the per-item margin relative to the floor (under R44 they were due before week 3, so they could
  be set after the floor was measured). R40 adds the power
  rule and the per-item ΔNLL margin behind reachable n to these rules (it supersedes R21's "before
  the G3 pilot"; under the earlier events both were fixed only after the week-3 residuals were
  visible), and R52 adds the Axis-2 item set and the rule for cells whose best rival B3 cannot
  label, which also decide reachable n. Only the value of reachable n is signed later, before the
  decision meeting.
- *Task family* (R19). Now a trigger rule (table above).
- *Setting* (R18, R20, R42, R43, R46, R56). "Rivals suffice" is declared only after the
  pre-declared move, and only if at least one task family has reachable n: in every such family
  the 95% CI upper bound of the best-rival residual must be ≤ the noise floor plus the trigger
  margin, at 4k **and** after the move; the interval is read on half B of pool G, outside the
  reserved slices, with b* selected on half A (R56; `G4_residual.best_rival_halves`). Families
  without reachable n are reported as inconclusive; if no family
  has reachable n, the verdict is "inconclusive", never "rivals suffice" (R43, amending R18;
  `G4_residual.rivals_suffice_rule`). At 4k alone, "no residual above the floor" triggers the
  move, not the verdict. The move's order is a trigger rule, and its 16k branch reads pool-G 16k
  items (table above; R46). Whether a residual found only after the move can satisfy item 1 is now
  a trigger rule too: unset (set by the owner in a flagged commit before the G4-residual pilot
  runs, Phase 0 week 3; R42; `G4_residual.venue_trigger.post_move_residual_counts`).
- *Amount* (R24). The share of an item's damage the search must recover is now a rule in the table
  above, fixed with the Step 0 search procedure;
  `G4_residual.venue_trigger.step0_recoverable_required` stays `true`.

**Novelty and odds** (the council judge's judgement, not data; `paper/review/S4_COUNCIL_REPORT.md`
App. B, an in-project AI reading, not peer review):

- Novelty 4/10 (the seats gave 4, 5 and 4). About 6/10 if a held-out, band-matched neuron effect
  survives both the head arm and the PLS arm on a non-needle residual and replicates on a second
  model family; about 3/10 for a "rivals suffice" result.
- NeurIPS 2027 main-track odds, if executed well: ≈ 10–20% overall; ≈ 25–35% if the neuron effect
  survives both competitors (the head arm and the PLS arm) and replicates; < 10% for "rivals
  suffice" with communities untestable. The neuron-effect case can be known only after the
  Phase 1 decisive test and its replication, not at the Phase 0 meeting. The base acceptance rate
  was not verified (§7).

Reasoning:

- **No experiment in the plan has been run.** The repo audit shows the evaluation harness itself
  must be rebuilt first.
- **Hardware is 3–4 V100 32 GB.** Two 7–8B model families and contexts up to 16k are estimated
  to be within reach; 70B and 128k are not (§4; estimates, none measured). That weakens a pure
  method paper at NeurIPS more than it weakens an analysis-led one. A complete paper is estimated
  to take 4–5 months (an estimate written before the Stage 4 changes and not re-derived here; see
  `MASTER_RESEARCH_PLAN.md`), which lands in about April 2027.
- **ICML 2027 (22 Jan 2027, CONFIRMED) is nine weeks away and not realistic.** Submitting a thin
  paper there would also burn the idea in a crowded area.
- **NeurIPS is where this line of work is concentrated** (H2O, SnapKV, KVzip oral, KeyDiff, Ada-KV,
  and at least 20 KV-cache posters in 2026) and the estimated date matches the timeline. **It is
  the main-track target only under the trigger:** the most likely 4k outcome is "rival accounts
  suffice" (stated prior, §5; at 4k alone it triggers the pre-declared move, not the verdict, spec
  §10.1 R18), and its main-track odds are under 10% if communities are untestable (judgement,
  above).
- **TMLR fits a careful single-family 8B audit at 16k or less best** (judgement, from the venue
  rule above). It reviews on a rolling basis and has published an analysis-style eviction paper
  (§6, agent-reported); acceptance is not automatic.
- **ICLR 2028 is open only with added scale:** 16k / LongBench and a second model family, both
  estimated to be within V100 reach (§4; estimates, not measured until the smoke test, spec §6).
  Oracle contexts are capped at 8k in Phase 0; a 16k oracle subset is built only if the
  pre-declared move to 16k is taken, with its cost re-estimated after the smoke test (spec §6,
  §10 R10). Whether this route's 16k covers the audit or only the end-task tables is not specified
  (spec §1; S4 App. B): unset (set by the owner in a flagged commit before the run it governs, and
  before pool P opens if it affects pool P; the default event of spec §10.2 R48). An audit at 16k
  would need that subset.
- **The workshop paper** (the rival-repair table plus the coverage measurement, G2) belongs to the
  trigger-fails branch; publishing the rival-repair table early is a separate owner decision
  (below).
- **COLM has the best stated scope match** ("memory efficient methods", "interpretability",
  "inference algorithms for LMs") and has accepted an interpretability-guided compression paper,
  but its estimated deadline is five weeks earlier than NeurIPS. It is outside the venue rule. The
  2026-11-20 condition stays: treat it as an option only if the go/no-go pilot (Phase 0) finishes
  early and positive, read here as "early, with the trigger holding" (a reading; the spec is
  silent on COLM); choosing it would be an owner decision. COLM forbids concurrent conference
  submission, so it is COLM *or* NeurIPS, not both.
- **Architecture venues (ASPLOS, ISCA, MICRO, HPCA) are a poor fit** unless the paper gains a
  hardware or OS-level contribution. Not recommended.
- **MLSys** expects integration into a real serving system (e.g. vLLM). Possible for a later
  systems-focused follow-up; 2027 deadline has passed.

**Owner decisions on publication** (`paper/review/S5_CHANGE_SPEC.md` §8, which assigns them to
`MASTER_RESEARCH_PLAN.md` §6):

1. Confirm the council's reframed central claim (the two-axis audit, §5) and the conditional venue
   rule above. The rule replaces the unconditional NeurIPS 2027 choice the owner accepted on
   2026-11-20 (`MASTER_RESEARCH_PLAN.md` §6); until the owner signs off, both are the default,
   not approved decisions.
2. Fix the trigger rules in the table under "The trigger" above in flagged `configs/gates.yaml`
   commits. In the week-1 gates commit, before the noise floor is measured (Phase 0 week 2): the
   residual's endpoint and unit, the noise floor's definition and measurement procedure, and the
   form of the per-item margin relative to the noise floor (R51). Before the G4-residual pilot
   runs (Phase 0 week 3): the margin of the residual above the noise floor (item 1); how
   "reachable n" is computed (the power rule and the per-item ΔNLL margin); the Axis-2 item set and the rule for cells whose best rival B3 cannot
   label (R52); the task family; the "testable neuron arm"; the cell aggregation for item 2; the
   move's order; whether a residual seen only after the move counts for item 1; and the
   best-rival selection rule. The Step 0 search procedure with its "recoverable" share: before
   Phase 0 week 3. Sign the value of reachable n (= n_max), computed under these rules from the
   pilots, in a flagged commit before the decision meeting (week 5). The pilots supply the
   values; the decision meeting only applies the rules (spec §10.1 R19, R20, R23, R24; §10.2 R40,
   R42, R44; §10.3 R51, R52). The lead has resolved every gap flagged under the trigger; the rules
   themselves are still unset.
3. **Decide whether to publish the rival-repair table early as a workshop paper, given the
   Goodfire race.** The Goodfire team has named linking neuron communities across positions to
   heads (the C1a question, defined in §5) as its next step (`paper/review/S1_LITERATURE_REPORT.md` §3,
   an in-project AI reading, not peer review). The rival-repair pilot runs in Phase 0 on pool G
   (b* selected on half A, the trigger residual read on half B; spec §10.3 R56); the residual
   table, the confirmatory residual, is Phase 1, measured once on pool P, with its 4k cells on
   reserved-seed RULER-4k items that G0 did not run, as the paper discloses (spec §2.3b, §10.3
   R59). How a workshop paper interacts with a later NeurIPS 2027 or ICLR 2028 submission depends
   on rules not yet announced (not checked; the 2026 mech-interp workshop was non-archival).
4. Ask the LU-KV authors which model (base or Instruct) and data built the shipped curves; any
   "rivals suffice" verdict is worded conditionally until then (spec §8).
5. Confirm the lead resolutions of spec §10 — DuoAttention variants and reporting unit,
   GraphEviction in the appendix, the C2 score set, F on pool G (spec §8); the baselines block in
   §4 follows them.

---

## 2. Venue table

| Venue | Next deadline | Status + source | Notification | Conference | Pages | Fit |
|---|---|---|---|---|---|---|
| ICML 2027 | Abstract 14 Jan 2027; paper 22 Jan 2027 (AoE) | **CONFIRMED**, verified by me: https://icml.cc/Conferences/2027/Dates | First-stage rejections 23 Feb; final 3 May 2027 | 31 Jul – 6 Aug 2027, Rio de Janeiro | 8 | Strong; too early |
| NeurIPS 2027 | not announced; about early May 2027 (ESTIMATE) | ESTIMATE from 2026: abstract 4 May, paper 6 May. https://neurips.cc/Conferences/2026/Dates ; 2027 listed only as "Europe": https://neurips.cc/Conferences/FutureMeetings | 2026: 24 Sep | 2027: Europe, dates TBA | 9 (2026) | Strong; **main track only if the Phase 0 trigger holds** (§1) |
| ICLR 2027 | passed (18 / 25 Sep 2026) | CONFIRMED: https://iclr.cc/Conferences/2027/Dates | 16 Dec 2026 | 26–30 Apr 2027 | 9 | — |
| ICLR 2028 | not announced; ≈ late Sep 2027 (ESTIMATE) | ESTIMATE from the 2027 cycle (18 / 25 Sep 2026) | — | — | 9 | If the trigger fails, only with 16k / LongBench and a second model family (§1) |
| COLM 2027 | not announced | ESTIMATE from 2026: abstract 26 Mar, paper 31 Mar. https://colm.cc/Conferences/2026/Dates | 2026: 8 Jul | 2026: 6–9 Oct, San Francisco | 9 | Very strong scope |
| ACL 2027 (ARR) | ARR 4 Jan 2027; commitment TBA | **CONFIRMED**, verified by me: https://2027.aclweb.org/ | TBA | 17–22 Aug 2027, Kyoto | 8 long / 4 short | Good; too early |
| ARR later cycles | not announced past January | ESTIMATE from 2026: 16 Mar, 25 May, 3 Aug, 12 Oct. https://aclrollingreview.org/dates | ≈9.5 weeks after deadline | — | 8 / 4 | — |
| EMNLP 2027 | not announced | ESTIMATE: ARR late May, commitment early Aug (2026: ARR 25 May, commitment 2 Aug). Tentative location note: https://www.aclweb.org/portal/node/14548 | 2026: 20 Aug | tentatively early Nov 2027 | 8 / 4 | Good; outside the venue rule (§1) |
| NAACL 2027 | ARR deadline passed (12 Oct 2026); commitment 23 Dec 2026 needs existing reviews | CONFIRMED: https://2027.naacl.org/calls/main_conference_papers/ | 10 Feb 2027 | 1–5 Jun 2027, San Francisco | 8 / 4 | Closed for us |
| MLSys 2027 | passed (30 Oct 2026) | CONFIRMED: https://mlsys.org/Conferences/2027/Dates | 28 Feb 2027 | 21–25 Jun 2027, Bellevue | 10 (2026) | Needs systems integration |
| TMLR | rolling | CONFIRMED: https://jmlr.org/tmlr/ | reviews 2–4 weeks after assignment | journal; optional conference presentation | any | **Best fit if the trigger fails** (§1): a careful analysis paper |
| AAAI-28 | not announced | ESTIMATE from AAAI-27: 21 / 28 Jul 2026. https://aaai.org/conference/aaai/aaai-27/main-technical-track-call/ | — | — | 7 + 2 | Moderate |
| ASPLOS 2028 | not announced | 2027 cycles (15 Apr, 9 Sep 2026) passed. https://www.asplos-conference.org/?p=8512 | — | — | 11 | Weak |
| ISCA 2027 | main track passed (9 / 16 Nov 2026); industry track 6 / 13 Dec 2026 requires mostly industry authors | CONFIRMED: https://iscaconf.org/isca2027/ | 26 Mar 2027 | 5–9 Jun 2027, Atlanta | not found | Weak |
| MICRO 2027 | not announced | ESTIMATE from 2026: 31 Mar / 7 Apr. https://microarch.org/micro59/ | — | — | not found | Weak |
| HPCA 2028 | not announced | 2027 (24 / 31 Jul 2026) passed. https://conf.researchr.org/track/hpca-2027/hpca-2027-main-conference | — | — | 11 | Weak |
| ICLR 2027 workshops | suggested contribution deadline 1 Feb 2027; workshop list due 29 Nov 2026 | CONFIRMED timeline: https://iclr.cc/Conferences/2027/WorkshopGuidelines | by 26 Feb 2027 | 29–30 Apr 2027 | per workshop | Outside the venue rule (§1); an early workshop paper is an owner decision (§1). Only for results that may be reported: the residual table measured once on pool P after its freeze commit (Phase 1; its 4k cells on reserved-seed RULER-4k items that G0 did not run, as the paper discloses; spec §10.3 R59), or the G2 coverage result (G2 passes only if coverage clears the coverage floor AND its positive control, community 180900, passes AND both nulls fail; a failed screen is a reportable finding only if that positive control passes and the nulls fail; a screen whose positive control fails or whose null passes is void and the instrument is fixed; spec §2.4b, §10.1 R25, §10.3 R55). The Phase 0 pilot residuals select the best rival b* on half A of pool G and read the trigger residual on half B, so they are not the reported residual (spec §2.3b, §10.3 R56; S4 "Strongest objections", Change 1: otherwise a winner's curse) |
| ICML 2027 workshops | not announced | ESTIMATE: 2026 suggested 24 Apr; mech-interp workshop used 8 May. https://mechinterpworkshop.com/cfp/ | — | 5–6 Aug 2027, Rio | 4 or 8 | Workshop paper from the rival-repair table plus the coverage measurement if the trigger fails; early publication is an owner decision (§1) |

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
- **Final novelty claims wait for five full texts** (internal requirement, not from a CFP;
  `paper/review/S5_CHANGE_SPEC.md` §8; `paper/review/S4_COUNCIL_REPORT.md`, "What the judge says still needs a
  human", item 1 — an in-project AI reading, not peer review). The four blocked OpenReview papers
  (t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV, mzHYHjcJev) and Afterglow's full text (w2RJU9nP89) must be
  read before the novelty claims are finalised (spec §8); until then only the §5 wording, with its
  "unread" caveat, is used. Their OpenReview note endpoints returned 403 to automated access (the
  one blocked-source list is in §7; spec §10.1 R35). **Action:** a person with a browser fetches
  them (owner decision; spec §8 assigns it to `MASTER_RESEARCH_PLAN.md` §6).
- **Known public cells** (internal requirement, not from a CFP; spec §2.6;
  `configs/data_pools.yaml`, `P_report.note`). Wherever pool-P results on the leaderboard RULER-4k
  cells are reported, the paper states that the public leaderboard aggregates were already known
  to the authors. The confirmatory 4k residual cells of the rival-repair table do not use those
  items: G0 runs the rival arms on the leaderboard RULER-4k set, so these cells come from
  reserved-seed RULER-4k items in pool P that G0 did not run, and the paper discloses this (spec
  §10.3 R59; `configs/data_pools.yaml` version 1.4.1, `P_report.contents`).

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

For this paper, reviewers will also expect three things that the head-level evidence makes
necessary (from the Stage 2 referee and Stage 4 council readings, each an in-project AI reading,
not peer review; `paper/review/S5_CHANGE_SPEC.md` §2.4, §4):

- **The head-level rival.** LU-KV + Expected Attention is a mandatory baseline. On the public
  leaderboard it scores 91.83 on RULER-4k at 0.875 removed, against 45.13 for the Expected
  Attention row (leaderboard cells,
  lead-recomputed (2026-11-21, Space commit e81fc403a5; paper/review/checks/recompute_leaderboard_cells.py),
  spec §10.1 R36; G0 reference cells in `configs/gates.yaml`), and a Stage 2 referee question asks
  why that baseline is not in the tables. Scope of the two cells: they are not at the same
  retained fraction (LU-KV's 0.875 row
  removes 0.880; spec §2.3b); the Expected Attention row is the AdaKV-EA anchor, with different
  scorer settings and allocation, so the gap is not LU-KV's budgets alone (spec §2.3b; S4 App. C);
  LU-KV's budgets are non-uniform and evaluated by masking, and nothing is claimed under a uniform
  physical budget (`paper/review/S1_citation_check.md`); both ran with flash_attention_2 and dtype auto,
  not V100 fp16 (`configs/gates.yaml`, G0 `provenance_note`). Afterglow (abstract only) gives a
  span-by-head account of query-aware needle failures and is cited next to LU-KV.
- **The two-sided test.** Given head-level restoration, reviewers will ask what neurons explain
  beyond heads. The G3 decision (two-sided mediation test) can return "heads suffice" as well as
  "neurons beyond heads and beyond PLS", with planted organisms O1–O3 and nulls; every branch is
  reportable (§5). The verdicts are mutually exclusive: "neurons beyond heads and beyond PLS" also
  needs the point estimate of Rec(b) − Rec(a) (neuron arm minus head arm) ≥ δ and the 95% CI
  lower bound of Rec(b) ≥ the recovery floor, and "diffuse" needs every arm's 95% CI upper bound
  below the recovery floor, and the all-neurons-in-band ceiling clears the floor (95% CI lower bound; otherwise inconclusive: not recovered in these bands; erratum E3) (spec §10.3 R53; `G3_mediation.phase1_decisive.decision`). Its
  equivalence zone ±δ, its recovery floor, the rule that picks the decision rank r* from the
  band-ceiling curves and the band-placement rule are unset (set by the owner in a
  flagged commit before the G3 pilot runs, Phase 0 week 4; explicit pilot values are allowed), so
  that the pilot's organism check can fail; any later change is treated as a repair under the re-run rule (a flagged commit recording the pilot run and the arm recoveries already seen; organisms re-run on unused reserved items; within the two-repair cap; erratum E5) (spec §10.2 R41; `configs/gates.yaml` version 2.4.1,
  `G3_mediation.phase0_pilot.decision_values_signed_before`). The headline verdict is read in a
  primary band, unset (set by the owner in a flagged commit before the G3 pilot runs, Phase 0
  week 4, declared with the band-placement rule); other bands are secondary (spec §10.3 R53;
  `G3_mediation.phase1_decisive.decision.primary_band`).
- **The same-space PLS arm.** Neurons sit downstream of heads (fan-in), so a neuron "win" at
  matched rank can be convergence rather than function. The control is arm (d): PLS / PCA
  directions fitted in the same MLP hidden space, at the same rows and matched rank.

The current repo meets none of these. `EXPERIMENTAL_PLAN.md` is built toward this floor, but the
available hardware (3–4 V100 32 GB) caps what it can reach. Every answer below is an estimate,
none measured (no experiment has run; `paper/review/S3_FEASIBILITY_REPORT.md` worked from code,
documentation and arithmetic, without a GPU); the smoke test gives the first measurements
(spec §6):

| Floor item | Reachable on V100s? |
|---|---|
| 3+ models, two families | Two families at 7–8B; a 14B model on two cards, end-task only, if capacity remains |
| One larger (≈70B) model | **No** |
| Full LongBench + RULER/SCBench + needle | Yes, with contexts ≤ 16k (32k if the smoke test allows); no 128k |
| 3–5 budgets | Yes (sweeps on subsets, reported cells at full size) |
| Baselines | Yes, with two exceptions: `ObservedAttentionPress` (H2O-style) runs out of memory from ≈ 8k, and `KVComposePress` is limited to short contexts and dropped from 16k tables (`paper/review/S3_FEASIBILITY_REPORT.md` §2–§3, an in-project AI reading from code, not measured); neither is used. A maskless prefill of a grouped-query model needs the SDPA GQA fix on V100 (S3 §1). Official KVzip code needs FlashAttention, so its KVPress port is used. The main table is cut to 8 by choice (below) |
| Efficiency | Peak memory: yes. Latency and throughput: only on V100 without FlashAttention, so relative numbers only |
| Ablations | Yes, on subsets and on one model |

**Baselines in this plan** (`paper/review/S5_CHANGE_SPEC.md` §4, cut to 8; see also
`EXPERIMENTAL_PLAN.md` §5). References (not counted): full cache; random.

| # | Method | Family | Regime | Source |
|---|---|---|---|---|
| 1 | StreamingLLM | structural (sinks + window) | both | KVPress |
| 2 | SnapKV | observation-window attention | question visible | KVPress |
| 3 | Expected Attention (uniform budgets, ε 0.02, sink 4, window 1) | analytic future query | question hidden | KVPress |
| 4 | **LU-KV + Expected Attention** | head-level allocation (mandatory rival) | question hidden | KVPress |
| 5 | **DuoAttention** (released gates, plus the on-the-fly-gates variant; reported by the fraction of entries removed, nominal head fraction stated) | head-level retrieval/streaming | both | KVPress |
| 6 | KVzip | reconstruction | question hidden | KVPress |
| 7 | **KVzip+** | reconstruction with output normalisation (rival repair for aggregation) | question hidden | KVPress |
| 8 | Behavior-Preserving KV (**conditional**: main table only if fork B runs; otherwise the question-visible appendix table) | output-aware (direct path) | question visible | re-implemented |

Rival-repair wrapper, not a standalone baseline: Afterglow, query-aware regime only, configured as
KVPress's registry entry `critical_adakv_snapkv_afterglow` (the leaderboard snapshot has no
Afterglow cell; S4 App. D). Planted faults (spec §2.3b, §10.1 R26; `configs/gates.yaml`
`G4_residual.afterglow_wrapper`): at γ = 1e-3 its keep-sets must be near-identical to the unwrapped
press within an overlap tolerance (γ = 0 cannot run); and, because a no-op wrapper would pass that
fault, at the configured γ its keep-sets must differ from the unwrapped press beyond the overlap
tolerance on at least one needle sub-task, or the wrapper is treated as broken. The tolerances are
unset (set by the owner in a flagged commit before the Afterglow wrapper runs, Phase 1).

**Owner decision (flagged):** KVzip+ replaces KeyDiff in the 8 on the council's recommendation
(Stage 4, an in-project AI reading, not peer review; KVzip+ cwe 93.94 vs KVzip 84.34 at 0.875,
lead-recomputed (2026-11-21, Space commit e81fc403a5; paper/review/checks/recompute_leaderboard_cells.py),
spec §10.1 R36, and also verified by the council judge, S4 App. D; cross-run: the KVzip+ cell uses
the model-id string `Meta-Llama-3.1-8B-Instruct` and the KVzip cell `Llama-3.1-8B-Instruct` (R36;
`paper/review/checks/recompute_leaderboard_cells.out.txt`), and the council judge reports different
config schemas too, S4 App. C; leaderboard runs used flash_attention_2 and dtype auto, not V100
fp16); KeyDiff moves to the appendix.

Appendix only: SubKV and GraphEviction (v1 project code, ported and run once in the new harness),
KeyDiff. Dropped from main tables: EchoPress, KVgrad, KVzap, Compactor, CriticalKV, DropKV,
PyramidKV, Ada-KV, HeadKV, CAKE, LaProx, TOVA, Knorm, ChunkKV, R-KV, BeaconKV, ThinKV, CommunityKV,
CAOTE, DefensiveKV, GVote, LookaheadKV / LAQ, AgentKV, TRIM-KV, and Expected Attention with offline
statistics (a fork-A proxy control, withdrawn with fork A). "Random with the prompt kept" is a
variant of the random reference. `ObservedAttentionPress` and `KVComposePress` are not used
(memory, S3). Against the floor above: SnapKV and StreamingLLM are in the 8; PyramidKV, Ada-KV and
TOVA are dropped from the main tables; H2O is not among the 8.

C2's score set (the causal-fidelity benchmark of eviction scores) is the scoring rules of these 8
plus the appendix entries; it replaces "≥ 12 published scores" (lead decision; the owner may widen
it).

Consequence: a *method* paper would meet the scale objection at a main-track venue. Fork A is
withdrawn, and fork B is "optional, deferred; not in Phase 0", so the paper leads with the
analysis (C1, C2 and the rival-repair table, §5), which depends less on scale. Scale still bounds
the venue: the ICLR 2028 route needs 16k / LongBench and a second model family (§1). Spec §8
assigns the venue rule and its trigger quantities to the owner's decision list in
`MASTER_RESEARCH_PLAN.md` §6.

---

## 5. Positioning

- **The area is saturated with "a better eviction score" papers.** Searches for "KV cache" hit the
  result cap at ICML 2026, NeurIPS 2026 and among ICLR 2027 submissions. A paper whose only claim
  is a higher LongBench average will be hard to distinguish.
- **Interpretability is the differentiator, but only if it does work in the paper.** The closest
  precedent for an interpretability-led cache paper at a top venue is *Retrieval Head
  Mechanistically Explains Long-Context Factuality* (ICLR 2025 oral) and its descendants
  DuoAttention and HeadKV. Reviewers will compare against those. The head-level account is now
  strong (LU-KV, from leaderboard cells
  lead-recomputed (2026-11-21, Space commit e81fc403a5; paper/review/checks/recompute_leaderboard_cells.py),
  spec §10.1 R36; *Lost in a Few Heads*, full text read in S1, on block selection in
  sparse-attention models; *Beyond Attention Entropy*, full text
  read in S1, a Zenodo preprint, not peer reviewed, on three models, none of them
  Llama-3.1-8B, S4 App. D), and Afterglow (abstract only) already gives a span-by-head account of
  query-aware needle failures, so the paper must show what neurons add beyond heads (§4;
  `paper/review/S1_LITERATURE_REPORT.md` §4, an in-project AI reading, not peer review).
- **The paper is a two-axis audit** (`paper/review/S5_CHANGE_SPEC.md` §1; Stage 4 council decision, an
  in-project AI reading, not peer review; adopted as the default, owner sign-off pending):
  *a two-axis audit of question-hidden KV-eviction damage on Llama-3.1-8B-Instruct.*
  - *Axis 1 — why selection fails.* After the strongest training-free repairs (token-level span
    propagation; head-level offline budgets, LU-KV; KVzip+ scoring normalisation), is the
    remaining damage (a) not recovered by an answer-aware subset keep-set search at that budget,
    (b) recoverable only by a selection that knows the question, or (c) recoverable and missed for
    other reasons? A search gives a lower bound on recoverability: it can show that damage is
    recoverable, never that no subset recovers it (the lead's correction to the council wording
    "not recoverable by any subset").
  - *(b) vs (c)* is read from the contrasts of a 2×2 on the QA cells (question used for scoring:
    yes / no × question K/V computed before or after compression), with a margin that is unset
    (set by the owner in a flagged commit before pool P opens); spec §2.3b, §10 R11;
    `configs/gates.yaml` `G4_residual.axis1_b_vs_c_margin`. The (b)/(c) split is for QA cells
    only; non-QA cells report "recovered by the search" vs "not recovered by the search" (spec
    §10.1 R33; `G4_residual.step0.split_b_vs_c`).
  - *Axis 2 — where the recoverable remainder is mediated.* By head-output directions; by MLP
    neurons beyond heads and beyond a learned same-space subspace at matched rank; or by none
    (diffuse).
  - A pre-registered two-sided test with planted organisms and nulls decides; **every outcome is
    reportable**; the verdicts are mutually exclusive, and the headline verdict is read in one
    primary band (table below; spec §10.3 R53).
  - The word "community" appears only if the coverage screen (G2) passes. The G2 coverage floor and
    the primary coverage statistic (overall, by Goodfire class, or as a share of damaged items) are
    unset (set by the owner in a flagged commit before any G2 result); the statistic is named with
    the floor (spec §10.1 R25). Its nulls that must fail are Goodfire's shuffled dictionary and
    matched random neurons, and its positive control that must pass is community 180900 on planted
    title-term copies (`configs/gates.yaml` `G2_coverage`; spec §2.4b). G2 passes only if
    coverage clears the coverage floor AND the positive control passes AND both nulls fail; a
    screen whose positive control fails or whose null passes is void, whatever its coverage (spec
    §10.3 R55; `G2_coverage.pass_requires`). A failed screen is a reportable finding only if that
    positive control passes and the nulls fail; otherwise the screen is void and the instrument is
    fixed, under the re-run rule below (R25; `G2_coverage.void_rule`). A community-level
    claim also needs arm (c) to meet the "beyond heads and beyond PLS" rule and
    `G3_concentration_secondary` to pass with every null failing (`configs/gates.yaml`,
    `success_criteria.community_word_in_claim`).
  - Stated prior (from verified public cells, not V100 fp16): the most likely 4k answer is "rival
    accounts suffice"; any neuron result likely needs 0.9375 removal or 16k / LongBench. At 4k
    alone, "no residual above the floor" triggers the pre-declared move, not the verdict; "rivals
    suffice" is declared only after the move, under the conditions in the table below (spec §10.1
    R18, §10.2 R43).

Contributions (`paper/review/S5_CHANGE_SPEC.md` §1):

| | Contribution | Status |
|---|---|---|
| **C1** (lead) | The two-axis audit above: rival-repair residual (Axis 1) and the two-sided, dimension-matched mediation test (Axis 2) | analysis; publishable on every branch |
| **C2** (instrument) | Segment-aware oracle certified equal to the physical-pruning harness (G1b), and entry-granular causal labels with set-level tests | instrument; no "largest" |
| **Rival-repair table** | Strongest training-free repairs of question-hidden eviction on one model family, with per-sub-task residuals | result; candidate for an early workshop paper (owner decision, §1) |
| C3 (fork A) | **Withdrawn as specified** (M14). A successor only if it beats LU-KV + EA under both budget modes | withdrawn |
| C4 (fork B) | Neuron-mediated path in output-aware scoring | optional, deferred; not in Phase 0 (deprioritised) |

C2's score set is defined in §4 (spec §4, §10 R13).

Re-run rule (spec §10.2 R49, §10.3 R54; `configs/gates.yaml` version 2.4.1,
`global_rules.rerun_rule`): a repair after a failed control (the Step 0 positive control, a void
G2 screen, a void G3 pilot, G1b) is a new flagged commit that records the failed run; the deciding
reading is then taken on pool-G items not used in **any** earlier run of that control, from two
hashed reserved slices of half B (`configs/data_pools.yaml` version 1.4.1,
`G_gates_and_design.halves.B_reserve_1` and `B_reserve_2`). At most two repairs per control (lead
proposal, fixed at the pool freeze); when the slices are used up, the last failure stands.

Void rule (spec §10.3 R55; `configs/gates.yaml` `global_rules.void_rule`): a gate whose named null
passes, or whose planted fault is not caught, cannot pass; it is void, and the re-run rule
applies (to pool-G gates; a void pool-P run is reported as void, with no claim and no re-run; G0 follows its own on_fail; erratum E2).

Every branch and what it reports:

| Outcome | What the paper reports | Source |
|---|---|---|
| Trigger holds at the Phase 0 decision meeting | Both axes; the decisive held-out G3 test runs on pool P in Phase 1; NeurIPS 2027 main track | §1; spec §1, §5 |
| Trigger fails | A careful single-family 8B audit at 16k or less (TMLR fits best); ICLR 2028 only if 16k / LongBench and a second model family are added; an ICML 2027 workshop paper from the rival-repair table plus the coverage measurement | §1; S4 App. B |
| No 4k residual above the measured fp16 floor (the stated prior's most likely 4k outcome) | Not a verdict: it triggers the pre-declared move, to 0.9375 removal or to 16k fresh-seed RULER / LooGLE on pool G; LongBench is pool-P reporting only. The move's order is a trigger rule, unset (set by the owner in a flagged commit before the G4-residual pilot runs, Phase 0 week 3); lead proposal: 0.9375 removal, then 16k / LongBench only if still empty, where under R46 the 16k branch reads pool-G 16k items (§1) | spec §2.3b, §10.1 R18, R20, §10.2 R46; `configs/gates.yaml` `G4_residual.pre_declared_move`, `G4_residual.move_order`; `configs/data_pools.yaml` version 1.4.1, `G_gates_and_design.contents` |
| "Rivals suffice" | Declared only after the pre-declared move, and only if at least one task family has reachable n: in every such family the 95% CI upper bound of the best-rival residual must be ≤ the noise floor plus the trigger margin, at 4k **and** after the move, read on half B of pool G outside the reserved slices, with b* selected on half A. Families without reachable n are reported as inconclusive; if no family has reachable n, the verdict is "inconclusive", never "rivals suffice". Worded conditionally on which model and data built LU-KV's shipped curves (unknown; the owner asks the authors) | spec §8, §10.1 R18, §10.2 R43 (amends R18), §10.3 R56; `configs/gates.yaml` `G4_residual.rivals_suffice_rule`, `G4_residual.best_rival_halves` |
| Axis 1: (b) "needs the question" vs (c) "missed for other reasons" | QA cells only: read from the contrasts of the QA 2×2, with a margin that is unset (set by the owner in a flagged commit before pool P opens). Non-QA cells report "recovered by the search" vs "not recovered by the search" | spec §2.3b, §10 R11, §10.1 R33; `configs/gates.yaml` `G4_residual.step0.split_b_vs_c` |
| Step 0: damage not recovered by the search | A lower bound on recoverability (possibly budget-limited), never "unrecoverable" | spec §2.3b |
| Step 0's positive control fails (the search recovers less than LU-KV + EA's keep-set at the same budget) | The search is broken; it is fixed before Axis 2, under the re-run rule above | spec §2.3b, §10.2 R49, §10.3 R54; `configs/gates.yaml` `G4_residual.on_fail.step0_positive_control`, `global_rules.rerun_rule` |
| G1b (oracle ≡ harness) fails | B3 may not label anything until the oracle is fixed, under the re-run rule above; until then C2's "oracle certified equal to the harness" cannot be claimed | spec §10.2 R49, §10.3 R54; `configs/gates.yaml` `G1b_oracle_equals_harness.on_fail`, `global_rules.rerun_rule` |
| G2 (coverage screen) fails, with its positive control (community 180900) passing and its nulls failing | "Drop community, keep neurons": the unclustered neuron arm stays primary; "community" leaves the title and abstract; the failed screen is a reportable finding | spec §2.4b, §10.1 R25 |
| G2 screen void (its positive control fails, or a null does not fail, whatever the coverage) | Not reported as a finding, and not a pass; the instrument is fixed, under the re-run rule above | spec §10.1 R25, §10.2 R49, §10.3 R54, R55; `configs/gates.yaml` `G2_coverage.void_rule`, `G2_coverage.pass_requires`, `global_rules.void_rule`, `global_rules.rerun_rule` |
| G3b (relay share) | Claims about read paths at the answer only where the lower 95% bound of φ_dir/D_both ≥ 0.5; where φ_rel/D_both ≥ 0.2 the analysis also runs at Q positions; a misclassified validation circuit voids G3b (no answer-read-path claims until fixed) | spec §2.3; `configs/gates.yaml` `G3b_relay.rule`, `G3b_relay.on_fail` |
| G3 pilot: an organism or planted case misclassified | Axis 2 void: Axis 1 only, or fix and re-run the pilot under the re-run rule above. The organisms are classified with δ, the recovery floor, the r*-selection rule and the band-placement rule fixed before the pilot runs; the primary band is declared with the band-placement rule (§4) | spec §3.2, §10.2 R41, R49, §10.3 R53, R54; `configs/gates.yaml` `G3_mediation.phase0_pilot.decision_values_signed_before`, `G3_mediation.phase1_decisive.decision.primary_band`, `global_rules.rerun_rule` |
| G3 pilot: n_max unreachable | Axis 2 descriptive only; trigger condition 3 fails | spec §3.2 |
| G3 decisive test (Phase 1, pool P) | "Neurons beyond heads and beyond PLS", "heads suffice", "diffuse", or "inconclusive", mutually exclusive: "neurons beyond heads and beyond PLS" also needs the point estimate of Rec(b) − Rec(a) ≥ δ and the 95% CI lower bound of Rec(b) ≥ the recovery floor; "diffuse" needs every arm's 95% CI upper bound below the recovery floor, and the all-neurons-in-band ceiling clears the floor (95% CI lower bound; otherwise inconclusive: not recovered in these bands; erratum E3). The headline verdict is read in the primary band, unset (set by the owner in a flagged commit before the G3 pilot runs, Phase 0 week 4, declared with the band-placement rule); other bands are secondary. Pool P is analysed once, at the pre-declared n, with no interim looks, and no data are added on P; adding data up to n_max applies only to gates on pool G (lead proposal: at most two looks, the initial n and n_max, Bonferroni over looks, α/2 each); the venue-trigger items get one look, at the signed n. On P, "inconclusive" means no claim in either direction, results reported descriptively, as declared in advance | spec §2.4 (its "add data up to n_max" clause is superseded by §10.1 R22 and §10.2 R39), §10 R3, §10.1 R22, §10.2 R39, §10.3 R53, R57; `configs/gates.yaml` `global_rules.pool_P_single_look`, `global_rules.look_schedule`, `global_rules.inconclusive_in_G3_mediation`, `G3_mediation.phase1_decisive.decision` (`exclusivity`, `primary_band`, `inconclusive`) |
| `G3_concentration_secondary` fails | No community-level claim | `configs/gates.yaml` `G3_concentration_secondary.on_fail` |

- **Novelty wording** (`paper/review/S5_CHANGE_SPEC.md` §1). C1a (context-reading neuron communities
  linked across positions to heads and cache entries) and C1b_i (exact value-side and query-side
  attributions at raw-neuron level) are cited, not claimed (definitions from
  `paper/review/S1_LITERATURE_REPORT.md` §3). The one distinctive element is a restoration-based
  decomposition of KV-eviction damage over neuron units vs heads vs same-space subspaces — "not
  found within reach (moderate confidence); four close OpenReview papers and Afterglow's full text
  unread". No "first": a priority sentence takes only the form "Searches of X found no earlier
  statement; Y could not be opened" (`paper/review/S1_LITERATURE_REPORT.md` §5), and it waits for the
  five full texts (§3).
- Withdrawn (2026-11-21): the method-paper framing, because fork A is withdrawn as specified —
  `paper/review/S2_REFEREE_REPORT.md` M14 (an in-project AI reading, not peer review).
  Idea: a mechanistically derived score that beats same-setting baselines, with causal analysis
  explaining why. Fork B (C4) stays optional, deferred; not in Phase 0.
  Full text in git history before this commit.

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
(none announced). OpenReview pages were blocked for the agent that surveyed venues for this file,
so ICLR 2027 submissions on this topic were not surveyed in detail — a novelty risk recorded in
`NOVELTY_AUDIT.md`; the five full texts listed in §3 are still unread.

Blocked sources (the one list every plan file uses, spec §10.1 R35; agent-reported; a blocked
source is not evidence of absence, `paper/review/S1_LITERATURE_REPORT.md` §6): OpenReview note endpoints
(403) for t8K5QVa4lU, IhsolEaSIb, eAMLpW74rV, mzHYHjcJev and Afterglow w2RJU9nP89 (full texts
unread); Google Scholar (403); DBLP (bot check); Semantic Scholar (429 on most calls); one arXiv
export-API batch.

NeurIPS 2027 dates were not verified: they are not announced, and "about early May 2027" is an
estimate from the 2026 cycle. The NeurIPS main-track acceptance rate was not verified either, so
the odds in §1 are judgement, not data (`paper/review/S4_COUNCIL_REPORT.md` App. B and App. D, an
in-project AI reading, not peer review).
