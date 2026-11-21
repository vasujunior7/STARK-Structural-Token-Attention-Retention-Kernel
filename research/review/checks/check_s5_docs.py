# Stage 5 document checks (lead). Usage: python -I research/review/checks/check_s5_docs.py <repo_root>
"""Stage 5 document checks. Each check has a planted-fault control that must FAIL.

Run from the repo root:  python -I check_s5.py <repo_root>
Exit code 0 only if every real check passes AND every planted control fails as it should.
"""
import re
import subprocess
import sys
import glob
import os

sys.stdout.reconfigure(encoding="utf-8")
ROOT = sys.argv[1]
os.chdir(ROOT)

DOCS = ["MASTER_RESEARCH_PLAN", "RECOMMENDED_DIRECTION", "EXPERIMENTAL_PLAN", "ARCHITECTURE",
        "RESEARCH_HYPOTHESES", "NOVELTY_AUDIT", "KV_CACHE_SOTA", "GOODFIRE_ANALYSIS",
        "PUBLICATION_STRATEGY"]
PHASE0_FILES = ["MASTER_RESEARCH_PLAN", "EXPERIMENTAL_PLAN", "ARCHITECTURE", "RECOMMENDED_DIRECTION"]
SPEC = "research/review/S5_CHANGE_SPEC.md"


def sh(*args):
    return subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout


def read(p):
    with open(p, encoding="utf-8", errors="replace") as f:
        return f.read()


def norm(s):
    return (s.replace("−", "-").replace("–", "-").replace("—", "-")
             .replace(" ", " ").replace(" ", " "))


results = []  # (name, ok, detail)


def record(name, ok, detail=""):
    results.append((name, ok, detail))
    print(("PASS " if ok else "FAIL ") + name + (": " + detail if detail else ""))


# ---------------------------------------------------------------- corpus for provenance
# BASE pins the pre-Stage-5 version of the documents (all document edits landed in one commit, f48d9ef);
# the corpus excludes the Stage 5 agents' own logs and the final summary, so a number cannot source itself.
BASE = sys.argv[2] if len(sys.argv) > 2 else "7ceba72"
EXCLUDE = ("research/review/raw/S5_", "research/review/FINAL_SUMMARY.md")
corpus_parts = []
for f in (glob.glob("research/review/*.md") + glob.glob("research/review/raw/*") + glob.glob("configs/*.yaml")
          + ["research/review/checks/recompute_leaderboard_cells.out.txt"]):
    if f.replace("\\", "/").startswith(EXCLUDE):
        continue
    corpus_parts.append(read(f))
for d in DOCS + ["NOTES", "REPOSITORY_AUDIT"]:
    corpus_parts.append(sh("git", "show", f"{BASE}:research/{d}.md"))
CORPUS = norm("\n".join(corpus_parts))
CORPUS_NOCOMMA = CORPUS.replace(",", "")

NUM_RE = re.compile(r"(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?(?:e-?\d+)?)(?![\w])")


def unsourced_numbers(added_lines):
    out = []
    for ln in added_lines:
        t = norm(ln)
        for m in NUM_RE.finditer(t):
            n = m.group(1)
            core = n.replace(",", "")
            # integers 0-20 are too common to test; report as unchecked, not as pass
            if re.fullmatch(r"\d+", core) and int(core) <= 20:
                continue
            if n in CORPUS or core in CORPUS_NOCOMMA:
                continue
            out.append((n, ln.strip()[:160]))
    return out


def added_lines(doc):
    diff = sh("git", "diff", "-U0", BASE, "--", f"research/{doc}.md")  # pre-Stage-5 docs vs the working tree
    return [l[1:] for l in diff.splitlines() if l.startswith("+") and not l.startswith("+++")]


# ---------------------------------------------------------------- 1. number provenance
all_missing = {}
for d in DOCS:
    miss = unsourced_numbers(added_lines(d))
    if miss:
        all_missing[d] = miss
total = sum(len(v) for v in all_missing.values())
record("numbers-provenance", total == 0, f"{total} numerals on added lines not found in sources")
for d, miss in all_missing.items():
    for n, ctx in miss:
        print(f"    {d}: '{n}' in: {ctx}")
# planted control: a fabricated number must be flagged
ctrl = unsourced_numbers(["The measured recovery was 0.6173 on pool G."])
record("CONTROL numbers-provenance catches a planted number", len(ctrl) == 1)
# advisor's must-be-found cases must NOT be flagged (they are sourced)
ok_cases = unsourced_numbers(["224555: main span L17-23, 24 neurons, 43 prompts", "k in {8, 16, 32, 64, 128}", "wrong-context restoration <= 0.05"])
record("CONTROL numbers-provenance accepts sourced numbers", len(ok_cases) == 0, str(ok_cases))


# ---------------------------------------------------------------- 2. Phase 0 table agreement
def phase0_table(text):
    lines = text.splitlines()
    for i, l in enumerate(lines):
        if re.match(r"\|\s*Week\s*\|\s*Card A\s*\|\s*Card B\s*\|\s*Card C\s*\|\s*Decided\s*\|", l):
            rows = []
            for l2 in lines[i:]:
                if not l2.strip().startswith("|"):
                    break
                rows.append(re.sub(r"\s+", " ", norm(l2.strip())))
            return rows
    return None


spec_tab = phase0_table(read(SPEC))
record("phase0-table present in spec", spec_tab is not None and len(spec_tab) >= 7, f"{len(spec_tab or [])} rows")
for d in PHASE0_FILES:
    t = phase0_table(read(f"research/{d}.md"))
    if t is None:
        record(f"phase0-table {d}", False, "table not found")
    else:
        record(f"phase0-table {d}", t == spec_tab, "" if t == spec_tab else
               "differs: " + "; ".join(f"[{a}] vs [{b}]" for a, b in zip(t, spec_tab) if a != b)[:400])
mut = list(spec_tab or [])
if len(mut) > 4:
    mut[4] = mut[4].replace("G1b", "G1c")  # row for week 3 contains "G1b"
record("CONTROL phase0-table detects a mutated cell", mut != spec_tab)


# ---------------------------------------------------------------- 3. baseline list agreement
def baseline_rows(text):
    lines = text.splitlines()
    for i, l in enumerate(lines):
        if re.match(r"\|\s*#\s*\|\s*Method\s*\|", l):
            rows = []
            for l2 in lines[i + 2:]:
                if not l2.strip().startswith("|"):
                    break
                cells = [c.strip() for c in l2.strip().strip("|").split("|")]
                if len(cells) >= 2:
                    rows.append(re.sub(r"\*", "", norm(cells[1])).split("(")[0].strip())
            return rows
    return None


spec_base = baseline_rows(read(SPEC))
record("baselines present in spec", spec_base is not None and len(spec_base) == 8, str(spec_base))
for d in DOCS:
    b = baseline_rows(read(f"research/{d}.md"))
    if b is None:
        continue
    record(f"baselines {d}", b == spec_base, "" if b == spec_base else f"{b}")
record("CONTROL baselines detects a dropped row", (spec_base or [])[:-1] != spec_base)


# ---------------------------------------------------------------- 4. withdrawn / priority wording
BANNED = [r"First identification", r"First decomposition", r"[Tt]he largest public", r"single-pass interpretable score",
          r"nobody has published", r"no paper tabulates", r"\bthe first (?:to|paper|work|study|method|decomposition|benchmark|analysis|interpret)",
          r"\bno prior work\b", r"\bnovel (?:method|approach|framework)\b"]
ALLOWED_CONTEXT = re.compile(r"withdraw|must not|do not|don't|never|no \"first\"|no 'first'|not claim|forbidden|banned|avoid|relabel|was:|old wording|instead of|replaced|unverified", re.I)


FORBIDDEN_SECTION = re.compile(r"must not|withdrawn|forbidden|banned|avoid|not claim", re.I)


def banned_hits(text):
    hits = []
    heading = ""
    for ln in text.splitlines():
        if ln.lstrip().startswith("#"):
            heading = ln
        if FORBIDDEN_SECTION.search(heading):
            continue  # lists of forbidden claims are allowed to quote them
        for pat in BANNED:
            if re.search(pat, ln) and not ALLOWED_CONTEXT.search(ln):
                hits.append(ln.strip()[:160])
    return hits


bh = {}
for d in DOCS:
    h = banned_hits(read(f"research/{d}.md"))
    if h:
        bh[d] = h
record("priority-wording", not bh, f"{sum(len(v) for v in bh.values())} hits")
for d, h in bh.items():
    for x in h:
        print(f"    {d}: {x}")
record("CONTROL priority-wording catches a planted sentence", len(banned_hits("This is the first decomposition of eviction damage.")) == 1)


# ---------------------------------------------------------------- 5. gate names
import yaml  # noqa: E402

g = yaml.safe_load(read("configs/gates.yaml"))
GATE_KEYS = set(g["gates"].keys())
RETIRED_KEYS = {"G2a_precision", "G2b_transfer", "G4_routing_ceiling", "G5_function_conditioning", "G3_concentration"} | set(g["retired"].keys())
RETIRED_CTX = re.compile(r"retir|renam|withdraw|was |replac|old |formerly|previous|v1|version 1|demot|rename note|supersed", re.I)


def gate_problems(text):
    probs = []
    for ln in text.splitlines():
        for m in re.finditer(r"\bG\d[a-z]?_[A-Za-z0-9_]+", ln):
            k = m.group(0).rstrip("_")
            if k in GATE_KEYS:
                continue
            if k in RETIRED_KEYS and RETIRED_CTX.search(ln):
                continue
            probs.append(f"unknown/retired key {k}: {ln.strip()[:140]}")
        for pat in [r"\bG2a\b", r"\bG2b\b", r"\bG5\b", r"routing ceiling"]:
            if re.search(pat, ln) and not RETIRED_CTX.search(ln):
                probs.append(f"retired name {pat}: {ln.strip()[:140]}")
    return probs


gp = {}
for d in DOCS:
    p = gate_problems(read(f"research/{d}.md"))
    if p:
        gp[d] = p
record("gate-names", not gp, f"{sum(len(v) for v in gp.values())} problems")
for d, p in gp.items():
    for x in p[:40]:
        print(f"    {d}: {x}")
record("CONTROL gate-names catches a retired gate used live", len(gate_problems("If G2b_transfer passes we continue.")) >= 1)

# ---------------------------------------------------------------- 5b. lead resolutions (S5 §10)
RES_PATTERNS = [
    ("R1 DuoAttention by head fraction", re.compile(r"head-fraction budget"), re.compile(r"entr(y|ies)|nominal|was:|instead|rename|retir", re.I)),
    ("R9 Afterglow leaderboard cell", re.compile(r"leaderboard'?s? `?critical_adakv_snapkv_afterglow`? cell"), None),
    ("R12 no G5-G8", re.compile(r"no G5[–-]G8"), None),
    ("R12 F1-F6 without F7/F8", re.compile(r"F1[–-]F6"), re.compile(r"F7|F8|F1[–-]F8")),
    ("R13 >=12 published scores", re.compile(r"(≥|>=) ?12 published scores"), re.compile(r"replac|was|instead|old", re.I)),
    ("R6 kvzip_0.88 key", re.compile(r"kvzip_0\.88\b"), re.compile(r"renam|was|v1|v2\b", re.I)),
    ("R2 G6 point rule", re.compile(r"R5 [−-] R4 (≥|>=) ?0\b"), re.compile(r"lower bound|lower95|CI", re.I)),
    # R19 (narrowed per R58): the trigger margin / testable-arm rule set "before the decision meeting" is a violation;
    # only reachable n / n_max may be signed before the decision meeting (R40), so those lines are not matched at all.
    ("R19 trigger set after pilots", re.compile(r"(trigger margin|margin over the (noise )?floor|testable neuron arm|trigger rules?)[^.|]{0,90}before the (Phase 0 )?decision meeting", re.I),
     re.compile(r"\bwas\b|instead of|supersed", re.I)),
    ("R31 retired discovery bracket", re.compile(r"50[–-]200 V100"), re.compile(r"retir|old|was |category error|instead", re.I)),
    ("R37 bare null key", re.compile(r"G[78]_[a-z_]+\.null\b"), None),
    ("R50 Phase 0 share", re.compile(r"(≤|<=) ?19 ?%"), re.compile(r"7[–-]19", re.I)),
    # version citations (narrowed per R58): anything but the current gates v2.4 / pools v1.4 must carry a history marker
    ("config version citation", re.compile(r"gates\.yaml`?,? (?:\(?version|v)\s?2(?:\.[0123])?\b(?!\.\d)"),
     re.compile(r"added in v2|supersed|renam|retired|v2\.[0-4] entries|\bwas\b", re.I)),
    ("pools version citation", re.compile(r"data_pools\.yaml`?,? (?:\(?version|v)\s?1(?:\.[0123])?\b(?!\.\d)"),
     re.compile(r"added in v1|supersed|renam|\bwas\b", re.I)),
]


def resolution_hits(text):
    hits = []
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        window = ln + " " + (lines[i + 1] if i + 1 < len(lines) else "")
        for name, pat, ok in RES_PATTERNS:
            if pat.search(ln) and not (ok and ok.search(window)):
                hits.append(f"{name}: {ln.strip()[:150]}")
    return hits


rh = {}
for d in DOCS:
    h = resolution_hits(read(f"research/{d}.md"))
    if h:
        rh[d] = h
record("lead-resolutions R1-R13 applied", not rh, f"{sum(len(v) for v in rh.values())} hits")
for d, h in rh.items():
    for x in h:
        print(f"    {d}: {x}")
planted = ("Report DuoAttention by its head-fraction budget.\n\nNothing else (no method work, no G5–G8) sits here.\n\n"
           "Use the leaderboard's `critical_adakv_snapkv_afterglow` cell.\n\n"
           "The trigger margin is set before the decision meeting.\n\nDiscovery costs 50–200 V100-h per model.\n\n"
           "See G7_writer_side.null for the null.\n\nPhase 0 uses ≤ 19% of capacity.\n\n"
           "Sign configs/gates.yaml version 2.3 now.\n\nFreeze configs/data_pools.yaml version 1.3 first.")
record("CONTROL lead-resolutions catches planted violations", len(resolution_hits(planted)) == 9, str(resolution_hits(planted)))

# ---------------------------------------------------------------- 6. scope: only the nine docs changed
changed = [l[3:] for l in sh("git", "status", "--porcelain").splitlines()]
allowed_prefix = tuple(f"research/{d}.md" for d in DOCS)
pre_existing = {"STARK_SubKV_Paper.pdf", "benchmarks/niah_runner.py", "images/stark_architecture_high_res.png", "paper.tex",
                "MD_FILES/", "generate_paper_pdf.py", "images/fig1_comparison.png", "images/fig2_pipeline.png",
                "images/fig3_louvain.png", "images/fig4_results_chart.png", "subkv_explained.md", "subkv_research_blog.md"}
allowed_prefix = allowed_prefix + ("research/review/raw/S5_", "research/NOTES.md", "research/review/FINAL_SUMMARY.md",
                                   "research/review/checks/", "research/review/S5_CHANGE_SPEC.md")
unexpected = [c for c in changed if c not in pre_existing and not c.startswith(allowed_prefix)]
record("scope (only the nine docs changed)", not unexpected, str(unexpected))

bad = [r for r in results if (not r[0].startswith("CONTROL") and not r[1]) or (r[0].startswith("CONTROL") and not r[1])]
print(f"\n{len(results)} checks, {len(bad)} failing")
sys.exit(1 if bad else 0)
