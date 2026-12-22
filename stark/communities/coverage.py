"""G2 coverage screen machinery (S5 §2.4b; configs/gates.yaml G2_coverage). Builds and measures; does NOT decide G2.

Per item (pool-G row: context, question, answer_prefix, answer, task; prompt = the harness / g1.py chat strings):
  1. clean full-cache greedy answer (as stark/oracle/g1.py), teacher-forced;
  2. locate the FIRST CONTENT TOKEN of the gold answer inside the clean answer (preamble skipped): rule
     'earliest_gold_first_alnum' = the earliest case-insensitive occurrence of any gold string in the decoded clean
     answer; the token whose character span holds that occurrence's first alphanumeric character. No occurrence ->
     the item is excluded ('gold_not_in_clean_answer'), not counted as uncovered;
  3. the predicting position is the token BEFORE it (its logits predict the content token);
  4. context necessity: KL(clean || context span masked out of attention) at that position, >= ctx_kl_min (required);
  5. the three tests (tests.py) for every unit (communities + nulls) with a required donor rule and hub list;
  6. raw KLs stored; certification, summaries and the verdict are separate steps with required thresholds.

Unset by the owner (all REQUIRED arguments here, never defaulted): KL thresholds (Instruct recalibration), donor rule,
hub list for the Instruct id, context-necessity threshold, which necessity variant, sub-span pre-filter, coverage floor,
primary statistic, null-failure criterion, positive-control pass rule, damage labels.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from stark.communities import release as rel
from stark.communities.tests import ActivationDonor, PositionReplay, ZeroDonor, certify, run_unit_tests

USER = "<|start_header_id|>user<|end_header_id|>\n\n"                      # = stark/oracle/g1.py
ASSIST = "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
CONTENT_RULES = ("earliest_gold_first_alnum",)


# ---------------------------------------------------------------------------------------------------------------------
# 1-4: locate the predicting position
def build_prompt(tok, context: str, question: str, answer_prefix: str):
    """Token ids exactly as g1.py builds them, plus the token span of `context` (for the context-necessity mask)."""
    enc = tok(USER + context, return_offsets_mapping=True)
    ctx_ids = enc["input_ids"]
    span = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if s >= len(USER) and e > s]
    q_ids = tok(question + ASSIST + answer_prefix, add_special_tokens=False)["input_ids"]
    return ctx_ids, q_ids, (span[0], span[-1] + 1) if span else None


def token_char_spans(tok, ids: list[int]) -> tuple[str, list[tuple[int, int]]]:
    """Decoded text and each token's character span in it (by incremental decoding)."""
    spans, prev = [], 0
    for i in range(len(ids)):
        t = tok.decode(ids[:i + 1], skip_special_tokens=False)
        spans.append((prev, len(t))); prev = len(t)
    return tok.decode(ids, skip_special_tokens=False), spans


def locate_content_token(tok, ans_ids: list[int], golds: list[str], rule: str):
    if rule not in CONTENT_RULES:
        raise ValueError(f"content rule {rule!r} not in {CONTENT_RULES}")
    text, spans = token_char_spans(tok, ans_ids)
    low, best = text.lower(), None
    for g in golds:
        g = str(g).strip()
        if not g:
            continue
        k = low.find(g.lower())
        if k >= 0 and (best is None or k < best[0]):
            best = (k, g)
    if best is None:
        return None
    k, g = best
    c = k + next((i for i, ch in enumerate(g) if ch.isalnum()), 0)
    for j, (s, e) in enumerate(spans):
        if s <= c < e:
            return {"ans_index": j, "gold": g, "char": c, "preamble": text[:k]}
    return None


@torch.no_grad()
def greedy_answer(model, tok, ids: list[int], max_new_tokens: int) -> list[int]:
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    x = torch.tensor([ids], device=next(model.parameters()).device)
    gen = model.generate(x, max_new_tokens=int(max_new_tokens), do_sample=False, pad_token_id=eot,
                         attention_mask=torch.ones_like(x))
    ans = gen[0, len(ids):].tolist()
    return ans[: ans.index(eot) + 1] if eot in ans else ans


@torch.no_grad()
def context_kl(model, full_ids: list[int], pos: int, ctx_span) -> float:
    """KL(clean || context masked) for the logits at `pos`: the context token span is removed from every attention
    (2D attention mask holes; positions unchanged)."""
    dev = next(model.parameters()).device
    ids = torch.tensor([full_ids[:pos + 1]], device=dev)
    clean = model(input_ids=ids).logits[0, -1].float()
    am = torch.ones_like(ids); am[0, ctx_span[0]:ctx_span[1]] = 0
    masked = model(input_ids=ids, attention_mask=am).logits[0, -1].float()
    lp0, lp1 = torch.log_softmax(clean, -1), torch.log_softmax(masked, -1)
    return float((lp0.exp() * (lp0 - lp1)).sum())


def locate(model, tok, item: dict, *, content_rule: str, ctx_kl_min: float) -> dict:
    """Stage 1 for one item. Returns a record with status in {ok, gold_not_in_clean_answer, not_context_necessary,
    no_context_span}; 'ok' records carry full_ids and pos."""
    if ctx_kl_min is None:
        raise ValueError("ctx_kl_min is required (context-necessity criterion; unset by the owner)")
    t0 = time.time()
    ctx_ids, q_ids, span = build_prompt(tok, item["context"], item["question"], item["answer_prefix"])
    prompt = ctx_ids + q_ids
    ans = greedy_answer(model, tok, prompt, item["max_new_tokens"])
    golds = list(item["answer"]) if not isinstance(item["answer"], str) else [item["answer"]]
    rec = {"item_id": item["item_id"], "task": item.get("task"), "n_prompt": len(prompt), "n_ans": len(ans),
           "clean_answer": tok.decode(ans), "golds": [str(g) for g in golds], "content_rule": content_rule,
           "ctx_kl_min": ctx_kl_min}
    if span is None:
        rec["status"] = "no_context_span"; return rec
    hit = locate_content_token(tok, ans, golds, content_rule)
    if hit is None:
        rec.update(status="gold_not_in_clean_answer", t_locate=time.time() - t0); return rec
    full = prompt + ans
    pos = len(prompt) + hit["ans_index"] - 1
    rec.update(hit, pos=pos, content_token=tok.decode([full[pos + 1]]), ctx_span=list(span))
    rec["ctx_kl"] = context_kl(model, full, pos, span)
    rec["status"] = "ok" if rec["ctx_kl"] >= ctx_kl_min else "not_context_necessary"
    rec["full_ids"] = full
    rec["t_locate"] = time.time() - t0
    return rec


# ---------------------------------------------------------------------------------------------------------------------
# donor rules (which prompt donates resample-ablation values). The rule is unset for G2: callers must choose.
def make_donor_rule(kind: str, seed: int | None = None):
    """'zero'              : zero ablation (the source).
    'resample_other_item': donor = predicting-row activations of another located item, chosen by a seeded random
                           derangement over the located items (a different context). Returns fn(i, located, cache)."""
    if kind == "zero":
        return lambda i, located, model: ZeroDonor()
    if kind == "resample_other_item":
        if seed is None:
            raise ValueError("resample_other_item needs a seed")

        def rule(i, located, model, _cache={}):
            ok = [k for k, r in enumerate(located) if r["status"] == "ok"]
            if len(ok) < 2:
                raise ValueError("resample donor needs >= 2 located items")
            rng = np.random.default_rng([seed, len(ok)])
            perm = list(ok)
            while True:                                         # derangement
                rng.shuffle(perm)
                if all(a != b for a, b in zip(ok, perm)):
                    break
            j = dict(zip(ok, perm))[i]
            if j not in _cache:
                r = located[j]
                _cache[j] = PositionReplay(model, torch.tensor(r["full_ids"]), r["pos"]).clean_acts
            return ActivationDonor(_cache[j], donor_id=str(located[j]["item_id"]))
        return rule
    raise ValueError(kind)


# ---------------------------------------------------------------------------------------------------------------------
def build_units(R: rel.Release, *, community_ids, nulls: dict, hubs: dict) -> list:
    """nulls: {'matched_random': [seeds], 'shuffled': [seeds]} (empty dict = no nulls). Matched-random draws exclude the
    hubs and the unit's own members."""
    comms = R.units(community_ids)
    units = list(comms)
    ex = {(int(l), int(i)) for l, i in hubs.items()}
    for s in nulls.get("matched_random", []):
        units += [rel.matched_random(u, s, exclude=ex) for u in comms]
    for s in nulls.get("shuffled", []):
        units += rel.shuffled_dictionary(R.units(R.ids()), s) if community_ids is None else \
            [u for u in rel.shuffled_dictionary(R.units(R.ids()), s) if u.source_id in set(community_ids)]
    return units


def screen_item(model, located_rec: dict, units: list, *, donor, hubs: dict, subspan_if_whole_nec_ge, max_span_layers,
                chunk: int = 512, validate_rows: int = 0) -> tuple[list, dict]:
    t0 = time.time()
    rp = PositionReplay(model, torch.tensor(located_rec["full_ids"]), located_rec["pos"])
    t1 = time.time()
    recs = run_unit_tests(rp, units, donor=donor, hubs=hubs, subspan_if_whole_nec_ge=subspan_if_whole_nec_ge,
                          max_span_layers=max_span_layers, chunk=chunk)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t2 = time.time()
    tim = {"t_prefill": t1 - t0, "t_tests": t2 - t1, "n_rows": len(recs), "clean_top1_token_id": int(rp.clean_logits.argmax()),
           "content_token_id": int(located_rec["full_ids"][located_rec["pos"] + 1]), "donor": donor.name,
           "donor_id": getattr(donor, "donor_id", "")}
    tim["clean_top1_is_content"] = tim["clean_top1_token_id"] == tim["content_token_id"]
    if validate_rows:                     # replay vs naive full forward (+ down_proj hook) on the top whole-nec units
        from stark.communities.tests import naive_kl, whole_necessity_row
        whole = sorted((r for r in recs if r["test"] == "nec_whole"), key=lambda r: -r["kl"])[:validate_rows]
        byid = {u.id: u for u in units}
        ids = torch.tensor(located_rec["full_ids"])
        tim["validate"] = [(r["unit"], r["kl"], naive_kl(model, ids, located_rec["pos"], whole_necessity_row(byid[r["unit"]]),
                                                         hubs, donor)[0]) for r in whole]
        full = model(input_ids=ids[None, :located_rec["pos"] + 1].to(rp.dev)).logits[0, -1].float()
        lf, lr = torch.log_softmax(full, -1), torch.log_softmax(rp.clean_logits.float(), -1)
        tim["clean_replay_vs_full_kl"] = float((lf.exp() * (lf - lr)).sum())
    for r in recs:
        r["item_id"] = located_rec["item_id"]
    return recs, tim


# ---------------------------------------------------------------------------------------------------------------------
# summaries (no verdict)
def wilson(k: int, n: int, z: float = 1.959964) -> tuple:
    if n == 0:
        return (float("nan"),) * 3
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def summarize(cert_by_item: dict, unit_meta: dict, *, damaged: dict | None) -> dict:
    """cert_by_item: {item_id: certify(...) output}; unit_meta: {unit_id: (kind, cls, null_seed_key)}.
    Coverage of a 'dictionary' (kind + seed key) on an item = at least one of its units certified there.
    Reports overall, by Goodfire class, and among damaged items (only if `damaged` labels are given)."""
    dicts = sorted({m[2] for m in unit_meta.values()})
    classes = sorted({m[1] for m in unit_meta.values() if m[1]})
    items = sorted(cert_by_item)
    out = {"n_items": len(items), "dictionaries": {}}
    for dk in dicts:
        cov = {i: any(c["certified"] for u, c in cert_by_item[i].items() if unit_meta[u][2] == dk) for i in items}
        byc = {}
        for cl in classes:
            k = sum(any(c["certified"] for u, c in cert_by_item[i].items() if unit_meta[u][2] == dk and unit_meta[u][1] == cl)
                    for i in items)
            byc[cl] = dict(zip(("share", "ci_lo", "ci_hi"), wilson(k, len(items))), k=k)
        d = {"overall": dict(zip(("share", "ci_lo", "ci_hi"), wilson(sum(cov.values()), len(items))), k=sum(cov.values())),
             "by_class": byc}
        if damaged is not None:
            dm = [i for i in items if damaged.get(i)]
            d["damaged"] = dict(zip(("share", "ci_lo", "ci_hi"), wilson(sum(cov[i] for i in dm), len(dm))),
                                k=sum(cov[i] for i in dm), n=len(dm))
        else:
            d["damaged"] = "not computed: no damage labels supplied"
        out["dictionaries"][dk] = d
    return out


# ---------------------------------------------------------------------------------------------------------------------
# verdict: refuses while anything is unset
def g2_verdict(summary: dict, *, coverage_floor, primary_statistic, null_failure_criterion, control_passed,
               gates_yaml: str | Path):
    """Pass / fail / void per gates.yaml G2_coverage.pass_requires. Every argument is required, and the gates file must
    carry the same signed values (the harness refuses to evaluate a gate with an unset value)."""
    import yaml
    g = yaml.safe_load(Path(gates_yaml).read_text())["gates"]["G2_coverage"]
    signed = {"coverage_floor": g["pass"].get("coverage_floor"), "primary_statistic": g["pass"].get("primary_statistic"),
              "null_failure_criterion": g.get("null_failure_criterion")}
    for k, v in signed.items():
        if v is None or str(v).strip().lower() == "unset":
            raise RuntimeError(f"G2_coverage.{k} is unset in {gates_yaml}: no G2 verdict can be emitted")
    for k, v in (("coverage_floor", coverage_floor), ("primary_statistic", primary_statistic),
                 ("null_failure_criterion", null_failure_criterion), ("control_passed", control_passed)):
        if v is None:
            raise RuntimeError(f"{k} is required for a G2 verdict")
    if float(coverage_floor) != float(signed["coverage_floor"]) or primary_statistic != signed["primary_statistic"]:
        raise RuntimeError("verdict arguments differ from the signed gates.yaml values")
    if not callable(null_failure_criterion):
        raise TypeError("null_failure_criterion must be a callable(null_dictionary_summary) -> bool (True = null failed)")
    dicts = summary["dictionaries"]
    nulls = {k: v for k, v in dicts.items() if k != "community"}
    for kind in ("null_shuffled", "null_matched_random"):            # gates.yaml names both nulls
        if not any(k.startswith(kind + ":") for k in nulls):
            raise RuntimeError(f"summary lacks a {kind} dictionary; G2 needs both named nulls")
    nulls_failed = all(bool(null_failure_criterion(v)) for v in nulls.values())
    stat = dicts["community"]
    for key in primary_statistic.split("."):
        stat = stat[key]
    clears = stat["ci_lo"] >= float(coverage_floor)              # '>=' criterion -> 95% CI lower bound (global rule)
    if not control_passed or not nulls_failed:
        return {"verdict": "void", "control_passed": bool(control_passed), "nulls_failed": nulls_failed}
    return {"verdict": "pass" if clears else "fail", "primary": stat, "floor": float(coverage_floor)}


# ---------------------------------------------------------------------------------------------------------------------
# positive control: planted title-term copies in chat format at increasing distance
_SYL = ["var", "nol", "teb", "qui", "dras", "mel", "zor", "fen", "lup", "krat", "vosh", "bri", "tand", "gol", "ster",
        "wix", "pran", "dul", "hom", "jev"]
_FILLER = ["The committee met on a Tuesday to review the annual budget.", "Several members raised questions about the schedule.",
           "Rainfall in the region was close to the long-term average.", "The report was circulated to all departments.",
           "Attendance at the spring workshop exceeded expectations.", "A short break followed the second session.",
           "The minutes were approved without amendment.", "New equipment arrived at the warehouse last month.",
           "Staff were reminded to submit their forms on time.", "The library extended its opening hours for the term.",
           "Traffic on the main road was diverted during repairs.", "The orchestra rehearsed twice before the concert.",
           "Several proposals were deferred to the next meeting.", "Visitors were asked to sign in at the front desk.",
           "The garden was replanted after the winter frost.", "A new timetable will take effect in the autumn."]
TEMPLATES = {
    # document in the user turn: title line, filler, question; the assistant prefix ends right before the title term
    "title_qa_chat": dict(head="Title: {term}\n\n", q="\n\nQuestion: What is the title of the document above?",
                          prefix=" Answer: The title of the document is"),
    # EXPLORATORY variant (added after title_qa_chat showed L23-27 layer necessity ~0 on Instruct, smoke 2c): the copy
    # is a mid-sentence continuation of document-like text in the assistant turn, no quotes. Outcome (2026-11-22, 9 items):
    # Instruct never produced the term -> all excluded (gold_not_in_clean_answer). Not usable as is.
    "title_midsentence_chat": dict(head="Title: {term}\n\n", q="\n\nWrite one more sentence that continues the document above.",
                                   prefix=" The committee then turned again to the question of the"),
}


def nonce_terms(n: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    out = set()
    while len(out) < n:
        w = "".join(rng.choice(_SYL, size=3)).capitalize() + " " + "".join(rng.choice(_SYL, size=2)).capitalize()
        out.add(w)
    return sorted(out)


def planted_title_items(tok, *, terms: list[str], distances: list[int], template: str, seed: int) -> list[dict]:
    """One item per (term, distance). distance = filler tokens between the title line and the question (the copy
    distance to the predicting position is recorded after tokenization as `dist_tokens`)."""
    T = TEMPLATES[template]
    rng = np.random.default_rng(seed)
    items = []
    for d in distances:
        for t in terms:
            sents, n = [], 0
            while n < d:
                s = _FILLER[int(rng.integers(len(_FILLER)))]
                sents.append(s); n += len(tok(" " + s, add_special_tokens=False)["input_ids"])
            ctx = T["head"].format(term=t) + " ".join(sents)
            items.append({"item_id": f"pc:{template}:{d}:{t}", "context": ctx, "question": T["q"],
                          "answer_prefix": T["prefix"], "answer": [t], "task": f"planted_d{d}", "max_new_tokens": 12,
                          "distance": d})
    return items


# ---------------------------------------------------------------------------------------------------------------------
def run_screen(a):
    """CLI driver: locate + screen items; writes <out>/located.jsonl, <out>/kl/<item>.jsonl, <out>/timing.jsonl."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import pandas as pd
    out = Path(a.out); (out / "kl").mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
    model.requires_grad_(False)
    model_id = a.model_id or a.model
    reg = {rel.RELEASE_MODEL: rel.BASE_HUBS}
    if a.reuse_base_hubs_for:
        reg[a.reuse_base_hubs_for] = rel.HubList(a.reuse_base_hubs_for, dict(rel.SOURCE_HUBS_BASE),
                                                  "base-model released hubs REUSED (explicit flag; owner decision pending)")
    hubs = rel.hubs_for_model(model_id, reg).hubs
    R = rel.Release(a.release)
    ids = None if a.communities == "all" else a.communities.split(",")
    nulls = json.loads(a.nulls)
    units = build_units(R, community_ids=ids, nulls=nulls, hubs=hubs)
    if a.items == "positive_control":
        items = planted_title_items(tok, terms=nonce_terms(a.n, a.seed), distances=[int(x) for x in a.distances.split(",")],
                                    template=a.template, seed=a.seed)
    else:
        df = pd.read_parquet(a.items)
        df = df.sample(n=min(a.n, len(df)), random_state=a.seed) if a.n else df
        items = [dict(r, item_id=str(r.get("ctx_hash", k)), answer=list(r["answer"])) for k, r in df.iterrows()]
    if len({it["item_id"] for it in items}) != len(items):
        raise ValueError("item ids are not unique (KL files would be overwritten)")
    donor_rule = make_donor_rule(a.donor, a.donor_seed)
    meta = {"model": a.model, "model_id": model_id, "hubs": hubs, "donor": a.donor, "ctx_kl_min": a.ctx_kl_min,
            "subspan_if_whole_nec_ge": a.subspan_if_whole_nec_ge, "max_span_layers": a.max_span_layers,
            "content_rule": a.content_rule, "nulls": nulls, "n_units": len(units), "release": rel.RELEASE_TAG,
            "items": a.items, "seed": a.seed}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    located = []
    with open(out / "located.jsonl", "w") as f:
        for it in items:
            r = locate(model, tok, it, content_rule=a.content_rule, ctx_kl_min=a.ctx_kl_min)
            r["distance"] = it.get("distance")
            if r.get("pos") is not None and it.get("distance") is not None:
                r["dist_tokens"] = r["pos"] - r["ctx_span"][0]      # document start (title line) -> predicting position
            located.append(r)
            f.write(json.dumps({k: v for k, v in r.items() if k != "full_ids"}) + "\n"); f.flush()
            print(f"located {r['item_id']}: {r['status']} pos={r.get('pos')} tok={r.get('content_token')!r} "
                  f"ctx_kl={r.get('ctx_kl', float('nan')):.3f} t={r.get('t_locate', 0):.1f}s", flush=True)
    with open(out / "timing.jsonl", "w") as ft:
        for i, r in enumerate(located):
            if r["status"] != "ok":
                continue
            donor = donor_rule(i, located, model)
            recs, tim = screen_item(model, r, units, donor=donor, hubs=hubs, subspan_if_whole_nec_ge=a.subspan_if_whole_nec_ge,
                                    max_span_layers=a.max_span_layers, chunk=a.chunk, validate_rows=a.validate_rows)
            safe = r["item_id"].replace("/", "_").replace(":", "_").replace(" ", "_")
            with gzip.open(out / "kl" / f"{safe}.jsonl.gz", "wt") as fk:
                for x in recs:
                    fk.write(json.dumps(x) + "\n")
            tim.update(item_id=r["item_id"], t_locate=r["t_locate"], n_units=len(units))
            ft.write(json.dumps(tim) + "\n"); ft.flush()
            print(f"screened {r['item_id']}: rows={tim['n_rows']} prefill={tim['t_prefill']:.1f}s tests={tim['t_tests']:.1f}s "
                  f"top1_is_content={tim['clean_top1_is_content']} validate={tim.get('validate')} "
                  f"replay_vs_full={tim.get('clean_replay_vs_full_kl')}", flush=True)


def load_kl(out: str | Path) -> dict:
    by = {}
    for f in sorted((Path(out) / "kl").glob("*.jsonl*")):
        for line in (gzip.open(f, "rt") if f.suffix == ".gz" else open(f)):
            r = json.loads(line); by.setdefault(r["item_id"], []).append(r)
    return by


def dictionary_key(r: dict) -> str:
    """community | null_matched_random:<seed> | null_shuffled:<seed> (seed parsed from the unit id prefix)."""
    if r["kind"] == "community":
        return "community"
    return f"{r['kind']}:{r['unit'].split(':')[0].lstrip('rndshuf')}"


def run_certify(a):
    """Apply EXPLICIT thresholds to a screen dir -> <out>/certified_<tag>.json (per item, per unit) and
    summary_<tag>.json (coverage by dictionary, overall / by class / damaged). No verdict."""
    sm = json.loads((Path(a.screen) / "meta.json").read_text())
    gate = sm.get("subspan_if_whole_nec_ge")
    if gate is not None and a.tau_nec < gate:
        raise RuntimeError(f"tau_nec={a.tau_nec} < the screen's sub-span pre-filter {gate}: units with whole necessity in "
                           f"[{a.tau_nec}, {gate}) have no sub-span rows and would count as uncertified. Re-screen.")
    by = load_kl(a.screen)
    th = dict(tau_nec=a.tau_nec, tau_suff=a.tau_suff, tau_layer=a.tau_layer)
    cert, meta = {}, {}
    for item, recs in by.items():
        cert[item] = certify(recs, **th, necessity=a.necessity)
        for r in recs:
            meta[r["unit"]] = (r["kind"], r["cls"], dictionary_key(r))
    damaged = json.load(open(a.damage_labels)) if a.damage_labels else None
    s = summarize(cert, meta, damaged=damaged)
    s["thresholds"] = th; s["necessity"] = a.necessity; s["tag"] = a.tag
    loc = {}
    for line in open(Path(a.screen) / "located.jsonl"):
        r = json.loads(line); loc[r["item_id"]] = r
    s["located_status"] = {k: sum(1 for r in loc.values() if r["status"] == k) for k in {r["status"] for r in loc.values()}}
    if any(r.get("distance") is not None for r in loc.values()):           # positive control: by distance and dictionary
        tab = {}
        for item, c in cert.items():
            d = loc[item]["distance"]
            for uid, x in c.items():
                t = tab.setdefault(str(d), {}).setdefault(meta[uid][2], [0, 0]); t[0] += int(x["certified"]); t[1] += 1
        s["control_by_distance"] = tab
    (Path(a.screen) / f"certified_{a.tag}.json").write_text(json.dumps(cert, default=str))
    (Path(a.screen) / f"summary_{a.tag}.json").write_text(json.dumps(s, indent=1, default=str))
    print(json.dumps({k: s[k] for k in ("n_items", "located_status", "thresholds", "necessity")}, default=str))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("certify")
    c.add_argument("--screen", required=True); c.add_argument("--tag", required=True)
    c.add_argument("--tau-nec", type=float, required=True); c.add_argument("--tau-suff", type=float, required=True)
    c.add_argument("--tau-layer", type=float, required=True)
    c.add_argument("--necessity", required=True, choices=["source_span_local", "source_whole"])
    c.add_argument("--damage-labels", default=None, help="JSON {item_id: bool}; without it no damaged-share is computed")
    s = sub.add_parser("screen")
    s.add_argument("--model", required=True); s.add_argument("--model-id", default=None, help="id the hub list is keyed by")
    s.add_argument("--release", required=True); s.add_argument("--communities", required=True, help="'all' or ids")
    s.add_argument("--items", required=True, help="pool parquet, or 'positive_control'")
    s.add_argument("--n", type=int, required=True); s.add_argument("--seed", type=int, required=True)
    s.add_argument("--distances", default=None); s.add_argument("--template", default=None)
    s.add_argument("--nulls", required=True, help='JSON, e.g. {"matched_random":[0,1,2],"shuffled":[0]} or {}')
    s.add_argument("--donor", required=True, choices=["zero", "resample_other_item"]); s.add_argument("--donor-seed", type=int)
    s.add_argument("--ctx-kl-min", type=float, required=True)
    s.add_argument("--subspan-if-whole-nec-ge", type=float, required=True,
                   help="sub-span rows only for units whose whole necessity >= this (source: 0.7); -1 = all units")
    s.add_argument("--max-span-layers", type=int, required=True)
    s.add_argument("--content-rule", required=True, choices=CONTENT_RULES)
    s.add_argument("--reuse-base-hubs-for", default=None, help="model id to register the BASE hubs for (explicit)")
    s.add_argument("--chunk", type=int, default=512, help="rows per batched replay (memory / speed only)")
    s.add_argument("--validate-rows", type=int, default=0, help="per item: replay-vs-naive check on the top-k whole-nec units")
    s.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "certify":
        return run_certify(a)
    if a.subspan_if_whole_nec_ge is not None and a.subspan_if_whole_nec_ge < 0:
        a.subspan_if_whole_nec_ge = None
    run_screen(a)


if __name__ == "__main__":
    main()
