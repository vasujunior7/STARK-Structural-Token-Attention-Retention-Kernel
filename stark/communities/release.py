"""Goodfire neuron-communities release: download, parse, hub lists, null dictionaries.

Release: https://static.goodfire.ai/neuron-communities/2026-11-12-4c7e9dd/ (index.json + communities/<id>.json, served
gzip-encoded). Model of the release: "Llama-3.1-8B" (BASE; index.json field `model`).

Facts checked against the release (2026-11-22, server copy):
  * communities/<id>.json `neurons` holds the WHOLE community (228121: 77 neurons over 17 layers; index.json `n_neurons`
    = 10 is the main span). `main_span.layers` is the certified span.
  * `always_on` (17 neurons) equals neuron_communities/config.py HUBS of the source repo (commit f0fc9db).
  * The shuffled dictionary of the paper (arXiv 2611.23112 v1, App. B; agent-read through a summarising web fetch, not
    checked verbatim: "randomly permute their neuron assignments across communities within each layer ... preserves each
    community's layer set, size, and each neuron's frequency") is NOT
    in the release or the repo; `shuffled_dictionary` below is OUR reconstruction over the 1,941 released communities.

Download on the GPU server only (`python -m stark.communities.release download --out DIR [--ids all|180900,...]`).
Files are stored gzip-compressed as received (`<id>.json.gz`), with a sha256 manifest.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

RELEASE_TAG = "2026-11-12-4c7e9dd"
RELEASE_URL = f"https://static.goodfire.ai/neuron-communities/{RELEASE_TAG}"
RELEASE_MODEL = "meta-llama/Llama-3.1-8B"       # index.json says "Llama-3.1-8B"
N_LAYERS, D_MLP = 32, 14336
POSITIVE_CONTROL_ID = "180900"                  # "Copy the title term from earlier in the document", L23-27, 7 neurons

# Source thresholds (neuron_communities/config.py:49-51). Named so callers can pass them EXPLICITLY; nothing in this
# package uses them implicitly. G2 needs thresholds recalibrated on an Instruct slice of pool G (unset).
SOURCE_THRESHOLDS = {"tau_nec": 0.7, "tau_suff": 0.2, "tau_layer": 0.7}

# Hubs (always-on neurons) as released for the BASE model (= source config.py:41-42 HUBS).
SOURCE_HUBS_BASE = {2: 4786, 3: 6390, 5: 7012, 6: 5866, 7: 6673, 9: 4255, 10: 11570, 11: 11321, 12: 13860, 13: 4208,
                    16: 1241, 18: 7417, 20: 3972, 23: 306, 24: 5326, 27: 8140, 29: 12010}


# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Unit:
    """A neuron set under test: a released community, a null, or a control. neurons = (layer, index) pairs of the
    SwiGLU product entering mlp.down_proj (the source's unit)."""
    id: str
    neurons: tuple                      # ((layer, idx), ...) sorted
    cls: str | None = None              # Goodfire class (index.json `class`); nulls inherit the class of their source
    gamma: int | None = None
    kind: str = "community"             # community | null_matched_random | null_shuffled | control
    source_id: str | None = None        # for nulls: the community they were matched to / derived from
    main_span: tuple | None = None      # released certified span (layers), informational

    @property
    def layers(self) -> list[int]:
        return sorted({l for l, _ in self.neurons})

    def by_layer(self) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        for l, i in self.neurons:
            out.setdefault(l, []).append(i)
        return out


def _unit(cid, neurons, **kw) -> Unit:
    return Unit(id=str(cid), neurons=tuple(sorted((int(l), int(i)) for l, i in neurons)), **kw)


# ---------------------------------------------------------------------------------------------------------------------
# download
def _fetch(url: str, dest: Path, retries: int = 5) -> None:
    """Store the body exactly as served (gzip content-encoding) -> dest (.gz). curl without --compressed keeps it raw."""
    tmp = dest.with_name(dest.name + f".{os.getpid()}.{threading.get_ident()}.part")
    for k in range(retries):
        r = subprocess.run(["curl", "-sfL", "-H", "Accept-Encoding: gzip", "-o", str(tmp), url])
        if r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            raw = tmp.read_bytes()
            if raw[:2] != b"\x1f\x8b":                        # served uncompressed: compress locally
                raw = gzip.compress(raw)
            json.loads(gzip.decompress(raw))                  # must parse
            tmp.write_bytes(raw); os.replace(tmp, dest)
            return
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"download failed: {url}")


def download(out: str | Path, ids: str = "all", workers: int = 8) -> Path:
    out = Path(out); (out / "communities").mkdir(parents=True, exist_ok=True)
    idx = out / "index.json.gz"
    if not idx.exists():
        _fetch(f"{RELEASE_URL}/index.json", idx)
    index = json.loads(gzip.decompress(idx.read_bytes()))
    want = [c["id"] for c in index["communities"]] if ids == "all" else [s.strip() for s in ids.split(",") if s.strip()]
    todo = [cid for cid in want if not (out / "communities" / f"{cid}.json.gz").exists()]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(workers) as ex:
        for k, _ in enumerate(ex.map(lambda c: _fetch(f"{RELEASE_URL}/communities/{c}.json",
                                                      out / "communities" / f"{c}.json.gz"), todo)):
            if (k + 1) % 200 == 0:
                print(f"  {k + 1}/{len(todo)}", flush=True)
    missing = [c for c in want if not (out / "communities" / f"{c}.json.gz").exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} community files missing, e.g. {missing[:5]}")
    man = {"release": RELEASE_URL, "files": {}}
    for f in sorted([idx] + list((out / "communities").glob("*.json.gz"))):
        man["files"][str(f.relative_to(out))] = hashlib.sha256(gzip.decompress(f.read_bytes())).hexdigest()
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# parse
class Release:
    """Read access to a downloaded release dir (index.json.gz, communities/<id>.json.gz). Plain .json also accepted."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.index = self._load(self.root / "index.json")
        if "communities" not in self.index:
            raise ValueError(f"{root}: not a neuron-communities index")
        self.meta = {c["id"]: c for c in self.index["communities"]}

    @staticmethod
    def _load(p: Path):
        gz = p.with_suffix(p.suffix + ".gz")
        if gz.exists():
            return json.loads(gzip.decompress(gz.read_bytes()))
        if p.exists():
            return json.loads(p.read_text())
        raise FileNotFoundError(p)

    @property
    def model(self) -> str:
        return self.index["model"]

    def ids(self) -> list[str]:
        return list(self.meta)

    def classes(self) -> dict[str, str]:
        return {c["id"]: c["name"] for c in self.index["classes"]}

    def raw(self, cid: str) -> dict:
        return self._load(self.root / "communities" / f"{cid}.json")

    def unit(self, cid: str) -> Unit:
        d = self.raw(str(cid))
        return _unit(d["id"], [(n["layer"], n["idx"]) for n in d["neurons"]], cls=d.get("class"), gamma=d.get("gamma"),
                     kind="community", main_span=tuple(d["main_span"]["layers"]) if d.get("main_span") else None)

    def units(self, ids=None) -> list[Unit]:
        return [self.unit(c) for c in (ids if ids is not None else self.ids())]

    def released_hubs(self, cid: str | None = None) -> dict[int, int]:
        d = self.raw(cid or POSITIVE_CONTROL_ID)
        return {int(a["layer"]): int(a["idx"]) for a in d["always_on"]}

    def example_prompts(self, cid: str) -> list[dict]:
        """Released prompts of a community, decoded from the compact-v2 format. `cut` True = text truncated by the
        release (the source used the full document prefix); n / s / l = released necessity / sufficiency / layer-
        necessity KL (span not stated in the file; main span assumed); top3 lists are (token string, prob)."""
        d = self.raw(cid); toks = d["tokens"]
        out = []
        for p in d["prompts"]:
            out.append({"id": p["id"], "text": p["t"], "next_corpus": p["x"], "cut": bool(p.get("c", 0)),
                        "nec": p["n"], "suff": p["s"], "layer_nec": p["l"],
                        "base_top3": [(toks[i], q) for i, q in p["b"]], "ablated_top3": [(toks[i], q) for i, q in p["a"]],
                        "only_top3": [(toks[i], q) for i, q in p["o"]]})
        return out


# ---------------------------------------------------------------------------------------------------------------------
# hubs: a hub list is valid only for the model id it is declared for
@dataclass(frozen=True)
class HubList:
    model_id: str
    hubs: dict = field(default_factory=dict)        # layer -> neuron index
    provenance: str = ""                            # e.g. "released (base), reused on Instruct by owner decision"


def hubs_for_model(model_id: str, registry: dict[str, HubList]) -> HubList:
    """The G2 rule 'hub list asserted for the Instruct model id': refuse unless the caller registered a hub list for
    exactly this model id. There is no fallback from Instruct to the base list."""
    if model_id not in registry:
        raise KeyError(f"no hub list registered for model id {model_id!r}; registered: {sorted(registry)}. "
                       f"Reusing the base-model hubs on another model is an owner decision: register it explicitly.")
    h = registry[model_id]
    if h.model_id != model_id:
        raise ValueError(f"hub list declared for {h.model_id!r} registered under {model_id!r}")
    return h


BASE_HUBS = HubList(RELEASE_MODEL, dict(SOURCE_HUBS_BASE), "released always_on (= source config.HUBS), base model")


# ---------------------------------------------------------------------------------------------------------------------
# nulls
def matched_random(unit: Unit, seed: int, exclude: set | None = None, d_mlp: int = D_MLP) -> Unit:
    """Same layers and the same number of neurons per layer as `unit`, indices uniform at random in each layer, never a
    member of `unit` nor in `exclude` (pass the hubs; optionally all released community neurons)."""
    uid = int(unit.id) if unit.id.isdigit() else int.from_bytes(hashlib.sha256(unit.id.encode()).digest()[:4], "little")
    rng = np.random.default_rng([int(seed), uid])
    ex = set(exclude or ()) | set(unit.neurons)
    neu = []
    for l, idx in sorted(unit.by_layer().items()):
        bad = {i for (ll, i) in ex if ll == l}
        pool = np.setdiff1d(np.arange(d_mlp), np.fromiter(bad, int, len(bad)))
        neu += [(l, int(i)) for i in rng.choice(pool, size=len(idx), replace=False)]
    return _unit(f"rnd{seed}:{unit.id}", neu, cls=unit.cls, gamma=unit.gamma, kind="null_matched_random", source_id=unit.id)


def shuffled_dictionary(units: list[Unit], seed: int) -> list[Unit]:
    """OUR reconstruction of the paper's shuffled baseline over the given (released) communities: within each gamma and
    each layer, permute neuron assignments across communities. Preserves every community's layer set and per-layer size
    and every neuron's frequency. Within one gamma the released communities are disjoint, so no community receives a
    duplicate neuron (asserted)."""
    rng = np.random.default_rng(int(seed))
    out: dict[str, list] = {u.id: [] for u in units}
    by_gamma: dict = {}
    for u in units:
        by_gamma.setdefault(u.gamma, []).append(u)
    for g, us in sorted(by_gamma.items(), key=lambda kv: str(kv[0])):
        layers = sorted({l for u in us for l in u.layers})
        for l in layers:
            slots = [(u.id, i) for u in us for (ll, i) in u.neurons if ll == l]
            perm = rng.permutation(len(slots))
            for (uid, _), j in zip(slots, perm):
                out[uid].append((l, slots[j][1]))
    res = []
    for u in units:
        neu = out[u.id]
        if len(set(neu)) != len(neu):
            raise AssertionError(f"shuffle produced a duplicate neuron in {u.id} (communities of one gamma overlap)")
        res.append(_unit(f"shuf{seed}:{u.id}", neu, cls=u.cls, gamma=u.gamma, kind="null_shuffled", source_id=u.id))
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download"); d.add_argument("--out", required=True); d.add_argument("--ids", default="all")
    s = sub.add_parser("summary"); s.add_argument("--root", required=True)
    a = ap.parse_args()
    if a.cmd == "download":
        print(download(a.out, a.ids))
    else:
        R = Release(a.root)
        print(json.dumps({"model": R.model, "n": len(R.ids()), "stats": R.index["stats"]}, indent=1))


if __name__ == "__main__":
    main()
