"""LongBench loading with a small disk footprint and reproducible sampling."""
import json
import os
import random
import tempfile
import urllib.request
import zipfile
from typing import List, Optional

LONGBENCH_ZIP = "https://huggingface.co/datasets/zai-org/LongBench/resolve/main/data.zip"
DATA_DIR = "data"


def ensure_tasks(tasks: List[str], data_dir: str = DATA_DIR) -> None:
    """Make sure data/<task>.jsonl exists for each task.

    The upstream runner downloaded and fully extracted data.zip (~114 MB zipped, much larger
    unpacked) into the repo. This extracts only the requested tasks and deletes the zip.
    """
    missing = [t for t in tasks if not os.path.exists(os.path.join(data_dir, f"{t}.jsonl"))]
    if not missing:
        return
    os.makedirs(data_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(suffix=".zip")
    os.close(fd)
    try:
        print(f"Downloading LongBench data.zip to extract {missing} ...")
        urllib.request.urlretrieve(LONGBENCH_ZIP, tmp)
        with zipfile.ZipFile(tmp) as z:
            names = {os.path.basename(n): n for n in z.namelist()}
            for t in missing:
                member = names.get(f"{t}.jsonl")
                if member is None:
                    raise ValueError(f"Task {t!r} not in LongBench data.zip")
                with z.open(member) as src, open(os.path.join(data_dir, f"{t}.jsonl"), "wb") as dst:
                    dst.write(src.read())
    finally:
        os.remove(tmp)


def load_samples(task: str, num_samples: int = -1, offset: int = 0, sample_mode: str = "first",
                 seed: int = 0, data_dir: str = DATA_DIR) -> List[dict]:
    """Load a LongBench task.

    sample_mode="first" reproduces the original runner (rows offset .. offset+n).
    sample_mode="random" draws n rows uniformly with a fixed seed, which is what the paper says it did.
    Each returned row carries its original index as "_idx".
    """
    ensure_tasks([task], data_dir)
    rows = []
    with open(os.path.join(data_dir, f"{task}.jsonl"), encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            r["_idx"] = i
            rows.append(r)
    if sample_mode == "random":
        rng = random.Random(seed)
        rows = rng.sample(rows, len(rows)) if num_samples <= 0 else rng.sample(rows, min(num_samples, len(rows)))
        return rows
    rows = rows[offset:]
    return rows if num_samples <= 0 else rows[:num_samples]


def truncate_context(tokenizer, context: str, max_tokens: Optional[int]) -> str:
    """Keep the first max_tokens tokens of the context (original runner behaviour, default 2000)."""
    if not max_tokens:
        return context
    ids = tokenizer.encode(context, add_special_tokens=False)
    return tokenizer.decode(ids[:max_tokens]) if len(ids) > max_tokens else context
