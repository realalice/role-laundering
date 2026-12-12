import gzip
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha1(*parts):
    return hashlib.sha1("\x1f".join(map(str, parts)).encode()).hexdigest()


def stable_choice(items, key):
    h = int(hashlib.md5(key.encode()).hexdigest(), 16)
    return items[h % len(items)]


def batched(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def _open(path, mode):
    return gzip.open(path, mode + "t") if str(path).endswith(".gz") else open(path, mode)


def read_jsonl(path):
    with _open(path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with _open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


class JsonlCache:
    """Append-only key -> value cache on disk, so long cluster jobs resume after preemption."""

    def __init__(self, path):
        self.path = Path(path)
        self.data = {}
        if self.path.exists():
            for r in read_jsonl(self.path):
                self.data[r["key"]] = r["value"]

    def __contains__(self, key):
        return key in self.data

    def __getitem__(self, key):
        return self.data[key]

    def put_many(self, items):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a") as f:
            for k, v in items:
                self.data[k] = v
                f.write(json.dumps({"key": k, "value": v}) + "\n")
