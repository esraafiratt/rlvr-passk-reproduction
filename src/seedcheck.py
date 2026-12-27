"""Are samples from different seeds independent?

    python -m src.seedcheck results/main base

For each pair of seeds (a < b) and each problem, compares completion j of seed b
with completion j + (b - a) of seed a. If vLLM derives the per-sample seed as
(request seed + j), these "shifted" pairs are identical.
"""
from __future__ import annotations

import gzip
import json
import sys
from itertools import combinations
from pathlib import Path


def load(path: Path) -> dict[str, list[str]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        f.readline()
        return {r["id"]: r["completions"] for r in map(json.loads, f)}


def main(result_dir: str, model: str) -> None:
    runs = {int(p.name.split("_s")[1][0]): load(p) for p in sorted(Path(result_dir).glob(f"{model}_s?.jsonl.gz"))}
    for a, b in combinations(sorted(runs), 2):
        d = b - a
        same = shifted = total = 0
        for pid, ca in runs[a].items():
            cb = runs[b][pid]
            same += sum(x == y for x, y in zip(ca, cb))
            shifted += sum(cb[j] == ca[j + d] for j in range(len(cb) - d))
            total += len(cb)
        print(f"{model} seed {a} vs {b}: identical at same index {same/total:.1%}, "
              f"identical when shifted by {d}: {shifted/total:.1%}")


if __name__ == "__main__":
    main(*sys.argv[1:])
