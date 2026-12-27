"""Grade saved completions and compute the pass@k curve.

    python -m src.evaluate results/smoke_base.jsonl.gz

Writes <file>.graded.json with per-problem correct counts and the pass@k curve.
"""
from __future__ import annotations

import gzip
import json
import sys

from .grader import extract_boxed, grade
from .passk import dataset_pass_at_k, powers_of_two


def evaluate(path: str) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        meta = json.loads(f.readline())["meta"]
        rows = [json.loads(line) for line in f]

    per_problem, no_box, lengths, truncated = {}, 0, [], []
    for r in rows:
        lengths += [x for x in r.get("lengths", []) if x is not None]
        truncated += [x for x in r.get("truncated", []) if x is not None]
        flags = [grade(c, r["answer"]) for c in r["completions"]]
        no_box += sum(extract_boxed(c) is None for c in r["completions"])
        per_problem[r["id"]] = sum(flags)

    n = meta["n_samples"]
    curve = dataset_pass_at_k(list(per_problem.values()), n, powers_of_two(n))
    out = {
        "meta": meta,
        "n": n,
        "correct_counts": per_problem,
        "pass_at_k": curve,
        "no_boxed_fraction": no_box / (len(rows) * n),
        "mean_tokens": sum(lengths) / len(lengths) if lengths else None,
        "truncated_fraction": sum(truncated) / len(truncated) if truncated else None,
    }
    with open(path.replace(".jsonl.gz", ".graded.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        res = evaluate(p)
        print(p)
        print(f"  no \\boxed: {res['no_boxed_fraction']:.1%}  mean tokens: {res['mean_tokens']}  truncated: {res['truncated_fraction']}")
        for k, v in res["pass_at_k"].items():
            print(f"  pass@{k:<4d} {v:.3f}")
