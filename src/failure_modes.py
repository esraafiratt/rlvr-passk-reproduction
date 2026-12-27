"""Why does a model fail? Classify every completion and check sample independence.

    python -m src.failure_modes results/main

Each completion falls in exactly one class (checked in this order):
  correct     - graded correct
  degenerate  - ends in a loop of repeated lines (src.diagnostics)
  truncated   - hit max_tokens without looping
  no_answer   - finished, but no answer could be extracted
  wrong       - finished with a wrong answer

We report the classes overall and on the problems that only one model solves
(pooled over all seeds), to see whether "RL-only" problems are reasoning wins or
the base model simply failing to finish.
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .diagnostics import is_degenerate
from .grader import extract_answer, grade

CLASSES = ["correct", "degenerate", "truncated", "no_answer", "wrong"]


def classify(text: str, truncated: bool | None, ref: str) -> str:
    if grade(text, ref):
        return "correct"
    if is_degenerate(text):
        return "degenerate"
    if truncated:
        return "truncated"
    if extract_answer(text) is None:
        return "no_answer"
    return "wrong"


def load_rows(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        f.readline()
        return [json.loads(l) for l in f]


def main(result_dir: str, a: str = "base", b: str = "rl") -> dict:
    d = Path(result_dir)
    per = {m: defaultdict(Counter) for m in (a, b)}  # model -> problem -> class counts
    texts = {m: defaultdict(list) for m in (a, b)}   # model -> problem -> [seed lists]
    for m in (a, b):
        for p in sorted(d.glob(f"{m}_s?.jsonl.gz")):
            for r in load_rows(p):
                tr = r.get("truncated") or [None] * len(r["completions"])
                for t, cut in zip(r["completions"], tr):
                    per[m][r["id"]][classify(t, cut, r["answer"])] += 1
                texts[m][r["id"]].append(r["completions"])

    solved = {m: {pid for pid, c in per[m].items() if c["correct"] > 0} for m in (a, b)}
    groups = {
        f"only_{b}": solved[b] - solved[a],
        f"only_{a}": solved[a] - solved[b],
        "all": set(per[a]),
    }
    out = {"groups": {}, "independence": {}}
    for g, pids in groups.items():
        out["groups"][g] = {"problems": sorted(pids)}
        for m in (a, b):
            tot = Counter()
            for pid in pids:
                tot += per[m][pid]
            n = sum(tot.values()) or 1
            out["groups"][g][m] = {c: round(tot[c] / n, 3) for c in CLASSES}

    # independence: duplicates inside a seed and shared samples across seeds
    for m in (a, b):
        within, across, total = 0, 0, 0
        for pid, seeds in texts[m].items():
            for s in seeds:
                within += len(s) - len(set(s))
                total += len(s)
            if len(seeds) > 1:
                sets = [set(s) for s in seeds]
                across += sum(len(sets[i] & sets[j]) for i in range(len(sets)) for j in range(i + 1, len(sets)))
        out["independence"][m] = {"duplicate_within_seed": within / max(total, 1), "shared_across_seeds": across}

    (d / "failure_modes.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    res = main(*sys.argv[1:])
    for g, v in res["groups"].items():
        print(f"\n== {g}: {len(v['problems'])} problems {v['problems'] if g != 'all' else ''}")
        print(f"   {'':6}" + "".join(f"{c:>12}" for c in CLASSES))
        for m in ("base", "rl"):
            if m in v:
                print(f"   {m:6}" + "".join(f"{v[m][c]:>12.1%}" for c in CLASSES))
    print("\nindependence:", res["independence"])
