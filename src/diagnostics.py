"""Health checks for a batch of completions.

    python -m src.diagnostics results/diag/*.jsonl.gz

A completion is "degenerate" if it ends in a loop: the same short line repeated
many times in a row (e.g. ".onActivityResult" x 300). Such completions are not
reasoning, they are a generation failure, and they must be counted separately
from honest wrong answers.
"""
from __future__ import annotations

import gzip
import json
import sys

from .grader import extract_boxed, grade


def is_degenerate(text: str, min_repeats: int = 10) -> bool:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    run = 1
    for a, b in zip(lines, lines[1:]):
        run = run + 1 if a == b else 1
        if run >= min_repeats:
            return True
    return False


def summarize(path: str) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        meta = json.loads(f.readline())["meta"]
        rows = [json.loads(line) for line in f]
    comps = [(c, r["answer"]) for r in rows for c in r["completions"]]
    trunc = [t for r in rows for t in r.get("truncated", []) if t is not None]
    return {
        "file": path,
        "backend": meta.get("backend"), "top_p": meta.get("top_p"), "eager": meta.get("enforce_eager"),
        "n": len(comps),
        "degenerate": sum(is_degenerate(c) for c, _ in comps) / len(comps),
        "truncated": sum(trunc) / len(trunc) if trunc else None,
        "boxed": sum(extract_boxed(c) is not None for c, _ in comps) / len(comps),
        "accuracy": sum(grade(c, a) for c, a in comps) / len(comps),
        "seconds": meta.get("seconds"),
    }


if __name__ == "__main__":
    for p in sys.argv[1:]:
        s = summarize(p)
        print(f"{p.split('/')[-1]:<28} n={s['n']:<4} degenerate={s['degenerate']:.0%}  "
              f"truncated={s['truncated'] if s['truncated'] is None else format(s['truncated'], '.0%')}  "
              f"boxed={s['boxed']:.0%}  acc={s['accuracy']:.0%}  time={s['seconds']}s")
