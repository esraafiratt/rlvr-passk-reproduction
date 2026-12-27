"""Pick real completions to show in the report.

    python -m src.examples results/main

For each problem that only the RL model solves (pooled over seeds), saves the
question, the reference answer, the shortest correct RL completion and one base
completion of the most common base failure class. Writes results/main/examples.json.
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .failure_modes import classify


def main(result_dir: str) -> list[dict]:
    d = Path(result_dir)
    data = defaultdict(lambda: defaultdict(list))  # model -> pid -> [(text, cls)]
    answers = {}
    for m in ("base", "rl"):
        for p in sorted(d.glob(f"{m}_s?.jsonl.gz")):
            with gzip.open(p, "rt", encoding="utf-8") as f:
                f.readline()
                for r in map(json.loads, f):
                    answers[r["id"]] = r["answer"]
                    tr = r.get("truncated") or [None] * len(r["completions"])
                    for t, cut in zip(r["completions"], tr):
                        data[m][r["id"]].append((t, classify(t, cut, r["answer"])))
    qs = {q["id"]: q["question"] for q in json.loads(next(Path("data").glob("math500_n40_seed0.json")).read_text())}
    out = []
    for pid in sorted(answers):
        base_cls = Counter(c for _, c in data["base"][pid])
        rl_correct = [t for t, c in data["rl"][pid] if c == "correct"]
        if base_cls["correct"] == 0 and rl_correct:
            common = base_cls.most_common(1)[0][0]
            base_ex = min((t for t, c in data["base"][pid] if c == common), key=len)
            out.append({"id": pid, "question": qs.get(pid), "answer": answers[pid],
                        "rl_correct_rate": len(rl_correct) / len(data["rl"][pid]),
                        "base_classes": dict(base_cls), "rl_correct_example": min(rl_correct, key=len),
                        "base_example_class": common, "base_example": base_ex})
    (d / "examples.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


if __name__ == "__main__":
    for e in main(*sys.argv[1:]):
        print(f"== {e['id']}  answer={e['answer']}  RL correct rate={e['rl_correct_rate']:.1%}  base={e['base_classes']}")
