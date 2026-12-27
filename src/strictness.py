"""How much does the last-number fallback of the grader matter?

    python -m src.strictness results/main base rl

For every correct sample, records which extraction rule produced the answer:
  boxed      - last \\boxed{...}
  answer_is  - text after "the answer is"
  last_num   - last number in the completion (fallback)
Then recomputes pooled pass@k counting only boxed / answer_is answers as
correct ("strict"), i.e. without the fallback that could give lucky credit.
"""
from __future__ import annotations

import gzip
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from .grader import _ANSWER_IS, extract_boxed, grade
from .passk import dataset_pass_at_k, powers_of_two


def rule(text: str) -> str:
    if extract_boxed(text) is not None:
        return "boxed"
    if _ANSWER_IS.search(text):
        return "answer_is"
    return "last_num"


def main(result_dir: str, *models: str) -> dict:
    out = {}
    for m in models:
        loose, strict, rules = defaultdict(int), defaultdict(int), Counter()
        n = 0
        files = sorted(Path(result_dir).glob(f"{m}_s?.jsonl.gz"))
        for p in files:
            with gzip.open(p, "rt", encoding="utf-8") as f:
                n += json.loads(f.readline())["meta"]["n_samples"]
                for r in map(json.loads, f):
                    for t in r["completions"]:
                        if grade(t, r["answer"]):
                            how = rule(t)
                            rules[how] += 1
                            loose[r["id"]] += 1
                            strict[r["id"]] += how != "last_num"
                        else:
                            loose[r["id"]] += 0
                            strict[r["id"]] += 0
        ks = powers_of_two(n)
        tot = sum(rules.values()) or 1
        out[m] = {
            "correct_by_rule": {k: round(v / tot, 4) for k, v in rules.items()},
            "n_pooled": n,
            "loose": dataset_pass_at_k(list(loose.values()), n, ks),
            "strict": dataset_pass_at_k([strict[p] for p in loose], n, ks),
        }
    Path(result_dir, "strictness.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    res = main(sys.argv[1], *sys.argv[2:])
    for m, v in res.items():
        print(f"{m}: correct answers by rule {v['correct_by_rule']}")
        for k in (1, 16, 64, 128, 256):
            if k in v["loose"]:
                print(f"   pass@{k:<4} loose {v['loose'][k]:.3f}   strict (no last-number fallback) {v['strict'][k]:.3f}")
