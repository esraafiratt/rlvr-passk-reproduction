"""Benchmark loading.

We evaluate on a fixed random subset of a benchmark. The subset is drawn once
with a fixed seed and saved to data/, so every model sees exactly the same
problems.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _load_full(name: str) -> list[dict]:
    from datasets import load_dataset

    if name == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        return [
            {"id": f"math500-{i}", "question": r["problem"], "answer": r["answer"], "level": r["level"]}
            for i, r in enumerate(ds)
        ]
    if name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        return [
            {"id": f"gsm8k-{i}", "question": r["question"], "answer": r["answer"].split("####")[-1].strip()}
            for i, r in enumerate(ds)
        ]
    raise ValueError(f"unknown dataset {name}")


def load_problems(name: str, n_problems: int, subset_seed: int = 0) -> list[dict]:
    path = DATA_DIR / f"{name}_n{n_problems}_seed{subset_seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    problems = _load_full(name)
    random.Random(subset_seed).shuffle(problems)
    problems = problems[:n_problems]
    DATA_DIR.mkdir(exist_ok=True)
    path.write_text(json.dumps(problems, indent=1, ensure_ascii=False))
    return problems
