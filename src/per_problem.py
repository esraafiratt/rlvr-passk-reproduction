"""Per-problem accuracy of base vs RL (pooled over all seeds).

    python -m src.per_problem results/main figures/per_problem.png

Each dot is one problem: x = fraction of base samples correct, y = fraction of
RL samples correct. Sharpening predicts most dots above the diagonal, and that
problems with a tiny base accuracy can go either way.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .analysis import load


def main(result_dir: str, out: str = "figures/per_problem.png") -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = load(result_dir)
    acc = {}
    for m in ("base", "rl"):
        seeds = sorted(runs[m])
        n = sum(runs[m][s]["n"] for s in seeds)
        pids = runs[m][seeds[0]]["correct_counts"]
        acc[m] = {p: sum(runs[m][s]["correct_counts"][p] for s in seeds) / n for p in pids}
    pids = sorted(acc["base"])
    x = [acc["base"][p] for p in pids]
    y = [acc["rl"][p] for p in pids]
    fig, ax = plt.subplots(figsize=(4.6, 4.4), dpi=150)
    ax.plot([0, 1], [0, 1], color="#999", lw=0.8, ls="--")
    col = ["#d9480f" if a == 0 and b > 0 else "#2a6fdb" if b == 0 and a > 0 else "#555" for a, b in zip(x, y)]
    ax.scatter(x, y, s=22, c=col, alpha=0.85, edgecolors="white", linewidths=0.5)
    ax.set_xlabel("base model: fraction of samples correct")
    ax.set_ylabel("RL model: fraction of samples correct")
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    above = sum(b > a for a, b in zip(x, y)); below = sum(b < a for a, b in zip(x, y))
    ax.set_title(f"{len(pids)} problems: RL higher on {above}, lower on {below}", fontsize=9)
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    res = {"per_problem": {p: {"base": acc["base"][p], "rl": acc["rl"][p]} for p in pids}, "rl_higher": above, "rl_lower": below}
    Path(out).with_suffix(".json").write_text(json.dumps(res, indent=1))
    return res


if __name__ == "__main__":
    r = main(*sys.argv[1:])
    print("RL higher on", r["rl_higher"], "problems, lower on", r["rl_lower"])
