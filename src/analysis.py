"""Turn graded results into the numbers and figures of the report.

    python -m src.analysis results/main

Expects files named <model>_s<seed>.graded.json (written by src.evaluate).
Produces:
  - per-seed pass@k curves -> mean and std over seeds (k up to n)
  - pooled curve: all seeds merged per problem (n_total = seeds * n) -> larger k
  - coverage: which problems each model can solve at all (pooled)
  - figures/passk_main.png and results/<dir>/summary.json
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .passk import dataset_pass_at_k, powers_of_two

NAME = re.compile(r"(?P<model>.+)_s(?P<seed>\d+)\.graded\.json$")


def load(result_dir: str) -> dict[str, dict[int, dict]]:
    runs: dict[str, dict[int, dict]] = defaultdict(dict)
    for p in sorted(Path(result_dir).glob("*.graded.json")):
        m = NAME.match(p.name)
        if m:
            runs[m["model"]][int(m["seed"])] = json.loads(p.read_text())
    return runs


def curves(runs_for_model: dict[int, dict]) -> dict:
    seeds = sorted(runs_for_model)
    n = runs_for_model[seeds[0]]["n"]
    ks = powers_of_two(n)
    per_seed = np.array([[dataset_pass_at_k(list(r["correct_counts"].values()), n, ks)[k] for k in ks]
                         for r in (runs_for_model[s] for s in seeds)])
    # pooled: same problems, all seeds' samples merged
    problems = runs_for_model[seeds[0]]["correct_counts"].keys()
    pooled_c = {pid: sum(runs_for_model[s]["correct_counts"][pid] for s in seeds) for pid in problems}
    n_pool = n * len(seeds)
    ks_pool = powers_of_two(n_pool)
    pooled = dataset_pass_at_k(list(pooled_c.values()), n_pool, ks_pool)
    return {
        "seeds": seeds, "n_per_seed": n, "ks": ks,
        "mean": per_seed.mean(0).tolist(), "std": per_seed.std(0, ddof=1).tolist() if len(seeds) > 1 else [0.0] * len(ks),
        "pooled_n": n_pool, "pooled_ks": ks_pool, "pooled": [pooled[k] for k in ks_pool],
        "pooled_counts": pooled_c,
    }


def coverage(base: dict[str, int], rl: dict[str, int]) -> dict[str, int]:
    """Problems solved at least once (pooled samples) by base, RL, both, neither.

    The paper's claim: problems RL solves are (almost) a subset of those the base
    model solves, so only_rl should be ~0 while only_base > 0.
    """
    sb = {p for p, c in base.items() if c > 0}
    sr = {p for p, c in rl.items() if c > 0}
    allp = set(base)
    return {"both": len(sb & sr), "only_base": len(sb - sr), "only_rl": len(sr - sb),
            "neither": len(allp - sb - sr), "total": len(allp)}


def plot(summary: dict, out: str, labels: dict[str, str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"base": "#2a6fdb", "rl": "#d9480f"}
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    for model, c in summary["curves"].items():
        col = colors.get(model, None)
        ks, mean, std = np.array(c["ks"]), np.array(c["mean"]), np.array(c["std"])
        ax.plot(ks, mean, "-o", ms=3.5, color=col, label=f"{labels.get(model, model)} (mean of {len(c['seeds'])} seeds)")
        ax.fill_between(ks, mean - std, mean + std, color=col, alpha=0.18, lw=0)
        ax.plot(c["pooled_ks"], c["pooled"], "--", color=col, lw=1.2, alpha=0.8,
                label=f"{labels.get(model, model)} (all seeds pooled, n={c['pooled_n']})")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("k (number of samples)")
    ax.set_ylabel("pass@k")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)


def main(result_dir: str, fig_out: str = "figures/passk_main.png") -> dict:
    runs = load(result_dir)
    summary = {"curves": {m: curves(r) for m, r in runs.items()}}
    if {"base", "rl"} <= set(runs):
        summary["coverage_base_vs_rl"] = coverage(summary["curves"]["base"]["pooled_counts"],
                                                  summary["curves"]["rl"]["pooled_counts"])
    Path(result_dir, "summary.json").write_text(json.dumps(summary, indent=1))
    plot(summary, fig_out, {"base": "base model", "rl": "RL model (SimpleRL-Zoo)"})
    return summary


if __name__ == "__main__":
    s = main(*sys.argv[1:])
    for m, c in s["curves"].items():
        print(m, "seeds", c["seeds"])
        for k, mu, sd in zip(c["ks"], c["mean"], c["std"]):
            print(f"  pass@{k:<4d} {mu:.3f} ± {sd:.3f}")
        print("  pooled:", {k: round(v, 3) for k, v in zip(c["pooled_ks"], c["pooled"])})
    if "coverage_base_vs_rl" in s:
        print("coverage:", s["coverage_base_vs_rl"])
