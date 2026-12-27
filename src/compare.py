"""Overlay pass@k curves of several runs (mean ± std over seeds, pooled to larger k).

    python -m src.compare figures/ext_tokens.png \
        "Base, 2048 tokens=results/main:base" \
        "Base, 4096 tokens=results/ext_tokens:base4096" \
        "RL, 2048 tokens=results/main:rl"
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .analysis import curves, load

COLORS = ["#2a6fdb", "#7b2cbf", "#d9480f", "#2b8a3e", "#e67700"]


def main(fig_out: str, *specs: str) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    table = {}
    for i, spec in enumerate(specs):
        label, rest = spec.split("=", 1)
        d, model = rest.rsplit(":", 1)
        c = curves(load(d)[model])
        col = COLORS[i % len(COLORS)]
        ks, mu, sd = np.array(c["ks"]), np.array(c["mean"]), np.array(c["std"])
        ax.plot(ks, mu, "-o", ms=3.5, color=col, label=f"{label} ({len(c['seeds'])} seeds)")
        ax.fill_between(ks, mu - sd, mu + sd, color=col, alpha=0.18, lw=0)
        ax.plot(c["pooled_ks"], c["pooled"], "--", color=col, lw=1.2, alpha=0.8)
        table[label] = {"ks": c["ks"], "mean": c["mean"], "std": c["std"],
                        "pooled_ks": c["pooled_ks"], "pooled": c["pooled"]}
    ax.set_xscale("log", base=2)
    ax.set_xlabel("k (number of samples)")
    ax.set_ylabel("pass@k")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right", title="dashed: all seeds pooled", title_fontsize=7)
    fig.tight_layout()
    Path(fig_out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_out)
    Path(fig_out).with_suffix(".json").write_text(json.dumps(table, indent=1))
    return table


if __name__ == "__main__":
    t = main(sys.argv[1], *sys.argv[2:])
    for label, c in t.items():
        print(label, {k: round(v, 3) for k, v in zip(c["pooled_ks"], c["pooled"])})
