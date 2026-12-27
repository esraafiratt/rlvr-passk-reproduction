"""Explanatory figures for the method section (no model runs needed).

    python -m src.toy_figure figures

rlvr_update.png    - how one RLVR (GRPO) step moves probability between solution paths (section 2.3)
toy_crossover.png  - why sharpening makes pass@k curves cross (section 2.4)
estimator_bias.png - unbiased vs plug-in pass@k estimator (section 2.4)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .passk import naive_pass_at_k, pass_at_k


def main(out_dir: str = "figures") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # toy model: 10 problems; base p = 0.03 everywhere; RL p = 0.6 on 6, 0 on 4
    base = np.full(10, 0.03)
    rl = np.array([0.6] * 6 + [0.0] * 4)
    ks = 2 ** np.arange(0, 9)
    f = lambda ps: [np.mean(1 - (1 - ps) ** k) for k in ks]
    fig, ax = plt.subplots(figsize=(6.2, 3.6), dpi=150)
    ax.plot(ks, f(base), "-o", ms=3.5, color="#2a6fdb", label="base: p = 0.03 on all 10 problems")
    ax.plot(ks, f(rl), "-o", ms=3.5, color="#d9480f", label="RL: p = 0.6 on 6 problems, p = 0 on 4")
    ax.axhline(0.6, color="#d9480f", lw=0.8, ls=":")
    ax.text(1.1, 0.62, "RL ceiling: 4 problems are lost for good", color="#d9480f", fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("k (attempts per problem)")
    ax.set_ylabel("pass@k (mean over 10 problems)")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "toy_crossover.png")

    # illustrative RLVR dynamics on ONE problem with 5 solution paths.
    # Paths A (correct, common) and E (correct, rare); B, C, D wrong.
    # Each step: sample a group of G answers, reward correct ones, and move
    # probability towards rewarded paths that were actually sampled
    # (expected GRPO-style update, simplified to a softmax over paths).
    labels = ["A\n(correct)", "B\n(wrong)", "C\n(wrong)", "D\n(wrong)", "E\n(correct,\nrare)"]
    correct = np.array([1, 0, 0, 0, 1], float)
    logits0 = np.log(np.array([0.30, 0.30, 0.20, 0.18, 0.02]))
    G, lr, steps = 8, 0.6, 30
    rng = np.random.default_rng(0)
    logits = logits0.copy()
    for _ in range(steps):
        p = np.exp(logits) / np.exp(logits).sum()
        draws = rng.choice(5, size=G, p=p)
        r = correct[draws]
        if r.std() == 0:          # all right or all wrong: no learning signal
            continue
        adv = (r - r.mean()) / r.std()
        grad = np.zeros(5)
        for d, a in zip(draws, adv):   # d/dlogits log softmax = onehot - p
            grad += a * (np.eye(5)[d] - p)
        logits += lr * grad / G
    p0 = np.exp(logits0) / np.exp(logits0).sum()
    p1 = np.exp(logits) / np.exp(logits).sum()
    fig, ax = plt.subplots(figsize=(6.2, 3.2), dpi=150)
    x = np.arange(5)
    ax.bar(x - 0.2, p0, 0.38, color="#2a6fdb", label="before RL (base model)")
    ax.bar(x + 0.2, p1, 0.38, color="#d9480f", label=f"after {steps} RL steps (group size {G})")
    for i in range(5):
        ax.text(x[i] - 0.2, p0[i] + 0.015, f"{p0[i]:.2f}", ha="center", fontsize=7, color="#2a6fdb")
        ax.text(x[i] + 0.2, p1[i] + 0.015, f"{p1[i]:.2f}", ha="center", fontsize=7, color="#d9480f")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("probability of the path")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"P(correct): {p0 @ correct:.2f} -> {p1 @ correct:.2f}   |   rare correct path E: {p0[4]:.2f} -> {p1[4]:.3f}", fontsize=8.5)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "rlvr_update.png")

    # estimator bias: n = 16 samples, c = 2 correct
    n, c = 16, 2
    kk = np.arange(1, n + 1)
    fig, ax = plt.subplots(figsize=(6.2, 3.3), dpi=150)
    ax.plot(kk, [pass_at_k(n, c, k) for k in kk], "-o", ms=3, color="#2b8a3e", label="unbiased: 1 - C(n-c, k) / C(n, k)")
    ax.plot(kk, [naive_pass_at_k(n, c, k) for k in kk], "-o", ms=3, color="#868e96", label="plug-in: 1 - (1 - c/n)^k")
    ax.set_xlabel("k")
    ax.set_ylabel("estimated pass@k")
    ax.set_title(f"n = {n} samples, c = {c} correct", fontsize=9)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "estimator_bias.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
