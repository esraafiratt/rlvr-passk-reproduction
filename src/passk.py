"""pass@k estimators.

pass@k = probability that at least one of k sampled answers is correct.

We draw n >= k samples per problem and count c correct ones. The naive plug-in
estimate 1 - (1 - c/n)^k is biased (it assumes sampling WITH replacement from
the empirical distribution). The unbiased estimator (Chen et al., 2021, Codex
paper) asks: if we pick k of our n samples WITHOUT replacement, what is the
chance that at least one is correct?

    pass@k = 1 - C(n - c, k) / C(n, k)

C(n, k) overflows for n = 256, so we compute the ratio as a product:

    C(n - c, k) / C(n, k) = prod_{i = n-c+1}^{n} (1 - k / i)
"""
from __future__ import annotations

import numpy as np


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k for one problem with n samples, c of them correct."""
    if not 0 <= c <= n:
        raise ValueError(f"need 0 <= c <= n, got c={c}, n={n}")
    if not 1 <= k <= n:
        raise ValueError(f"need 1 <= k <= n, got k={k}, n={n}")
    if n - c < k:  # every k-subset must contain a correct sample
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def naive_pass_at_k(n: int, c: int, k: int) -> float:
    """Biased plug-in estimate, kept only to show the difference in the report."""
    return float(1.0 - (1.0 - c / n) ** k)


def dataset_pass_at_k(correct_counts: list[int], n: int, ks: list[int]) -> dict[int, float]:
    """Mean pass@k over problems. correct_counts[i] = correct samples for problem i."""
    return {k: float(np.mean([pass_at_k(n, c, k) for c in correct_counts])) for k in ks}


def powers_of_two(n: int) -> list[int]:
    """[1, 2, 4, ..., <= n] - the k values plotted in the paper."""
    ks, k = [], 1
    while k <= n:
        ks.append(k)
        k *= 2
    return ks
