import itertools
import math

from src.grader import extract_boxed, grade
from src.passk import naive_pass_at_k, pass_at_k


def brute_force(n, c, k):
    """Enumerate every k-subset of n samples (c correct) - the definition itself."""
    samples = [1] * c + [0] * (n - c)
    subsets = list(itertools.combinations(range(n), k))
    return sum(any(samples[i] for i in s) for s in subsets) / len(subsets)


def test_unbiased_matches_brute_force():
    for n in range(1, 9):
        for c in range(n + 1):
            for k in range(1, n + 1):
                assert math.isclose(pass_at_k(n, c, k), brute_force(n, c, k), abs_tol=1e-12)


def test_edge_cases():
    assert pass_at_k(256, 0, 256) == 0.0
    assert pass_at_k(256, 1, 256) == 1.0
    assert math.isclose(pass_at_k(10, 3, 1), 0.3)


def test_naive_is_biased_low_at_large_k():
    # 1 correct out of 4: with k=4 the unbiased estimate is 1, naive gives ~0.68
    assert pass_at_k(4, 1, 4) == 1.0
    assert naive_pass_at_k(4, 1, 4) < 0.7


def test_extract_boxed():
    assert extract_boxed(r"so \boxed{2} then \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert extract_boxed("no box here") is None
    assert extract_boxed(r"\boxed{\frac{1}{2") is None


def test_grade():
    assert grade(r"... \boxed{\dfrac{1}{2}}", r"\frac{1}{2}")
    assert grade(r"\boxed{0.5}", r"\frac{1}{2}")
    assert grade(r"\boxed{1,000}", "1000")
    assert grade(r"\boxed{90^\circ}", "90")
    assert not grade(r"\boxed{3}", "4")


def test_is_degenerate():
    from src.diagnostics import is_degenerate

    assert is_degenerate("x = 2\n" + ".onActivityResult\n" * 30)
    assert not is_degenerate("step 1\nstep 2\n\\boxed{3}")


def test_answer_fallbacks():
    from src.grader import extract_answer
    from src.prompts import build_prompt

    assert grade("so 3 + 4 = 7. The answer is 7.", "7")
    assert grade("Adding up we get 12 apples, so 12", "12")
    assert extract_answer(r"\boxed{5} ... the answer is 6") == "5"  # boxed wins
    assert build_prompt("1+1?").startswith("Question:\n1+1?\nAnswer:")
