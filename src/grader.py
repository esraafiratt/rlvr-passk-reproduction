"""Answer extraction and checking for math problems.

Answer extraction, in order (same rule for every model):
1. the LAST \\boxed{...} (models often box intermediate results too);
2. otherwise the text after the last "the answer is";
3. otherwise the last number in the completion.
The abel prompt does not ask for \\boxed{}, so steps 2-3 keep the base model
from being scored wrong just for its answer format.

Checking order:
1. math_verify (Hugging Face) if installed - symbolic LaTeX equivalence.
2. Fallback: string match after normalisation, then numeric match.
"""
from __future__ import annotations

import re

try:
    from math_verify import parse, verify  # type: ignore

    HAVE_MATH_VERIFY = True
except ImportError:  # the fallback is enough for GSM8K-style numeric answers
    HAVE_MATH_VERIFY = False


def extract_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} (or \\fbox{...}), handling nested braces."""
    start = max(text.rfind("\\boxed"), text.rfind("\\fbox"))
    if start < 0:
        return None
    i = text.find("{", start)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j].strip()
    return None  # unbalanced: generation was cut off


_REMOVE = ["\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "$", "^\\circ", "^{\\circ}", "\\%", "%"]


def normalize(ans: str) -> str:
    s = ans.strip()
    s = re.sub(r"\\text\{(.*?)\}", r"\1", s)
    s = re.sub(r"\\mbox\{(.*?)\}", r"\1", s)
    for tok in _REMOVE:
        s = s.replace(tok, "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace(" ", "").rstrip(".")
    s = re.sub(r"(\d),(\d{3})(?!\d)", r"\1\2", s)  # 1,000 -> 1000
    if s.startswith("x=") or s.startswith("y="):
        s = s[2:]
    return s


def _to_float(s: str) -> float | None:
    m = re.fullmatch(r"\\frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}", s)
    if m:
        try:
            return float(m.group(1)) / float(m.group(2))
        except ZeroDivisionError:
            return None
    try:
        return float(s)
    except ValueError:
        return None


def is_equiv(pred: str | None, ref: str) -> bool:
    if pred is None:
        return False
    if HAVE_MATH_VERIFY:
        try:
            if verify(parse("$" + ref + "$"), parse("$" + pred + "$")):
                return True
        except Exception:
            pass  # fall through to the simple checks
    p, r = normalize(pred), normalize(ref)
    if p == r:
        return True
    fp, fr = _to_float(p), _to_float(r)
    return fp is not None and fr is not None and abs(fp - fr) < 1e-6 * max(1.0, abs(fr))


_ANSWER_IS = re.compile(r"answer is[:\s]*(.+)", re.IGNORECASE)
_NUMBER = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:/\d+)?")


def extract_answer(text: str) -> str | None:
    boxed = extract_boxed(text)
    if boxed is not None:
        return boxed
    m = list(_ANSWER_IS.finditer(text))
    if m:
        ans = m[-1].group(1).strip().split("\n")[0]
        return ans.strip(" .$")
    nums = _NUMBER.findall(text)
    return nums[-1] if nums else None


def grade(completion: str, ref: str) -> bool:
    return is_equiv(extract_answer(completion), ref)
