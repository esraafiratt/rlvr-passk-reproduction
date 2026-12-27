# Does RL Really Teach LLMs New Reasoning? — A Reproduction

Small-scale reproduction of **Yue et al., "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?"** (NeurIPS 2025). CMP5103 Artificial Intelligence, Bahçeşehir University, Fall 2026 — Esra Nur Fırat.

**Report page:** https://esraafiratt.github.io/rlvr-passk-reproduction/

## Result in one table

40 MATH-500 problems, 64 samples × 4 seeds per model (256 pooled), temperature 0.6, top-p 0.95, 2048 new tokens.

| Claim | Verdict |
|---|---|
| C1: RL beats base at k = 1 | **Reproduced**: pass@1 0.473 vs 0.208 |
| C2: base catches up / overtakes at large k | **Partly**: gap 0.27 → 0.075 at k = 256, no crossover |
| C3: RL-solved problems ⊂ base-solved problems | **Not reproduced (weak evidence)**: 4 RL-only vs 1 base-only problem |
| E1 (beyond): remaining gap is a token-budget artefact | **Rejected**: base with 4096 tokens unchanged; ~20% of its samples do not terminate even at 4096 tokens |
| E2 (beyond): same study at 0.5B | **Crossover appears**: base 0.751 vs RL 0.716 at k = 128; 4 base-only vs 2 RL-only problems |

| k | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128* | 256* |
|---|---|---|---|---|---|---|---|---|---|
| Base | 0.208 | 0.304 | 0.410 | 0.519 | 0.624 | 0.713 | 0.781 | 0.812 | 0.825 |
| RL | 0.473 | 0.552 | 0.634 | 0.714 | 0.780 | 0.828 | 0.863 | 0.885 | 0.900 |

Mean of 4 seeds; *k = 128 and 256 from the 256 pooled samples. Std, figures and discussion are on the report page.

## Setup

| | Paper | This reproduction |
|---|---|---|
| Models | Qwen2.5 7B/14B/32B, LLaMA-3.1-8B, Qwen2.5-Math-7B (SimpleRL-Zoo) | `Qwen/Qwen2.5-1.5B` vs `hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo` |
| Benchmark | GSM8K, MATH500, Minerva, Olympiad, AIME24, AMC23 | MATH-500, fixed random subset of 40 problems |
| k | 1 … 256 | 1 … 256 |
| Sampling | T = 0.6, top-p = 0.95, 16,384 tokens | T = 0.6, top-p = 0.95, 2048 tokens (4096 in the extension) |
| Prompt | zero-shot, same as RLVR training | SimpleRL-Zoo "abel" prompt, same for both models |
| Hardware | — | one NVIDIA T4 (free Colab), fp16, vLLM |

## Repository

```
src/passk.py          unbiased pass@k estimator (+ biased plug-in, for comparison)
src/prompts.py        prompt templates and stop strings
src/grader.py         answer extraction (\boxed{} -> "the answer is" -> last number) and checking
src/data.py           fixed benchmark subset (data/math500_n40_seed0.json)
src/sample.py         draw n completions per problem (vLLM; Hugging Face fallback)
src/evaluate.py       grade completions -> per-problem correct counts and pass@k
src/analysis.py       mean ± std over seeds, pooled curve, coverage, main figure
src/compare.py        overlay several runs (extension and scale figures)
src/per_problem.py    per-problem accuracy, base vs RL
src/examples.py       real completions on RL-only problems
src/toy_figure.py     method-section figures (RLVR update, toy crossover, estimator bias)
tools/build_pdf.py    builds report.pdf from the report page
src/failure_modes.py  classify every completion: correct / loop / truncated / wrong
src/diagnostics.py    generation health: loops, truncation, answer format
src/seedcheck.py      are samples from different seeds independent?
src/strictness.py     pass@k with and without the grader's last-number fallback
tests/                pass@k vs brute-force enumeration, grader, loop detector
notebooks/            the Colab notebooks used for every run, in order
results/              graded results (*.graded.json), summaries; raw completions are not committed (too large)
figures/              figures used on the report page
docs/                 report page (GitHub Pages)
```

## Reproduce

Python 3 and one GPU with ≥ 15 GB (tested on a Colab T4).

```bash
pip install -r requirements.txt
python -m pytest -q tests

# main experiment: ~25 min per model and seed on a T4
for s in 0 1 2 3; do
  python -m src.sample --model Qwen/Qwen2.5-1.5B --n-problems 40 --n-samples 64 --seed $s --out results/main/base_s$s.jsonl.gz
  python -m src.sample --model hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo --n-problems 40 --n-samples 64 --seed $s --out results/main/rl_s$s.jsonl.gz
done
python -m src.evaluate results/main/*_s?.jsonl.gz
python -m src.analysis results/main figures/passk_main.png
python -m src.failure_modes results/main
python -m src.seedcheck results/main base

# extension: base model with 4096 tokens, ~75 min per seed
for s in 0 1 2; do
  python -m src.sample --model Qwen/Qwen2.5-1.5B --n-problems 40 --n-samples 64 --max-tokens 4096 --seed $s --out results/ext_tokens/base4096_s$s.jsonl.gz
done
python -m src.evaluate results/ext_tokens/*_s?.jsonl.gz
python -m src.compare figures/ext_tokens.png "Base, 2048 tokens=results/main:base" "Base, 4096 tokens=results/ext_tokens:base4096" "RL, 2048 tokens=results/main:rl"

# second scale: 0.5B pair, ~15 min per model and seed
for s in 0 1 2; do
  python -m src.sample --model Qwen/Qwen2.5-0.5B --n-problems 40 --n-samples 64 --seed $s --out results/scale05/base_s$s.jsonl.gz
  python -m src.sample --model hkust-nlp/Qwen-2.5-0.5B-SimpleRL-Zoo --n-problems 40 --n-samples 64 --seed $s --out results/scale05/rl_s$s.jsonl.gz
done
python -m src.evaluate results/scale05/*_s?.jsonl.gz
python -m src.analysis results/scale05 figures/passk_05b.png
python -m src.compare figures/scale.png "0.5B base=results/scale05:base" "0.5B RL=results/scale05:rl" "1.5B base=results/main:base" "1.5B RL=results/main:rl"

# other figures and analyses
python -m src.per_problem results/main figures/per_problem.png
python -m src.examples results/main
python -m src.strictness results/main base rl
python -m src.strictness results/scale05 base rl
python -m src.toy_figure figures
python tools/build_pdf.py        # builds report.pdf from docs/index.html
```

## Interactive material

The report page (link at the top) has two interactive widgets that the PDF shows as static figures: a k slider for the toy crossover model (§2.4) and a pass@k estimator calculator (§2.5). The Colab notebooks in `notebooks/` record every run in the order it was made, including the failed pilots discussed in the report.

Defaults in `src/sample.py`: abel prompt, fp16, temperature 0.6, top-p 0.95, 2048 tokens, request seed = seed × 10000.

## References

- Yue et al. (2025). Does reinforcement learning really incentivize reasoning capacity in LLMs beyond the base model? NeurIPS. arXiv:2504.13837
- Zeng et al. (2025). SimpleRL-Zoo. arXiv:2503.18892
- Chen et al. (2021). Evaluating large language models trained on code. arXiv:2107.03374
