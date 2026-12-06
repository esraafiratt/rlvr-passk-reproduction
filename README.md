# Does RL Really Teach LLMs New Reasoning? — A Reproduction

Reproduction of **Yue et al., "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?"** (NeurIPS 2025, Best Paper runner-up), CMP5103 Artificial Intelligence, Bahçeşehir University.

**Claim tested:** RLVR-trained models beat their base model at small k (pass@1), but the base model catches up and overtakes them at large k (pass@256). RL sharpens sampling toward answers the base model could already find; it does not widen what the model can solve.

## Setup (scaled down)

| | Paper | This reproduction |
|---|---|---|
| Models | Qwen2.5 7B/14B/32B, LLaMA-3.1-8B, … | Qwen2.5-1.5B vs `hkust-nlp/Qwen-2.5-1.5B-SimpleRL-Zoo` |
| Benchmarks | GSM8K, MATH500, Minerva, Olympiad, AIME24, AMC23 | MATH-500 subset (fixed random subset) |
| k | 1 … 256 | 1 … 256 (planned) |
| Prompt | qwen-boxed | qwen-boxed (same for both models) |

## Repository

```
src/passk.py     unbiased pass@k estimator (+ naive version for comparison)
src/grader.py    \boxed{} extraction and answer checking
src/prompts.py   prompt template
src/data.py      fixed benchmark subsets
src/sample.py    draw n completions per problem (vLLM, HF fallback)
src/evaluate.py  grade completions -> pass@k curve
tests/           pass@k checked against brute-force enumeration
notebooks/       Colab notebooks
```

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q tests
python -m src.sample --model Qwen/Qwen2.5-1.5B --dataset math500 --n-problems 10 --n-samples 16 --seed 0 --out results/smoke/base_s0.jsonl.gz
python -m src.evaluate results/smoke/base_s0.jsonl.gz
```

Full experiment commands, run times and the report page: coming.
