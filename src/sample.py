"""Draw n completions per problem from one model and save them.

Example (Colab T4):
    python -m src.sample --model Qwen/Qwen2.5-1.5B --dataset math500 \
        --n-problems 10 --n-samples 16 --seed 0 --out results/smoke_base.jsonl.gz
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

from .data import load_problems
from .prompts import build_prompt


def generate_vllm(model, prompts, n, temperature, top_p, max_tokens, seed, gpu_mem):
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, dtype="half", seed=seed, gpu_memory_utilization=gpu_mem, max_model_len=max_tokens + 1024)
    params = SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed)
    outs = llm.generate(prompts, params)
    return [[o.text for o in out.outputs] for out in outs]


def generate_hf(model, prompts, n, temperature, top_p, max_tokens, seed, batch=16):
    """Slow fallback if vLLM does not run on the GPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model)
    lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.float16, device_map="auto")
    results = []
    for p in prompts:
        enc = tok(p, return_tensors="pt").to(lm.device)
        texts = []
        for start in range(0, n, batch):
            out = lm.generate(
                **enc, do_sample=True, temperature=temperature, top_p=top_p,
                max_new_tokens=max_tokens, num_return_sequences=min(batch, n - start),
                pad_token_id=tok.eos_token_id,
            )
            texts += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        results.append(texts)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", default="math500", choices=["math500", "gsm8k"])
    ap.add_argument("--n-problems", type=int, default=100)
    ap.add_argument("--n-samples", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--template", default="qwen-boxed")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    problems = load_problems(a.dataset, a.n_problems)
    prompts = [build_prompt(p["question"], a.template) for p in problems]

    t0 = time.time()
    if a.backend == "vllm":
        comps = generate_vllm(a.model, prompts, a.n_samples, a.temperature, a.top_p, a.max_tokens, a.seed, a.gpu_mem)
    else:
        comps = generate_hf(a.model, prompts, a.n_samples, a.temperature, a.top_p, a.max_tokens, a.seed)
    elapsed = time.time() - t0

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    meta = {k: v for k, v in vars(a).items() if k != "out"} | {"seconds": round(elapsed, 1)}
    with gzip.open(a.out, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"meta": meta}) + "\n")
        for p, c in zip(problems, comps):
            f.write(json.dumps({"id": p["id"], "answer": p["answer"], "completions": c}, ensure_ascii=False) + "\n")
    n_gen = len(problems) * a.n_samples
    print(f"{n_gen} completions in {elapsed/60:.1f} min ({n_gen/elapsed:.2f}/s) -> {a.out}")


if __name__ == "__main__":
    main()
