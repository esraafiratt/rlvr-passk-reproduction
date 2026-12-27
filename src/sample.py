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
from .prompts import STOP_STRINGS, build_prompt

# Qwen2.5 base models only stop on <|endoftext|> (151643). With the chat-style
# prompt they often emit <|im_end|> (151645) and then keep going: they invent a
# new "user" question and answer it with another \boxed{}. That wastes tokens
# and, worse, the grader would read the LAST \boxed{} (the invented one).
# So we stop on both tokens for both models.
STOP_TOKEN_IDS = [151643, 151645]

# vLLM gives the i-th of the n samples of a request the seed (seed + i). With
# seeds 0, 1, 2 and n = 64, seed 1's samples were seed 0's samples shifted by
# one: ~86% of completions were identical across "independent" seeds. We space
# the request seeds far apart so the per-sample seeds never overlap.
SEED_STRIDE = 10_000


def generate_vllm(model, prompts, n, temperature, top_p, max_tokens, seed, gpu_mem, dtype, enforce_eager=False, stop=()):
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=model, dtype=dtype, seed=seed, gpu_memory_utilization=gpu_mem,
        max_model_len=max_tokens + 1024, enforce_eager=enforce_eager,
    )
    params = SamplingParams(
        n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed * SEED_STRIDE,
        stop_token_ids=STOP_TOKEN_IDS, stop=list(stop),
    )
    outs = llm.generate(prompts, params)
    texts = [[o.text for o in out.outputs] for out in outs]
    lengths = [[len(o.token_ids) for o in out.outputs] for out in outs]
    truncated = [[o.finish_reason == "length" for o in out.outputs] for out in outs]
    return texts, lengths, truncated


def generate_hf(model, prompts, n, temperature, top_p, max_tokens, seed, dtype, stop=(), batch=16):
    """Slow fallback if vLLM does not run on the GPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(model)
    lm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=getattr(torch, dtype), device_map="auto")
    results = []
    for p in prompts:
        enc = tok(p, return_tensors="pt").to(lm.device)
        texts = []
        for start in range(0, n, batch):
            out = lm.generate(
                **enc, do_sample=True, temperature=temperature, top_p=top_p,
                max_new_tokens=max_tokens, num_return_sequences=min(batch, n - start),
                pad_token_id=tok.eos_token_id, eos_token_id=STOP_TOKEN_IDS,
                stop_strings=list(stop) or None, tokenizer=tok,
            )
            new = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for st in stop:  # HF keeps the stop string; vLLM drops it
                new = [t.split(st)[0] for t in new]
            texts += new
        results.append(texts)
    # lengths / truncation are not tracked in the slow fallback
    return results, [[None] * n for _ in results], [[None] * n for _ in results]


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
    ap.add_argument("--template", default="abel", choices=["abel", "qwen-boxed"])
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    # Qwen2.5 is trained in bf16, which the T4 does not support, so we run fp16.
    # Smoke test v3 showed fp32 gives the same outputs at ~3x the cost.
    ap.add_argument("--dtype", default="float16", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--enforce-eager", action="store_true", help="disable torch.compile / CUDA graphs")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    problems = load_problems(a.dataset, a.n_problems)
    prompts = [build_prompt(p["question"], a.template) for p in problems]

    t0 = time.time()
    if a.backend == "vllm":
        comps, lens, trunc = generate_vllm(a.model, prompts, a.n_samples, a.temperature, a.top_p, a.max_tokens, a.seed, a.gpu_mem, a.dtype, a.enforce_eager, STOP_STRINGS[a.template])
    else:
        comps, lens, trunc = generate_hf(a.model, prompts, a.n_samples, a.temperature, a.top_p, a.max_tokens, a.seed, a.dtype, STOP_STRINGS[a.template])
    elapsed = time.time() - t0

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    meta = {k: v for k, v in vars(a).items() if k != "out"} | {"seconds": round(elapsed, 1), "request_seed": a.seed * SEED_STRIDE}
    with gzip.open(a.out, "wt", encoding="utf-8") as f:
        f.write(json.dumps({"meta": meta}) + "\n")
        for p, c, l, t in zip(problems, comps, lens, trunc):
            row = {"id": p["id"], "answer": p["answer"], "completions": c, "lengths": l, "truncated": t}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    n_gen = len(problems) * a.n_samples
    print(f"{n_gen} completions in {elapsed/60:.1f} min ({n_gen/elapsed:.2f}/s) -> {a.out}")


if __name__ == "__main__":
    main()
