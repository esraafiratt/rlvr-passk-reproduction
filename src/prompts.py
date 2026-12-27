"""Prompt templates.

The base model and its RL version must get the SAME prompt, and it must be the
prompt the RL model was trained with; otherwise a pass@k gap could come from
the prompt, not from RL.

SimpleRL-Zoo trained the weaker models (Qwen2.5-0.5B/1.5B, Llama-3.1-8B,
Mistral-7B) with the simple "abel" prompt below, and the stronger ones with the
Qwen chat template ("qwen-boxed"). Our smoke tests 1-4 used qwen-boxed on the
1.5B model: ~35% of samples collapsed into loops of junk tokens, in vLLM and in
plain Hugging Face alike, so the cause was the prompt, not the inference engine.
"""

ABEL = "Question:\n{question}\nAnswer:\nLet's think step by step.\n"

QWEN_BOXED = (
    "<|im_start|>system\nPlease reason step by step, and put your final answer "
    "within \\boxed{{}}.<|im_end|>\n"
    "<|im_start|>user\n{question}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

TEMPLATES = {"abel": ABEL, "qwen-boxed": QWEN_BOXED}

# With the plain abel prompt a base model, after answering, often starts a new
# "Question:" by itself. Stop there so we never grade an invented problem.
STOP_STRINGS = {"abel": ["\nQuestion:"], "qwen-boxed": []}


def build_prompt(question: str, template: str = "abel") -> str:
    return TEMPLATES[template].format(question=question)
