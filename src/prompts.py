"""Prompt templates.

The paper (and SimpleRL-Zoo, whose checkpoints we evaluate) uses the
"qwen-boxed" chat template for BOTH the base and the RL model. Using the same
prompt for both is essential: otherwise a pass@k gap could come from the
prompt, not from RL.
"""

QWEN_BOXED = (
    "<|im_start|>system\nPlease reason step by step, and put your final answer "
    "within \\boxed{{}}.<|im_end|>\n"
    "<|im_start|>user\n{question}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

TEMPLATES = {"qwen-boxed": QWEN_BOXED}


def build_prompt(question: str, template: str = "qwen-boxed") -> str:
    return TEMPLATES[template].format(question=question)
