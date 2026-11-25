"""vLLM generator. Defaults are the settings that work on a Kaggle T4 (see docs/KAGGLE.md):
fp16, TRITON_ATTN attention, max_model_len 8192; export VLLM_USE_FLASHINFER_SAMPLER=0 before starting."""
from __future__ import annotations

from typing import List

from .prompt import DRAG_SYSTEM_PROMPT


class VLLMLLM:
    def __init__(self, cfg: dict):
        from vllm import LLM, SamplingParams
        kw = dict(model=cfg.get("model", "meta-llama/Llama-3.2-3B-Instruct"), seed=cfg.get("seed", 42),
                  dtype=cfg.get("dtype", "half"), max_model_len=cfg.get("max_model_len", 8192),
                  gpu_memory_utilization=cfg.get("gpu_memory_utilization", 0.85))
        if cfg.get("attention_backend"):
            kw["attention_backend"] = cfg["attention_backend"]
        if cfg.get("quantization"):
            kw["quantization"] = cfg["quantization"]
        self.llm = LLM(**kw)
        self.tok = self.llm.get_tokenizer()
        self.sp = SamplingParams(n=1, temperature=cfg.get("temperature", 0.0), max_tokens=cfg.get("max_tokens", 32),
                                 seed=cfg.get("seed", 42), skip_special_tokens=True)
        self.system = cfg.get("system_prompt", DRAG_SYSTEM_PROMPT)

    def _chat(self, prompt: str) -> str:
        msgs = [{"role": "system", "content": self.system}, {"role": "user", "content": prompt}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def generate(self, prompts: List[str]) -> List[str]:
        outs = self.llm.generate([self._chat(p) for p in prompts], sampling_params=self.sp, use_tqdm=False)
        return [o.outputs[0].text.strip() for o in outs]
