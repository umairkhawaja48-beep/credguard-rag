"""Transformers generator (optionally 4-bit with bitsandbytes) and the extractive span model for M4."""
from __future__ import annotations

from typing import List

from .prompt import DRAG_SYSTEM_PROMPT


class HFLLM:
    def __init__(self, cfg: dict):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        name = cfg.get("model", "meta-llama/Llama-3.2-3B-Instruct")
        kw = {"torch_dtype": torch.float16, "device_map": "auto"}
        if cfg.get("load_in_4bit"):
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        self.tok = AutoTokenizer.from_pretrained(name)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(name, **kw).eval()
        self.torch, self.max_new = torch, cfg.get("max_tokens", 32)
        self.system = cfg.get("system_prompt", DRAG_SYSTEM_PROMPT)

    def generate(self, prompts: List[str]) -> List[str]:
        texts = [self.tok.apply_chat_template([{"role": "system", "content": self.system},
                                               {"role": "user", "content": p}], tokenize=False,
                                              add_generation_prompt=True) for p in prompts]
        enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id)
        return [self.tok.decode(o[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip() for o in out]


class HFSpanExtractor:
    """RoBERTa-base fine-tuned on SQuAD 2.0 (deepset/roberta-base-squad2)."""

    def __init__(self, model: str = "deepset/roberta-base-squad2", device: str = "cuda"):
        import torch
        from transformers import pipeline
        dev = 0 if (device == "cuda" and torch.cuda.is_available()) else -1
        self.qa = pipeline("question-answering", model=model, tokenizer=model, device=dev)

    def extract(self, question: str, texts: List[str]) -> List[str]:
        if not texts:
            return []
        res = self.qa(question=[question] * len(texts), context=list(texts), handle_impossible_answer=True)
        res = res if isinstance(res, list) else [res]
        return [r.get("answer", "") or "" for r in res]
