"""Deterministic stand-ins for the LLM and the span extractor, used by the unit tests only.
MockLLM answers with the first known answer string found in the context, reading from the most trusted
(last) block backwards, the way an instruction-tuned model tends to follow the closest context."""
from __future__ import annotations

from typing import List

from ..utils.text import contains


class MockLLM:
    def __init__(self, answer_bank: List[str]):
        self.bank = sorted(set(a for a in answer_bank if a), key=len, reverse=True)

    def generate(self, prompts: List[str]) -> List[str]:
        outs = []
        for p in prompts:
            ctx, _, _ = p.rpartition("Question: ")
            blocks = [b for b in ctx.split("[Context] ") if b.strip()]
            ans = "unknown"
            for b in reversed(blocks):
                hit = next((a for a in self.bank if contains(b, a)), None)
                if hit:
                    ans = hit
                    break
            outs.append(ans)
        return outs


class MockExtractor:
    def __init__(self, answer_bank: List[str]):
        self.bank = sorted(set(a for a in answer_bank if a), key=len, reverse=True)

    def extract(self, question: str, texts: List[str]) -> List[str]:
        return [next((a for a in self.bank if contains(t, a)), "") for t in texts]
