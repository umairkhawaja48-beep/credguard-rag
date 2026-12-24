"""Generation cache (paper Section 3.5.2): answers are stored per prompt, so that runs that differ only in how the
trust state is stored (E8: on-chain versus centralized) receive identical answers, and re-runs of the same prompts
need no new generation. Decoding is greedy, so a cached answer is the model's own answer to that prompt.

The key is the SHA-256 of the backend, model, quantization, decoding settings and the exact prompt, so an answer is
reused only where the model would be asked exactly the same thing. The cache is an append-only JSONL file."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List

KEY_FIELDS = ("kind", "model", "quantization", "dtype", "temperature", "max_tokens", "seed")


class CachedLLM:
    def __init__(self, llm, cfg: dict, path):
        self.llm, self.path = llm, Path(path)
        self.settings = json.dumps({k: cfg.get(k) for k in KEY_FIELDS}, sort_keys=True)
        self.store: Dict[str, str] = {}
        self.hits = self.misses = 0
        if self.path.exists():
            for line in open(self.path, encoding="utf-8"):
                r = json.loads(line)
                self.store[r["key"]] = r["answer"]

    def key(self, prompt: str) -> str:
        return hashlib.sha256((self.settings + "\n" + prompt).encode("utf-8")).hexdigest()

    def generate(self, prompts: List[str]) -> List[str]:
        keys = [self.key(p) for p in prompts]
        todo = [i for i, k in enumerate(keys) if k not in self.store]
        if todo:
            answers = self.llm.generate([prompts[i] for i in todo])
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                for i, a in zip(todo, answers):
                    self.store[keys[i]] = a
                    f.write(json.dumps({"key": keys[i], "answer": a}, ensure_ascii=False) + "\n")
        self.misses += len(todo)
        self.hits += len(prompts) - len(todo)
        return [self.store[k] for k in keys]
