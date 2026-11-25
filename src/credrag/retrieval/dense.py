"""Dense retrieval with Contriever (mean pooling, inner product) and cross-encoder reranking with
bge-reranker-base. Search is exact inner product over the source's embedding matrix, which returns the same
neighbours as a FAISS IndexFlatIP."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from ..types import Passage
from .base import Reranker, Retriever


class DenseRetriever(Retriever):
    def __init__(self, model_name: str = "facebook/contriever", device: str = "cuda", batch_size: int = 128,
                 cache_path: Optional[str] = None, max_length: int = 256):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        self.batch_size, self.max_length = batch_size, max_length
        self.cache: Dict[str, np.ndarray] = {}
        self.cache_path = Path(cache_path) if cache_path else None
        if self.cache_path and self.cache_path.exists():
            z = np.load(self.cache_path, allow_pickle=False)
            self.cache = dict(zip(z["pids"].tolist(), z["emb"]))

    def save_cache(self) -> None:
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            pids = np.array(list(self.cache.keys()))
            np.savez(self.cache_path, pids=pids, emb=np.stack([self.cache[p] for p in pids]))

    def embed(self, texts: List[str]) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                enc = self.tok(texts[i:i + self.batch_size], padding=True, truncation=True,
                               max_length=self.max_length, return_tensors="pt").to(self.device)
                h = self.model(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).float()
                out.append(((h * m).sum(1) / m.sum(1)).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.model.config.hidden_size), np.float32)

    def _vectors(self, passages: List[Passage]) -> np.ndarray:
        # cache key includes the text so a substituted document is re-embedded
        keys = [f"{p.pid}::{hashlib.sha1(p.text.encode()).hexdigest()[:16]}" if p.poisoned else p.pid for p in passages]
        todo = [i for i, k in enumerate(keys) if k not in self.cache]
        if todo:
            emb = self.embed([passages[i].text for i in todo])
            for i, e in zip(todo, emb):
                self.cache[keys[i]] = e.astype(np.float32)
        return np.stack([self.cache[k] for k in keys]) if keys else np.zeros((0, 768), np.float32)

    def build(self, passages: List[Passage]):
        return {"p": list(passages), "pos": {p.pid: i for i, p in enumerate(passages)}, "m": self._vectors(passages)}

    def add(self, index, passages: List[Passage]) -> None:
        for p in passages:
            if p.pid in index["pos"]:
                self.update(index, p)
                continue
            index["pos"][p.pid] = len(index["p"])
            index["p"].append(p)
        index["m"] = self._vectors(index["p"])

    def update(self, index, passage: Passage) -> None:
        i = index["pos"][passage.pid]
        index["p"][i] = passage
        index["m"][i] = self._vectors([passage])[0]

    def search(self, index, query: str, k: int):
        q = self.embed([query])[0]
        s = index["m"] @ q
        top = np.argsort(-s)[:k]
        return [(index["p"][i], float(s[i])) for i in top]


class CrossEncoderReranker(Reranker):
    def __init__(self, model_name: str = "BAAI/bge-reranker-base", device: str = "cuda"):
        import torch
        from sentence_transformers import CrossEncoder
        dev = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        self.model = CrossEncoder(model_name, device=dev, max_length=512)

    def scores(self, query: str, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros(0)
        logits = np.asarray(self.model.predict([(query, t) for t in texts], show_progress_bar=False), dtype=np.float64)
        return 1.0 / (1.0 + np.exp(-logits))
