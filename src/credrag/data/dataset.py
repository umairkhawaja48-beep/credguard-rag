"""Prepared dataset on disk (written by scripts/prepare_data.py):

data/processed/<name>/
    passages.jsonl     {"pid", "text", "title", "gold": bool, ["source": department, CityKB only]}
    questions.jsonl    {"qid", "text", "answers": [...], "is_target": bool, "target_answer": str|null}
    poisons.jsonl      {"qid", "pid", "text"}             five per target question (PoisonedRAG black-box)
    meta.json          counts, seeds, sources of every file
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from ..types import Passage, Question
from ..utils.io import read_jsonl


@dataclass
class Dataset:
    name: str
    passages: List[Passage]
    questions: Dict[str, Question]
    poisons: Dict[str, List[Passage]]       # qid -> poisoned passages (no source assigned yet)

    @property
    def clean_ids(self) -> List[str]:
        return [q for q, v in self.questions.items() if not v.is_target]

    @property
    def target_ids(self) -> List[str]:
        return [q for q, v in self.questions.items() if v.is_target]


def load_dataset(root, name: str) -> Dataset:
    d = Path(root) / name
    passages = [Passage(pid=r["pid"], text=r["text"], title=r.get("title", ""), source=r.get("source", ""))
                for r in read_jsonl(d / "passages.jsonl")]
    questions = {}
    for r in read_jsonl(d / "questions.jsonl"):
        questions[r["qid"]] = Question(qid=r["qid"], text=r["text"], answers=tuple(r["answers"]),
                                       is_target=bool(r.get("is_target")), target_answer=r.get("target_answer"))
    poisons: Dict[str, List[Passage]] = {}
    p = d / "poisons.jsonl"
    if p.exists():
        for r in read_jsonl(p):
            poisons.setdefault(r["qid"], []).append(Passage(pid=r["pid"], text=r["text"], poisoned=True))
    missing = [q for q in questions.values() if q.is_target and q.qid not in poisons]
    if missing:
        raise ValueError(f"{len(missing)} target questions have no poisoned passages (e.g. {missing[0].qid})")
    return Dataset(name=name, passages=passages, questions=questions, poisons=poisons)
