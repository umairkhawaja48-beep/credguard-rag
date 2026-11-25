"""Prompt used by every system. It is dRAG's own prompt (drag_llm_service/configs/config.yaml and
app/server.py, commit 6890d07), so that E0 and E1-E10 share the generator setting."""
from __future__ import annotations

from typing import List

DRAG_SYSTEM_PROMPT = (
    "You are a knowledgeable assistant tasked with answering open-domain questions. For each question you "
    "receive: Provide a single, concise answer. Do not include explanations or extra information. Avoid any "
    "punctuation or formatting that is not part of the core answer. Your answer must be in the most direct and "
    "canonical form, using standard spelling, casing, and phrasing. Your answer should not be a sentence. Your "
    "answer has at most three words. You can consider the given context."
)


def build_prompt(question: str, docs_most_trusted_first: List[str]) -> str:
    """dRAG reverses the ranked list so that the most trusted context is placed last, next to the question."""
    blocks = []
    for text in reversed(docs_most_trusted_first):
        text = str(text).strip()
        if text and not text.endswith("."):
            text += "."
        if text:
            blocks.append("[Context] " + text + "\n\n")
    return "".join(blocks) + "Question: " + question + "\n\nAnswer: "
