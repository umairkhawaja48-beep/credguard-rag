from .prompt import DRAG_SYSTEM_PROMPT, build_prompt


def make_llm(cfg: dict, answer_bank=None):
    kind = cfg.get("kind", "vllm")
    if kind == "mock":
        from .mock import MockLLM
        return MockLLM(answer_bank or [])
    if kind == "hf":
        from .hf import HFLLM
        return HFLLM(cfg)
    from .vllm_backend import VLLMLLM
    return VLLMLLM(cfg)


def make_extractor(cfg: dict, answer_bank=None):
    kind = cfg.get("kind", "hf")
    if kind == "mock":
        from .mock import MockExtractor
        return MockExtractor(answer_bank or [])
    from .hf import HFSpanExtractor
    return HFSpanExtractor(cfg.get("model", "deepset/roberta-base-squad2"), cfg.get("device", "cuda"))
