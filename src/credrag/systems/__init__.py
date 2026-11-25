from .base import System
from .vanilla import VanillaRAG
from .drag import DRAG
from .trustrag_chain import TrustRAGChainRule
from .derag_gate import DeRAGGate
from .robustrag import RobustRAG
from .trustrag_text import TrustRAGText
from .credguard import CredGuard

REGISTRY = {"vanilla": VanillaRAG, "drag": DRAG, "trustrag_chain": TrustRAGChainRule, "derag_gate": DeRAGGate,
            "robustrag": RobustRAG, "trustrag_text": TrustRAGText, "credguard": CredGuard}


def make_system(name: str, world, cfg: dict, rng, llm=None, extractor=None, chain=None):
    cls = REGISTRY[name]
    return cls(world, cfg, rng, llm=llm, extractor=extractor, chain=chain)
