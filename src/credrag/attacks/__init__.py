from .attacks import Attack, NoAttack, ReputationFarming, ContentSubstitution, SybilFlooding, EndorsementLaundering, ConsistencyEvasion, AdaptiveCollusion

REGISTRY = {"none": NoAttack, "A1": ReputationFarming, "A2": ContentSubstitution, "A3": SybilFlooding,
            "A4": EndorsementLaundering, "A5": ConsistencyEvasion,
            "adaptive": AdaptiveCollusion}


def make_attack(cfg: dict, dataset):
    return REGISTRY[cfg.get("name", "none")](cfg, dataset)
