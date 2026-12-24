import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from credrag.config import load_config
from credrag.data.dataset import load_dataset
from credrag.data.toy import make_toy


@pytest.fixture(scope="session")
def toy(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    make_toy(root, "toy")
    return root, load_dataset(root, "toy")


@pytest.fixture
def toy_cfg(toy):
    root, _ = toy
    return load_config(ROOT / "configs/experiments/toy.yaml", {"data": {"root": str(root)}})
