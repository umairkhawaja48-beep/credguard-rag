"""Write the synthetic toy dataset (fictional entities, no real facts) used by the tests and the CPU smoke run.

    python scripts/make_toy_data.py            # -> data/processed/toy/
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from credrag.data.toy import make_toy   # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "data" / "processed"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    make_toy(a.root, "toy", seed=a.seed)
    print(f"wrote {a.root}/toy")
