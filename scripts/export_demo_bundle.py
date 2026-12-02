"""Create demo_bundle/ from the trained model so the app runs from a fresh clone of the repository.

Run from the project root after notebooks 04 and 05:   python scripts/export_demo_bundle.py
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src import bundle, config, data_audit as da, prepare as prep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--customers", type=int, default=config.DEMO_CUSTOMERS)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--out", type=Path, default=config.DEMO_BUNDLE_DIR)
    args = parser.parse_args()

    with open(config.CLEANED_DIR / "final_hybrid.pkl", "rb") as handle:
        saved = pickle.load(handle)
    model, settings = saved["model"], saved["settings"]
    with open(config.CLEANED_DIR / "outfit_model.pkl", "rb") as handle:
        outfit_table = pickle.load(handle)["table"]

    prepared = prep.load_prepared()
    test_start = pd.Timestamp(prepared.meta["test_start"])
    history = prepared.cleaned[prepared.cleaned["t_dat"] < test_start]
    articles = da.load_articles()

    eligible = np.flatnonzero(model.seen.getnnz(axis=1) > 0)
    chosen = np.sort(np.random.default_rng(args.seed).choice(eligible, size=min(args.customers, len(eligible)), replace=False))
    sizes = bundle.export_bundle(model, settings, outfit_table, articles, history, args.out, chosen)

    total = sum(sizes.values())
    print(f"Wrote {len(sizes)} files to {args.out} ({total:.1f} MB in total) for {len(chosen)} customers")
    for name, size in sizes.items():
        flag = "   <-- GitHub warns above 50 MB and blocks above 100 MB" if size > 50 else ""
        print(f"  {name:28s} {size:8.2f} MB{flag}")


if __name__ == "__main__":
    main()
