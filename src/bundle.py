"""Portable export of a fitted HybridRecommender for the demo app.

The bundle stores sparse matrices (.npz), numeric arrays (.npz) and JSON only, so it loads
without pickle (safe to open from a repository) and across library versions. User-side
matrices are cut down to a small set of demo customers; item-side parts are kept whole, so
the recommendations for those customers are identical to the full model's.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import sparse

from src import hybrid as hy
from src.latent import LatentFactorRecommender, LatentFactors
from src.recommender import ItemKNN, NeighbourTable

USER_MATRICES = ("seen", "knn_history", "svd_history", "content_history", "repurchase_history", "profile")
ARTICLE_COLUMNS = ["article_id", "prod_name", "product_code", "product_type_name", "colour_group_name", "department_name"]
FORMAT_VERSION = 1


def export_bundle(model: hy.HybridRecommender, settings: dict, outfit_table: Optional[NeighbourTable],
                  articles: pd.DataFrame, history: pd.DataFrame, directory: Path,
                  user_positions: np.ndarray) -> dict[str, float]:
    """Write the bundle and return the size in MB of every file."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    positions = np.asarray(user_positions)
    users = [str(u) for u in model.users[positions]]

    for name in USER_MATRICES:
        sparse.save_npz(directory / f"{name}.npz", getattr(model, name)[positions].tocsr(), compressed=True)
    sparse.save_npz(directory / "knn_similarity.npz", model.knn.similarity.tocsr(), compressed=True)

    # product codes come from the article table, so models pickled before this attribute existed still export
    product_of_item = articles.set_index("article_id").loc[model.items, "product_code"].to_numpy()
    arrays = {
        "items": np.asarray(model.items), "category_of_item": model.category_of_item,
        "category_names": np.asarray(model.category_names).astype(str), "log_lift": model.log_lift,
        "pop_scores": model.pop_scores, "pop_ranking": model.pop_ranking,
        "svd_item_factors": model.svd.item_factors, "svd_column_scale": model.svd.column_scale,
        "content_idx": model._content_table.indices, "content_sim": model._content_table.similarity,
        "product_of_item": np.asarray(product_of_item),
    }
    if outfit_table is not None:
        arrays.update(outfit_idx=outfit_table.indices, outfit_sim=outfit_table.similarity)
    np.savez_compressed(directory / "arrays.npz", **arrays)

    meta = {"format_version": FORMAT_VERSION, "params": asdict(model.params), "users": users,
            "knn_k": model.knn.k, "svd_factors": model.svd.n_factors, "content_k": model.content.k,
            "ref_date": str(model._ref_date), "settings": settings, "has_outfit": outfit_table is not None}
    (directory / "meta.json").write_text(json.dumps(meta, indent=1, default=str))

    keep = articles[articles["article_id"].isin(model.items)][ARTICLE_COLUMNS]
    keep.to_csv(directory / "articles_demo.csv.gz", index=False)
    rows = history[history["customer_id"].astype(str).isin(set(users))][["t_dat", "customer_id", "article_id"]].copy()
    rows["customer_id"] = rows["customer_id"].astype(str)
    rows.to_csv(directory / "history_demo.csv.gz", index=False)
    return {f.name: round(f.stat().st_size / 1e6, 2) for f in sorted(directory.iterdir())}


def load_bundle(directory: Path):
    """Return (model, settings, outfit_table, articles, history) from a bundle directory."""
    directory = Path(directory)
    meta = json.loads((directory / "meta.json").read_text())
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError("unsupported bundle format version")
    a = np.load(directory / "arrays.npz", allow_pickle=False)
    users, items = pd.Index(meta["users"]), pd.Index(a["items"])
    content_table = NeighbourTable(a["content_idx"], a["content_sim"])
    model = hy.HybridRecommender(hy.HybridParams(**meta["params"]), users, items, a["category_of_item"],
                                 a["category_names"], content_table, a["log_lift"], product_of_item=a["product_of_item"])
    model._ref_date = pd.Timestamp(meta["ref_date"])
    for name in USER_MATRICES:
        setattr(model, name, sparse.load_npz(directory / f"{name}.npz").tocsr())
    model.pop_scores, model.pop_ranking = a["pop_scores"], a["pop_ranking"]
    model.knn = ItemKNN.from_similarity(sparse.load_npz(directory / "knn_similarity.npz"), meta["knn_k"])
    factors = LatentFactors(a["svd_item_factors"], np.zeros(meta["svd_factors"]), a["svd_column_scale"])
    model.svd = LatentFactorRecommender(factors, meta["svd_factors"])
    model.content = ItemKNN(content_table, meta["content_k"])
    outfit = NeighbourTable(a["outfit_idx"], a["outfit_sim"]) if meta["has_outfit"] else None
    articles = pd.read_csv(directory / "articles_demo.csv.gz")
    history = pd.read_csv(directory / "history_demo.csv.gz", parse_dates=["t_dat"])
    return model, meta["settings"], outfit, articles, history
