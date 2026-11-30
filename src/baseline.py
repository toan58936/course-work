"""Baseline TF-IDF + Ridge (NO TORCH) — chọn siêu tham số trên Val cố định."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline

from src.metrics import clip_scores, rmse

DEFAULT_GRID = {
    "max_features": [5000, 10000, 20000],
    "ngram_range": [(1, 1), (1, 2)],
    "min_df": [2, 5],
    "alpha": list(np.logspace(-3, 3, 7)),
}


def build_baseline(
    max_features: int = 20000,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
    alpha: float = 1.0,
    seed: int = 42,
) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=max_features,
            ngram_range=tuple(ngram_range),
            min_df=min_df,
            max_df=0.95,
            sublinear_tf=True,
            lowercase=True,
        )),
        ("ridge", Ridge(alpha=alpha, random_state=seed, solver="auto")),
    ])


def _eval_combo(combo: dict, x_train, y_train, x_val, y_val, seed: int) -> dict:
    t0 = time.perf_counter()
    pipe = build_baseline(**combo, seed=seed).fit(x_train, y_train)
    val_rmse = rmse(y_val, pipe.predict(x_val), clip=True)
    return {**combo, "val_rmse": val_rmse, "fit_seconds": time.perf_counter() - t0}


def fit_baseline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    param_grid: Optional[dict] = None,
    seed: int = 42,
) -> dict:
    """Tìm lưới TF-IDF + Ridge theo Val RMSE và refit tổ hợp tốt nhất trên Train."""
    combos = list(ParameterGrid({**DEFAULT_GRID, **(param_grid or {})}))
    x_train, y_train = train_df["text"].astype(str).tolist(), train_df["stars"].to_numpy(dtype=np.float64)
    x_val, y_val = val_df["text"].astype(str).tolist(), val_df["stars"].to_numpy(dtype=np.float64)

    rows = joblib.Parallel(n_jobs=-1)(
        joblib.delayed(_eval_combo)(combo, x_train, y_train, x_val, y_val, seed)
        for combo in combos
    )
    grid_results = pd.DataFrame(rows, columns=[*DEFAULT_GRID, "val_rmse", "fit_seconds"])
    best_row = grid_results.loc[grid_results["val_rmse"].idxmin()]
    best_params = {k: best_row[k] for k in DEFAULT_GRID}

    t0 = time.perf_counter()
    pipeline = build_baseline(**best_params, seed=seed).fit(x_train, y_train)
    return {
        "pipeline": pipeline,
        "best_params": best_params,
        "grid_results": grid_results,
        "fit_seconds": time.perf_counter() - t0,
        "grid_seconds": float(grid_results["fit_seconds"].sum()),
    }


def predict_baseline(pipeline: Pipeline, texts) -> np.ndarray:
    """Dự đoán điểm trên danh sách văn bản và clip về [1.0, 5.0]."""
    return clip_scores(pipeline.predict([str(t) for t in texts]))


def save_baseline(result: dict, path) -> None:
    """Lưu artifact fit_baseline nguyên tử bằng joblib."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        joblib.dump(result, tmp_path)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def load_baseline(path) -> dict:
    return joblib.load(Path(path))