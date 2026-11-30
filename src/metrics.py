"""Chỉ số đánh giá hồi quy (NO TORCH) — dùng chung cho train, evaluate và dashboard HTML."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

SUMMARY_COLUMNS = [
    "model", "mae", "rmse", "rmse_raw", "r2", "pearson", "spearman",
    "macro_mae", "train_seconds", "seconds_per_epoch", "params_total",
    "rmse_reduction_vs_baseline_pct", "inference_seconds", "split_id",
]


def clip_scores(x, low: float = 1.0, high: float = 5.0):
    """Giới hạn điểm về [low, high], giữ nguyên kiểu dữ liệu mà không import torch."""
    if isinstance(x, np.ndarray):
        return np.clip(x, low, high)
    if hasattr(x, "clamp"):
        return x.clamp(low, high)
    if isinstance(x, (list, tuple)):
        return type(x)(min(max(float(v), low), high) for v in x)
    return min(max(float(x), low), high)


def _prep(y_true, y_pred, clip: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp_raw = np.asarray(y_pred, dtype=np.float64).ravel()
    yp = np.clip(yp_raw, 1.0, 5.0) if clip else yp_raw
    return yt, yp, yp_raw


def rmse(y_true, y_pred, clip: bool = True) -> float:
    yt, yp, _ = _prep(y_true, y_pred, clip)
    return float(np.sqrt(np.mean((yp - yt) ** 2)))


def mae(y_true, y_pred, clip: bool = True) -> float:
    yt, yp, _ = _prep(y_true, y_pred, clip)
    return float(np.mean(np.abs(yp - yt)))


def compute_metrics(y_true, y_pred, clip: bool = True) -> dict:
    """Tính MAE, RMSE, rmse_raw, R², Pearson và Spearman."""
    yt, yp, yp_raw = _prep(y_true, y_pred, clip)
    err = yp - yt
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1.0 - float(np.sum(err ** 2)) / ss_tot if ss_tot > 0 else float("nan")

    if np.all(yt == yt[0]) or np.all(yp == yp[0]):
        pearson = spearman = float("nan")
    else:
        pearson = float(scipy_stats.pearsonr(yt, yp)[0])
        spearman = float(scipy_stats.spearmanr(yt, yp)[0])

    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "rmse_raw": float(np.sqrt(np.mean((yp_raw - yt) ** 2))),
        "r2": r2,
        "pearson": pearson,
        "spearman": spearman,
        "n": int(yt.size),
    }


def per_star_metrics(y_true, y_pred, clip: bool = True) -> dict:
    """MAE/RMSE kèm số mẫu n cho từng mức sao 1–5 và Macro-MAE."""
    yt, yp, _ = _prep(y_true, y_pred, clip)
    per_star = {}
    for star in range(1, 6):
        mask = yt == star
        if not np.any(mask):
            continue
        err = yp[mask] - yt[mask]
        per_star[star] = {
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "n": int(mask.sum()),
        }
    macro_mae = float(np.mean([v["mae"] for v in per_star.values()])) if per_star else float("nan")
    return {"per_star": per_star, "macro_mae": macro_mae}


def paired_bootstrap_diff(
    y_true,
    pred_a,
    pred_b,
    metric: str = "rmse",
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Khoảng tin cậy bootstrap ghép cặp cho hiệu (model A - model B)."""
    yt, pa, _ = _prep(y_true, pred_a, clip=True)
    _, pb, _ = _prep(y_true, pred_b, clip=True)

    fn = (lambda t, p: float(np.sqrt(np.mean((p - t) ** 2)))) if metric == "rmse" else (
        lambda t, p: float(np.mean(np.abs(p - t)))
    )
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, yt.size, size=yt.size)
        diffs[i] = fn(yt[idx], pa[idx]) - fn(yt[idx], pb[idx])

    obs = fn(yt, pa) - fn(yt, pb)
    lo, hi = np.quantile(diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    return obs, float(lo), float(hi)


def mean_predictor_metrics(y_true, train_mean: float) -> dict:
    """Chỉ số của mốc dự đoán hằng số bằng trung bình tập Train."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.full_like(yt, float(train_mean))
    return {**compute_metrics(yt, yp, clip=True), "predictor": "mean"}


def build_model_summary(
    preds_df: pd.DataFrame,
    models: list[str],
    *,
    rmse_raw_by_model: Optional[dict] = None,
    param_counts: Optional[dict] = None,
    train_seconds: Optional[dict] = None,
    seconds_per_epoch: Optional[dict] = None,
    inference_seconds: Optional[dict] = None,
    baseline_name: str = "baseline",
    split_id: Optional[str] = None,
) -> pd.DataFrame:
    """Tổng hợp bảng model_summary.csv cho các mô hình có mặt trong preds_df."""
    y_true = preds_df["true_stars"].to_numpy(dtype=np.float64)
    rmse_raw_by_model = rmse_raw_by_model or {}
    param_counts = param_counts or {}
    train_seconds = train_seconds or {}
    seconds_per_epoch = seconds_per_epoch or {}
    inference_seconds = inference_seconds or {}

    rows = []
    for model in models:
        y_pred = preds_df[f"pred_{model}"].to_numpy(dtype=np.float64)
        m = compute_metrics(y_true, y_pred, clip=True)
        ps = per_star_metrics(y_true, y_pred, clip=True)
        rows.append({
            "model": model,
            "mae": m["mae"],
            "rmse": m["rmse"],
            "rmse_raw": rmse_raw_by_model.get(model, np.nan),
            "r2": m["r2"],
            "pearson": m["pearson"],
            "spearman": m["spearman"],
            "macro_mae": ps["macro_mae"],
            "train_seconds": train_seconds.get(model, np.nan),
            "seconds_per_epoch": seconds_per_epoch.get(model, np.nan),
            "params_total": param_counts.get(model, np.nan),
            "rmse_reduction_vs_baseline_pct": np.nan,
            "inference_seconds": inference_seconds.get(model, np.nan),
            "split_id": split_id,
        })

    df = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    base_rows = df.loc[df["model"] == baseline_name, "rmse"]
    if not base_rows.empty and float(base_rows.iloc[0]) > 0:
        base_rmse = float(base_rows.iloc[0])
        mask = ~df["model"].isin([baseline_name, "mean_predictor"])
        df.loc[mask, "rmse_reduction_vs_baseline_pct"] = 100.0 * (base_rmse - df.loc[mask, "rmse"]) / base_rmse
    return df


def save_model_summary(summary_df: pd.DataFrame, path) -> None:
    """Ghi model_summary.csv nguyên tử, tự tạo thư mục cha nếu thiếu."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        summary_df.to_csv(tmp_path, index=False, encoding="utf-8", float_format="%.6f", na_rep="")
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise