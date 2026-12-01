"""Chặng 0 (E6 Isotonic trên Val) & Bảng đối chứng Paired Bootstrap cho E1–E5.

Ví dụ:
    python scripts/eval_val_ablation.py e6 --val-csv results/preds/roberta_mse_val.csv --data-dir data
    python scripts/eval_val_ablation.py compare --base results/preds/roberta_mse_val.csv --cand results/preds/roberta_e1_head_tail_val.csv --data-dir data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def _macro_mae(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, dict[int, float]]:
    by_star = {s: float(np.mean(np.abs(y_pred[y_true == s] - s))) for s in (1, 2, 3, 4, 5)}
    return float(np.mean(list(by_star.values()))), by_star


def paired_bootstrap_rmse(
    y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> dict:
    """Delta = RMSE(B) - RMSE(A); âm nghĩa là B tốt hơn A."""
    rng = np.random.default_rng(seed)
    sq_a = (pred_a - y_true) ** 2
    sq_b = (pred_b - y_true) ** 2
    obs = float(np.sqrt(sq_b.mean()) - np.sqrt(sq_a.mean()))
    idx = rng.integers(0, len(y_true), size=(n_boot, len(y_true)))
    diffs = np.sqrt(sq_b[idx].mean(axis=1)) - np.sqrt(sq_a[idx].mean(axis=1))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    pval = float(np.mean(diffs >= 0.0)) if obs < 0 else float(np.mean(diffs <= 0.0))
    return {"delta": obs, "ci_low": float(lo), "ci_high": float(hi), "p_value": pval, "sig95": bool(hi < 0 or lo > 0)}


def _load_val_context(data_dir: Path) -> pd.DataFrame:
    val_df = pd.read_parquet(data_dir / "val.parquet", columns=["review_id", "business_id", "text"])
    train_biz = set(pd.read_parquet(data_dir / "train.parquet", columns=["business_id"])["business_id"].astype(str))
    val_df["review_id"] = val_df["review_id"].astype(str)
    val_df["seen_business"] = val_df["business_id"].astype(str).isin(train_biz)
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("roberta-base", use_fast=True)
        enc = tok(val_df["text"].astype(str).tolist(), add_special_tokens=True, truncation=False, verbose=False)
        val_df["token_len"] = [len(ids) for ids in enc["input_ids"]]
    except Exception:
        val_df["token_len"] = (val_df["text"].astype(str).str.split().str.len() * 1.30 + 2).round().astype(int)
    return val_df[["review_id", "seen_business", "token_len"]]


def print_comparison_report(
    base_df: pd.DataFrame, cand_df: pd.DataFrame, ctx_df: pd.DataFrame, base_name: str, cand_name: str
) -> None:
    m = (
        base_df[["review_id", "true_stars", "pred"]]
        .rename(columns={"pred": "pred_a"})
        .merge(cand_df[["review_id", "pred"]].rename(columns={"pred": "pred_b"}), on="review_id", how="inner")
        .merge(ctx_df, on="review_id", how="left")
    )
    y = m["true_stars"].to_numpy(dtype=np.float64)
    pa = m["pred_a"].to_numpy(dtype=np.float64)
    pb = m["pred_b"].to_numpy(dtype=np.float64)

    boot = paired_bootstrap_rmse(y, pa, pb)
    mmae_a, stars_a = _macro_mae(y, pa)
    mmae_b, stars_b = _macro_mae(y, pb)

    long_m = m["token_len"] > 256
    short_m = ~long_m
    seen_m = m["seen_business"]
    unseen_m = ~seen_m

    print(f"\n================ SO SÁNH VAL: {cand_name} vs {base_name} (n={len(m):,}) ================")
    print(f"• Val RMSE tổng       : {_rmse(y, pa):.4f} -> {_rmse(y, pb):.4f} (Δ={boot['delta']:+.4f}, 95% CI [{boot['ci_low']:+.4f}, {boot['ci_high']:+.4f}], p={boot['p_value']:.4f})")
    print(f"• Val Macro-MAE       : {mmae_a:.4f} -> {mmae_b:.4f} (Δ={mmae_b - mmae_a:+.4f})")
    print(f"• Nhóm ≤256 tokens    : {_rmse(y[short_m], pa[short_m]):.4f} -> {_rmse(y[short_m], pb[short_m]):.4f}")
    print(f"• Nhóm >256 tokens    : {_rmse(y[long_m], pa[long_m]):.4f} -> {_rmse(y[long_m], pb[long_m]):.4f} (n={int(long_m.sum())})")
    print(f"• Seen business       : {_rmse(y[seen_m], pa[seen_m]):.4f} -> {_rmse(y[seen_m], pb[seen_m]):.4f} (n={int(seen_m.sum())})")
    print(f"• Unseen business     : {_rmse(y[unseen_m], pa[unseen_m]):.4f} -> {_rmse(y[unseen_m], pb[unseen_m]):.4f} (n={int(unseen_m.sum())})")
    print("• MAE theo từng mức sao (Base -> Cand):")
    for s in (1, 2, 3, 4, 5):
        print(f"    {s}★: {stars_a[s]:.4f} -> {stars_b[s]:.4f} (Δ={stars_b[s] - stars_a[s]:+.4f})")

    if "pred_reg_raw" in cand_df.columns and "pred_cls_exp" in cand_df.columns:
        print("\n• Quét nhanh aux_blend trên Val (không cần train lại E5):")
        reg = cand_df.set_index("review_id").loc[m["review_id"], "pred_reg_raw"].to_numpy(dtype=np.float64)
        cls_e = cand_df.set_index("review_id").loc[m["review_id"], "pred_cls_exp"].to_numpy(dtype=np.float64)
        for beta in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0):
            blended = np.clip((1.0 - beta) * reg + beta * cls_e, 1.0, 5.0)
            bm_mae, _ = _macro_mae(y, blended)
            print(f"    aux_blend={beta:.1f} -> Val RMSE={_rmse(y, blended):.4f} | Macro-MAE={bm_mae:.4f}")


def run_e6_isotonic(val_csv: Path, data_dir: Path, n_splits: int = 5, seed: int = 42) -> None:
    base_df = pd.read_csv(val_csv, dtype={"review_id": str})
    ctx_df = _load_val_context(data_dir)

    x_raw = base_df["pred_raw"].to_numpy(dtype=np.float64)
    y = base_df["true_stars"].to_numpy(dtype=np.float64)
    oof_cal = np.empty_like(x_raw)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr_idx, va_idx in kf.split(x_raw):
        iso = IsotonicRegression(y_min=1.0, y_max=5.0, out_of_bounds="clip")
        iso.fit(x_raw[tr_idx], y[tr_idx])
        oof_cal[va_idx] = iso.predict(x_raw[va_idx])

    cand_df = base_df.copy()
    cand_df["pred"] = oof_cal
    print_comparison_report(base_df, cand_df, ctx_df, base_name=val_csv.stem, cand_name="E6_Isotonic_5Fold_OOF")


def main() -> int:
    parser = argparse.ArgumentParser(description="Đánh giá Val Ablation & E6 Isotonic")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_e6 = sub.add_parser("e6", help="Chạy E6 (5-fold OOF Isotonic Calibration trên Val)")
    p_e6.add_argument("--val-csv", required=True)
    p_e6.add_argument("--data-dir", default="data")

    p_cmp = sub.add_parser("compare", help="So sánh 2 file *_val.csv theo Paired Bootstrap + lát cắt")
    p_cmp.add_argument("--base", required=True)
    p_cmp.add_argument("--cand", required=True)
    p_cmp.add_argument("--data-dir", default="data")

    args = parser.parse_args()
    if args.cmd == "e6":
        run_e6_isotonic(Path(args.val_csv), Path(args.data_dir))
    else:
        base_df = pd.read_csv(args.base, dtype={"review_id": str})
        cand_df = pd.read_csv(args.cand, dtype={"review_id": str})
        ctx_df = _load_val_context(Path(args.data_dir))
        print_comparison_report(base_df, cand_df, ctx_df, Path(args.base).stem, Path(args.cand).stem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())