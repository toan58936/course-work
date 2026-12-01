"""Đánh giá tập Val/Test, gộp bảng dự đoán, xuất model_summary.csv và suy luận nhanh.

Ví dụ:
    python -m src.evaluate val  --checkpoint outputs/roberta_mse_saved/checkpoints/roberta_mse/best_model.pt --model roberta_mse --work-dir .
    python -m src.evaluate test --checkpoint checkpoints/roberta_v2/best_model.pt --model roberta_v2 --work-dir /kaggle/working
    python -m src.evaluate text --checkpoint checkpoints/roberta_v2/best_model.pt --text "Great food, slow service"
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
import warnings
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig, AutoTokenizer

from src import metrics
from src.config import BACKBONES
from src.data import create_split_loader, encode_batch
from src.model import build_model, build_tokenizer
from src.train import (
    _build_pred_frame,
    evaluate,
    get_device,
    load_checkpoint,
    resolve_fp16,
    resolve_split_id,
    write_atomic,
    write_json,
)


def load_trained_model(
    checkpoint_path: str | Path,
    device: str | torch.device = "auto",
    *,
    backbone_config=None,
) -> tuple[torch.nn.Module, dict]:
    """Dựng lại mô hình offline từ best_model.pt (tương thích cả Tầng 2 cũ và E5 có aux head)."""
    ckpt = load_checkpoint(checkpoint_path, map_location="cpu")
    run_config = ckpt.get("run_config")
    model_state = ckpt.get("model_state_dict")
    if run_config is None or model_state is None:
        raise ValueError(f"Checkpoint {checkpoint_path} thiếu run_config hoặc model_state_dict.")

    backbone = run_config.get("backbone")
    if backbone not in BACKBONES:
        raise ValueError(f"Backbone trong checkpoint không hợp lệ: {backbone!r}")

    if backbone_config is None and ckpt.get("backbone_config"):
        cfg_dict = dict(ckpt["backbone_config"])
        cfg_dict.pop("model_type", None)
        backbone_config = AutoConfig.for_model(BACKBONES[backbone]["model_type"], **cfg_dict)
    elif backbone_config is None:
        warnings.warn(
            f"Checkpoint {checkpoint_path} không có backbone_config; tải AutoConfig.from_pretrained.",
            UserWarning,
            stacklevel=2,
        )
        backbone_config = AutoConfig.from_pretrained(BACKBONES[backbone]["hf_name"])

    aux_cls_weight = float(run_config.get("aux_cls_weight", 0.0))
    aux_blend = float(run_config.get("aux_blend", 0.0))
    has_aux = (aux_cls_weight > 0.0) or any(k.startswith("cls_head.") for k in model_state)

    model = build_model(
        backbone,
        pooling=run_config.get("pooling", "mean"),
        dropout=float(run_config.get("dropout", 0.1)),
        pretrained=False,
        backbone_config=backbone_config,
        use_aux_cls=has_aux,
        aux_blend=aux_blend,
    )
    model.load_state_dict(model_state)
    dev = get_device(device) if isinstance(device, str) else device
    model.eval().to(dev)

    info = {
        "run_name": run_config.get("run_name", backbone),
        "backbone": backbone,
        "epoch": ckpt.get("epoch"),
        "val_rmse": ckpt.get("val_rmse"),
        "run_config": run_config,
    }
    return model, info


def predict_texts(
    texts: str | Sequence[str],
    model: torch.nn.Module,
    tokenizer,
    *,
    device: str | torch.device = "auto",
    max_length: int = 256,
    batch_size: int = 32,
    truncation_strategy: str = "tail",
    fp16: Optional[bool] = None,
    clip: bool = True,
    lowercase: bool = True,
) -> float | np.ndarray:
    """Suy luận điểm cho 1 chuỗi (-> float) hoặc danh sách chuỗi (-> np.ndarray)."""
    single = isinstance(texts, str)
    items = [texts] if single else list(texts)
    if not items:
        raise ValueError("Danh sách văn bản không được rỗng.")

    dev = get_device(device) if isinstance(device, str) else device
    use_fp16 = resolve_fp16(fp16, dev)
    autocast_ctx = torch.autocast("cuda", dtype=torch.float16) if use_fp16 else contextlib.nullcontext()

    was_training = model.training
    model.eval().to(dev)
    preds = []
    try:
        with torch.no_grad(), autocast_ctx:
            for i in range(0, len(items), batch_size):
                enc = encode_batch(
                    items[i : i + batch_size],
                    tokenizer,
                    max_length=max_length,
                    truncation_strategy=truncation_strategy,
                    lowercase=lowercase,
                )
                out = model(
                    input_ids=enc["input_ids"].to(dev),
                    attention_mask=enc["attention_mask"].to(dev),
                ).float().cpu().numpy()
                preds.append(out)
    finally:
        if was_training:
            model.train()

    arr = np.concatenate(preds) if preds else np.array([], dtype=np.float64)
    if clip:
        arr = metrics.clip_scores(arr)
    return float(arr[0]) if single else arr


def evaluate_split_run(
    checkpoint_path: str | Path,
    model_name: str,
    data_dir: str | Path,
    results_dir: str | Path,
    *,
    split: str = "test",
    batch_size: int = 32,
    device: str | torch.device = "auto",
    fp16: Optional[bool] = None,
    bucket_by_length: Optional[bool] = None,
    num_workers: int = 0,
    overwrite: bool = False,
    tokenizer=None,
) -> dict:
    """Nạp best_model.pt, chấm điểm trên val.parquet hoặc test.parquet và giữ đúng thứ tự review_id."""
    if split not in ("val", "test"):
        raise ValueError(f"split phải là 'val' hoặc 'test', nhận: {split!r}")

    preds_dir = Path(results_dir) / "preds"
    csv_path = preds_dir / f"{model_name}_{split}.csv"
    meta_path = preds_dir / f"{model_name}_{split}_meta.json"
    if csv_path.exists() and not overwrite:
        raise FileExistsError(f"Đã tồn tại {csv_path}. Truyền overwrite=True để ghi đè.")

    dev = get_device(device) if isinstance(device, str) else device
    use_fp16 = resolve_fp16(fp16, dev)
    model, info = load_trained_model(checkpoint_path, device=dev)

    run_cfg = info["run_config"]
    max_length = int(run_cfg.get("max_length", 256))
    strategy = run_cfg.get("truncation_strategy", "tail")
    use_bucket = bool(run_cfg.get("bucket_by_length", False)) if bucket_by_length is None else bool(bucket_by_length)
    tok = tokenizer or build_tokenizer(info["backbone"])

    parquet_path = Path(data_dir) / f"{split}.parquet"
    canonical_ids = pd.read_parquet(parquet_path, columns=["review_id"])["review_id"].astype(str).tolist()
    loader = create_split_loader(
        parquet_path,
        tok,
        batch_size=batch_size,
        max_length=max_length,
        truncation_strategy=strategy,
        shuffle=False,
        bucket_by_length=use_bucket,
        num_workers=num_workers,
    )

    t0 = time.time()
    res = evaluate(model, loader, dev, fp16=use_fp16)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    inference_seconds = float(time.time() - t0)

    split_id = resolve_split_id(data_dir) or resolve_split_id(run_cfg.get("data_dir"))
    df = _build_pred_frame(res, split_id, canonical_ids=canonical_ids)
    write_atomic(csv_path, lambda p: df.to_csv(p, index=False))

    eval_rmse = metrics.rmse(res["y_true"], res["y_pred_raw"], clip=True)
    eval_mae = metrics.mae(res["y_true"], res["y_pred_raw"], clip=True)
    eval_macro_mae = float(res["macro_mae"])
    meta = {
        "model": model_name,
        "split": split,
        "run_name": info["run_name"],
        "backbone": info["backbone"],
        "checkpoint_epoch": info["epoch"],
        "max_length": max_length,
        "truncation_strategy": strategy,
        "bucket_by_length": use_bucket,
        "aux_cls_weight": float(run_cfg.get("aux_cls_weight", 0.0)),
        "aux_blend": float(run_cfg.get("aux_blend", 0.0)),
        "n": len(df),
        "rmse": eval_rmse,
        "mae": eval_mae,
        "macro_mae": eval_macro_mae,
        "rmse_raw": metrics.rmse(res["y_true"], res["y_pred_raw"], clip=False),
        "inference_seconds": inference_seconds,
        "fp16": use_fp16,
        "device": str(dev),
        "split_id": split_id,
    }
    write_json(meta_path, meta)
    print(
        f"[{split.upper()}: {model_name}] RMSE={eval_rmse:.4f} | MAE={eval_mae:.4f} | "
        f"Macro-MAE={eval_macro_mae:.4f} | max_len={max_length} ({strategy}, bucket={use_bucket}) | {inference_seconds:.1f}s"
    )
    return meta


def evaluate_test_run(
    checkpoint_path: str | Path,
    model_name: str,
    data_dir: str | Path,
    results_dir: str | Path,
    *,
    batch_size: int = 32,
    device: str | torch.device = "auto",
    fp16: Optional[bool] = None,
    bucket_by_length: Optional[bool] = None,
    num_workers: int = 0,
    overwrite: bool = False,
    tokenizer=None,
) -> dict:
    """Wrapper tương thích ngược cho evaluate_split_run(..., split='test')."""
    return evaluate_split_run(
        checkpoint_path,
        model_name,
        data_dir,
        results_dir,
        split="test",
        batch_size=batch_size,
        device=device,
        fp16=fp16,
        bucket_by_length=bucket_by_length,
        num_workers=num_workers,
        overwrite=overwrite,
        tokenizer=tokenizer,
    )


def _count_tokens_bert(texts: list[str]) -> list[int]:
    """Đếm số token BERT không cắt (truncation=False) phục vụ Error Analysis."""
    tok = AutoTokenizer.from_pretrained("bert-base-uncased")
    enc = tok(texts, padding=False, truncation=False, add_special_tokens=True)
    return [len(ids) for ids in enc["input_ids"]]


def merge_test_predictions(
    model_names: Sequence[str],
    preds_dir: str | Path,
    test_parquet: str | Path,
    out_dir: str | Path,
    *,
    baseline_preds: Optional[str | Path | pd.DataFrame] = None,
    overwrite: bool = False,
    token_counter=None,
) -> pd.DataFrame:
    """Ghép dự đoán các mô hình (+ baseline) thành test_predictions.csv và bản _with_text.csv."""
    if not model_names:
        raise ValueError("model_names không được rỗng.")
    preds_dir, out_dir = Path(preds_dir), Path(out_dir)

    frames = [
        pd.read_csv(preds_dir / f"{name}_test.csv", dtype={"review_id": str, "split_id": str})
        for name in model_names
    ]
    ref_ids = frames[0]["review_id"].tolist()
    ref_true = frames[0]["true_stars"].to_numpy(dtype=np.int64)
    ref_split = frames[0]["split_id"].iloc[0]

    for name, df in zip(model_names, frames):
        if df["review_id"].tolist() != ref_ids:
            raise ValueError(f"{name}_test.csv lệch thứ tự hoặc tập review_id.")
        if not np.array_equal(df["true_stars"].to_numpy(dtype=np.int64), ref_true):
            raise ValueError(f"{name}_test.csv lệch nhãn true_stars.")
        sp = df["split_id"].iloc[0]
        if (pd.notna(sp) or pd.notna(ref_split)) and str(sp) != str(ref_split):
            raise ValueError(f"{name}_test.csv lệch split_id: {sp} != {ref_split}")

    test_df = pd.read_parquet(test_parquet, columns=["review_id", "text"])
    test_df["review_id"] = test_df["review_id"].astype(str)
    text_map = dict(zip(test_df["review_id"], test_df["text"]))
    texts_ordered = [text_map[rid] for rid in ref_ids]

    counter = token_counter or _count_tokens_bert
    out = pd.DataFrame({
        "review_id": ref_ids,
        "true_stars": ref_true,
        "n_tokens": counter(texts_ordered),
        "split_id": ref_split,
    })

    all_models = list(model_names)
    if baseline_preds is not None:
        base = (
            pd.read_csv(baseline_preds, dtype={"review_id": str})
            if isinstance(baseline_preds, (str, Path))
            else baseline_preds.copy()
        )
        base["review_id"] = base["review_id"].astype(str)
        if set(base["review_id"]) != set(ref_ids):
            raise ValueError("baseline_preds không khớp tập review_id với các mô hình Transformer.")
        base = base.set_index("review_id").loc[ref_ids].reset_index()
        out["pred_baseline"] = base["pred_baseline"].to_numpy(dtype=np.float64)
        all_models = ["baseline"] + all_models

    for name, df in zip(model_names, frames):
        out[f"pred_{name}"] = df["pred"].to_numpy(dtype=np.float64)
    for name in all_models:
        out[f"abs_err_{name}"] = (out["true_stars"] - out[f"pred_{name}"]).abs()

    out_csv = out_dir / "test_predictions.csv"
    out_text_csv = out_dir / "test_predictions_with_text.csv"
    if not overwrite and (out_csv.exists() or out_text_csv.exists()):
        raise FileExistsError(f"Đã tồn tại file dự đoán gộp trong {out_dir}. Truyền overwrite=True để ghi đè.")

    with_text = out.copy()
    with_text.insert(1, "text", texts_ordered)
    write_atomic(out_csv, lambda p: out.to_csv(p, index=False))
    write_atomic(out_text_csv, lambda p: with_text.to_csv(p, index=False))
    return out


def export_model_summary(
    preds_df: pd.DataFrame,
    model_runs: dict[str, str],
    results_dir: str | Path,
    out_path: str | Path,
    *,
    train_parquet: Optional[str | Path] = None,
    baseline_meta: Optional[dict] = None,
) -> pd.DataFrame:
    """Gom metadata các lần chạy + baseline + mean_predictor và ghi model_summary.csv."""
    results_dir = Path(results_dir)
    param_counts, train_sec, sec_per_ep, infer_sec, rmse_raw = {}, {}, {}, {}, {}
    split_id = str(preds_df["split_id"].iloc[0]) if "split_id" in preds_df.columns else None

    for model, run_name in model_runs.items():
        run_meta = json.loads((results_dir / "runs" / run_name / "run_meta.json").read_text(encoding="utf-8"))
        pred_meta = json.loads((results_dir / "preds" / f"{model}_test_meta.json").read_text(encoding="utf-8"))
        param_counts[model] = run_meta.get("n_params")
        train_sec[model] = run_meta.get("train_seconds")
        sec_per_ep[model] = run_meta.get("epoch_seconds_mean")
        infer_sec[model] = pred_meta.get("inference_seconds")
        rmse_raw[model] = pred_meta.get("rmse_raw")
        split_id = split_id or run_meta.get("split_id") or pred_meta.get("split_id")

    models = list(model_runs.keys())
    if "pred_baseline" in preds_df.columns:
        models = ["baseline"] + models
        bm = baseline_meta or {}
        param_counts["baseline"] = bm.get("params_total", np.nan)
        train_sec["baseline"] = bm.get("fit_seconds", bm.get("train_seconds", np.nan))
        infer_sec["baseline"] = bm.get("inference_seconds", np.nan)
        rmse_raw["baseline"] = bm.get("rmse_raw", np.nan)

    summary = metrics.build_model_summary(
        preds_df,
        models,
        rmse_raw_by_model=rmse_raw,
        param_counts=param_counts,
        train_seconds=train_sec,
        seconds_per_epoch=sec_per_ep,
        inference_seconds=infer_sec,
        baseline_name="baseline",
        split_id=split_id,
    )

    if train_parquet is not None:
        train_mean = float(pd.read_parquet(train_parquet, columns=["stars"])["stars"].mean())
        y_true = preds_df["true_stars"].to_numpy(dtype=np.float64)
        mp = metrics.mean_predictor_metrics(y_true, train_mean)
        mp_ps = metrics.per_star_metrics(y_true, np.full_like(y_true, train_mean), clip=True)
        mp_row = pd.DataFrame([{
            "model": "mean_predictor", "mae": mp["mae"], "rmse": mp["rmse"], "rmse_raw": mp["rmse_raw"],
            "r2": np.nan, "pearson": np.nan, "spearman": np.nan, "macro_mae": mp_ps["macro_mae"],
            "train_seconds": np.nan, "seconds_per_epoch": np.nan, "params_total": np.nan,
            "rmse_reduction_vs_baseline_pct": np.nan, "inference_seconds": np.nan, "split_id": split_id,
        }], columns=metrics.SUMMARY_COLUMNS)
        summary = pd.concat([mp_row, summary], ignore_index=True)

    metrics.save_model_summary(summary, out_path)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Đánh giá tập Val/Test hoặc suy luận nhanh bằng checkpoint")
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd_name, desc in (
        ("test", "Chạy đánh giá 1 checkpoint trên test.parquet"),
        ("val", "Chạy đánh giá 1 checkpoint trên val.parquet"),
    ):
        p = sub.add_parser(cmd_name, help=desc)
        p.add_argument("--checkpoint", required=True, help="Đường dẫn tới best_model.pt")
        p.add_argument("--model", required=True, help="Tên mô hình xuất ra (vd: roberta_mse, roberta_v2)")
        p.add_argument("--work-dir", default=".", help="Thư mục gốc chứa data/ và results/")
        p.add_argument("--data-dir", default=None, help="Ghi đè thư mục chứa val.parquet/test.parquet")
        p.add_argument("--results-dir", default=None, help="Ghi đè thư mục xuất results/")
        p.add_argument("--batch-size", type=int, default=32)
        p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
        p.add_argument("--bucket-by-length", action="store_true", help="Bật gom batch theo độ dài khi suy luận")
        p.add_argument("--overwrite", action="store_true")

    p_text = sub.add_parser("text", help="Suy luận thử 1 câu review")
    p_text.add_argument("--checkpoint", required=True, help="Đường dẫn tới best_model.pt")
    p_text.add_argument("--text", required=True, help="Nội dung review cần dự đoán")
    p_text.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")

    args = parser.parse_args(argv)
    if args.command in ("test", "val"):
        work = Path(args.work_dir)
        data_dir = Path(args.data_dir) if args.data_dir else work / "data"
        results_dir = Path(args.results_dir) if args.results_dir else work / "results"
        evaluate_split_run(
            args.checkpoint,
            args.model,
            data_dir,
            results_dir,
            split=args.command,
            batch_size=args.batch_size,
            device=args.device,
            bucket_by_length=True if args.bucket_by_length else None,
            overwrite=args.overwrite,
        )
        return 0

    model, info = load_trained_model(args.checkpoint, device=args.device)
    tok = build_tokenizer(info["backbone"])
    run_cfg = info["run_config"]
    score = predict_texts(
        args.text,
        model,
        tok,
        device=args.device,
        max_length=int(run_cfg.get("max_length", 256)),
        truncation_strategy=run_cfg.get("truncation_strategy", "tail"),
    )
    print(f"Model: {info['run_name']} ({info['backbone']}) | Dự đoán: {score:.3f}/5")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())