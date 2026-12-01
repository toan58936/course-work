from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import time
import warnings
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from transformers import get_linear_schedule_with_warmup

from src import metrics
from src.config import PRESETS, TrainConfig, get_config
from src.data import create_split_loader
from src.model import build_model, build_tokenizer, count_parameters


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(prefer: str = "auto") -> torch.device:
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Yêu cầu device='cuda' nhưng máy không có CUDA.")
        return torch.device("cuda")
    if prefer == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"device phải thuộc {{auto, cpu, cuda}}, nhận: {prefer!r}")


def resolve_fp16(fp16: Optional[bool], device: torch.device) -> bool:
    if fp16 is None:
        return device.type == "cuda"
    if fp16 and device.type != "cuda":
        warnings.warn("fp16=True trên CPU; tự động tắt fp16.", UserWarning, stacklevel=2)
        return False
    return bool(fp16)


def write_atomic(path: str | Path, write_fn: Callable[[str], None]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        write_fn(str(tmp_path))
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def write_json(path: str | Path, payload: dict) -> None:
    write_atomic(
        path,
        lambda p: Path(p).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"),
    )


def save_checkpoint(path: str | Path, state: dict) -> None:
    write_atomic(path, lambda p: torch.save(state, p))


def load_checkpoint(path: str | Path, map_location="cpu") -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {path}")
    return torch.load(path, map_location=map_location, weights_only=True)


def resolve_split_id(data_dir: str | Path | None) -> Optional[str]:
    if not data_dir:
        return None
    stats_path = Path(data_dir) / "split_stats.json"
    if not stats_path.exists():
        return None
    try:
        sid = json.loads(stats_path.read_text(encoding="utf-8")).get("split_id")
        return str(sid) if sid is not None else None
    except Exception:
        return None


def _make_grad_scaler():
    return torch.amp.GradScaler("cuda") if hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler()


def build_loss(name: str = "huber", delta: float = 1.0) -> nn.Module:
    if name == "huber":
        return nn.HuberLoss(delta=float(delta))
    if name == "mse":
        return nn.MSELoss()
    raise ValueError(f"loss phải là 'huber' hoặc 'mse', nhận: {name!r}")


def build_optimizer_and_scheduler(
    model: nn.Module, lr: float, weight_decay: float, total_steps: int, warmup_ratio: float
):
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (no_decay if p.ndim <= 1 else decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=math.ceil(warmup_ratio * total_steps), num_training_steps=total_steps
    )
    return optimizer, scheduler


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer,
    scheduler,
    loss_fn: nn.Module,
    device: torch.device,
    *,
    scaler=None,
    fp16: bool = True,
    grad_clip: Optional[float] = 1.0,
    log_every: int = 250,
    epoch: int = 1,
    gradient_accumulation_steps: int = 1,
    aux_cls_weight: float = 0.0,
) -> dict:
    model.train()
    device = torch.device(device)
    use_fp16 = scaler is not None or resolve_fp16(fp16, device)
    autocast_ctx = torch.autocast("cuda", dtype=torch.float16) if use_fp16 else contextlib.nullcontext()
    use_aux = float(aux_cls_weight) > 0.0

    num_batches = len(loader)
    accum_steps = max(1, int(gradient_accumulation_steps))
    optimizer.zero_grad(set_to_none=True)
    total_loss, total_samples, t0 = 0.0, 0, time.time()

    for step, batch in enumerate(loader, start=1):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        n = int(labels.shape[0])

        with autocast_ctx:
            if use_aux:
                preds, logits = model(input_ids=input_ids, attention_mask=attention_mask, return_aux=True)
            else:
                preds = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = None

        loss = loss_fn(preds.float(), labels)
        if use_aux and logits is not None:
            cls_targets = (labels.round().long() - 1).clamp(0, 4)
            loss = loss + float(aux_cls_weight) * F.cross_entropy(logits.float(), cls_targets)

        loss_val = float(loss.item())
        if not math.isfinite(loss_val):
            raise FloatingPointError(f"Loss không hữu hạn ({loss_val}) tại epoch {epoch}, step {step}")

        window_start = ((step - 1) // accum_steps) * accum_steps
        scaled_loss = loss / min(accum_steps, num_batches - window_start)
        (scaler.scale(scaled_loss) if scaler is not None else scaled_loss).backward()

        if step % accum_steps == 0 or step == num_batches:
            skipped = False
            if scaler is not None:
                scaler.unscale_(optimizer)
                if grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                skipped = scaler.get_scale() < scale_before
            else:
                if grad_clip:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            if not skipped:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += loss_val * n
        total_samples += n
        if log_every and (step % log_every == 0 or step == num_batches):
            avg_loss = total_loss / max(1, total_samples)
            lr_now = scheduler.get_last_lr()[0] if scheduler is not None else optimizer.param_groups[0]["lr"]
            print(f"  [Epoch {epoch} | Step {step}/{num_batches}] loss={avg_loss:.4f} | lr={lr_now:.2e} | {time.time() - t0:.1f}s")

    return {"loss": float(total_loss / max(1, total_samples)), "seconds": float(time.time() - t0)}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    device: torch.device,
    *,
    loss_fn: Optional[nn.Module] = None,
    fp16: bool = True,
) -> dict:
    model.eval()
    device = torch.device(device)
    use_fp16 = resolve_fp16(fp16, device)
    autocast_ctx = torch.autocast("cuda", dtype=torch.float16) if use_fp16 else contextlib.nullcontext()

    raw_model = model.module if isinstance(model, nn.DataParallel) else model
    has_aux = getattr(raw_model, "cls_head", None) is not None
    aux_blend = float(getattr(raw_model, "aux_blend", 0.0)) if has_aux else 0.0
    star_vals = torch.arange(1.0, 6.0, device=device, dtype=torch.float32) if has_aux else None

    all_ids: list[str] = []
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    all_reg: list[np.ndarray] = []
    all_cls_exp: list[np.ndarray] = []
    total_loss, total_samples = 0.0, 0

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with autocast_ctx:
            if has_aux:
                reg, logits = model(input_ids=input_ids, attention_mask=attention_mask, return_aux=True)
            else:
                reg = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = None

        reg_f = reg.float()
        if has_aux and logits is not None:
            probs = torch.softmax(logits.float(), dim=-1)
            cls_exp_f = (probs * star_vals).sum(dim=-1)
            preds_f = (1.0 - aux_blend) * reg_f + aux_blend * cls_exp_f
            all_reg.append(reg_f.cpu().numpy())
            all_cls_exp.append(cls_exp_f.cpu().numpy())
        else:
            preds_f = reg_f

        if loss_fn is not None:
            total_loss += float(loss_fn(preds_f, labels).item()) * int(labels.shape[0])
            total_samples += int(labels.shape[0])
        all_ids.extend(batch["review_id"])
        all_true.append(labels.cpu().numpy())
        all_pred.append(preds_f.cpu().numpy())

    y_true = np.concatenate(all_true) if all_true else np.array([], dtype=np.float32)
    y_pred_raw = np.concatenate(all_pred) if all_pred else np.array([], dtype=np.float32)
    per_star = metrics.per_star_metrics(y_true, y_pred_raw, clip=True)
    out = {
        "review_id": all_ids,
        "y_true": y_true,
        "y_pred_raw": y_pred_raw,
        "rmse": float(metrics.rmse(y_true, y_pred_raw, clip=True)),
        "mae": float(metrics.mae(y_true, y_pred_raw, clip=True)),
        "macro_mae": float(per_star["macro_mae"]),
    }
    if has_aux and all_reg:
        out["y_pred_reg_raw"] = np.concatenate(all_reg)
        out["y_pred_cls_exp"] = np.concatenate(all_cls_exp)
    if loss_fn is not None:
        out["loss"] = float(total_loss / max(1, total_samples))
    return out


def _build_pred_frame(res: dict, split_id: Optional[str], canonical_ids: Optional[list[str]] = None) -> pd.DataFrame:
    data = {
        "review_id": res["review_id"],
        "true_stars": res["y_true"].astype(int),
        "pred_raw": res["y_pred_raw"],
        "pred": metrics.clip_scores(res["y_pred_raw"]),
        "split_id": split_id,
    }
    if "y_pred_reg_raw" in res and "y_pred_cls_exp" in res:
        data["pred_reg_raw"] = res["y_pred_reg_raw"]
        data["pred_cls_exp"] = res["y_pred_cls_exp"]
    df = pd.DataFrame(data)
    if canonical_ids is not None:
        df = df.set_index("review_id").loc[canonical_ids].reset_index()
    return df


def fit(cfg: TrainConfig, *, overwrite: bool = False, resume: bool = False) -> dict:
    ckpt_dir = Path(cfg.checkpoint_dir) / cfg.run_name
    run_dir = Path(cfg.results_dir) / "runs" / cfg.run_name
    preds_dir = Path(cfg.results_dir) / "preds"
    best_ckpt_path = ckpt_dir / "best_model.pt"
    last_ckpt_path = ckpt_dir / "last_model.pt"

    if best_ckpt_path.exists() and not overwrite and not resume:
        raise FileExistsError(f"Đã tồn tại {best_ckpt_path}. Dùng --overwrite hoặc --resume.")

    set_seed(cfg.seed)
    dev = get_device(cfg.device)
    use_fp16 = resolve_fp16(cfg.fp16, dev)
    split_id = resolve_split_id(cfg.data_dir)

    if cfg.output_bias_init == "train_mean":
        train_stars = pd.read_parquet(Path(cfg.data_dir) / "train.parquet", columns=["stars"])["stars"]
        bias_init = float(train_stars.mean())
    elif cfg.output_bias_init is not None:
        bias_init = float(cfg.output_bias_init)
    else:
        bias_init = None

    val_parquet = Path(cfg.data_dir) / "val.parquet"
    val_canonical_ids = pd.read_parquet(val_parquet, columns=["review_id"])["review_id"].astype(str).tolist()

    tok = build_tokenizer(cfg.backbone)
    train_loader = create_split_loader(
        Path(cfg.data_dir) / "train.parquet",
        tok,
        batch_size=cfg.batch_size,
        max_length=cfg.max_length,
        truncation_strategy=cfg.truncation_strategy,
        shuffle=True,
        bucket_by_length=cfg.bucket_by_length,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
    )
    val_loader = create_split_loader(
        val_parquet,
        tok,
        batch_size=cfg.batch_size * 2,
        max_length=cfg.max_length,
        truncation_strategy=cfg.truncation_strategy,
        shuffle=False,
        bucket_by_length=cfg.bucket_by_length,
        num_workers=cfg.num_workers,
        seed=cfg.seed,
    )

    base_model = build_model(
        cfg.backbone,
        pooling=cfg.pooling,
        dropout=cfg.dropout,
        pretrained=True,
        output_bias_init=bias_init,
        use_aux_cls=(cfg.aux_cls_weight > 0.0),
        aux_blend=cfg.aux_blend,
    )
    n_params = int(count_parameters(base_model))
    base_model.to(dev)
    n_gpus = torch.cuda.device_count() if dev.type == "cuda" else 0
    model = nn.DataParallel(base_model) if n_gpus > 1 else base_model

    updates_per_epoch = math.ceil(len(train_loader) / max(1, cfg.gradient_accumulation_steps))
    total_steps = updates_per_epoch * cfg.epochs
    optimizer, scheduler = build_optimizer_and_scheduler(
        model, cfg.lr, cfg.weight_decay, total_steps, cfg.warmup_ratio
    )
    loss_fn = build_loss(cfg.loss, cfg.huber_delta)
    scaler = _make_grad_scaler() if use_fp16 else None

    start_epoch = 1
    best_val_rmse = float("inf")
    best_val_macro_mae = float("inf")
    best_epoch = 0
    history: list[dict] = []

    if resume and last_ckpt_path.exists():
        ckpt = load_checkpoint(last_ckpt_path, map_location="cpu")
        base_model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if scaler is not None and ckpt.get("scaler_state_dict"):
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_rmse = float(ckpt.get("best_val_rmse", float("inf")))
        best_val_macro_mae = float(ckpt.get("best_val_macro_mae", float("inf")))
        best_epoch = int(ckpt.get("best_epoch", 0))
        history = list(ckpt.get("history", []))

    print(
        f"=== TRAIN {cfg.run_name} ({cfg.backbone}) | max_len={cfg.max_length} ({cfg.truncation_strategy}) | "
        f"loss={cfg.loss} | aux={cfg.aux_cls_weight}/{cfg.aux_blend} | bucket={cfg.bucket_by_length} | "
        f"batch={cfg.batch_size}x{cfg.gradient_accumulation_steps} | ep={cfg.epochs} | gpus={n_gpus} ==="
    )

    for epoch in range(start_epoch, cfg.epochs + 1):
        tr = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            loss_fn,
            dev,
            scaler=scaler,
            fp16=use_fp16,
            grad_clip=cfg.grad_clip,
            log_every=cfg.log_every,
            epoch=epoch,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            aux_cls_weight=cfg.aux_cls_weight,
        )
        va = evaluate(model, val_loader, dev, loss_fn=loss_fn, fp16=use_fp16)
        ep_row = {
            "epoch": int(epoch),
            "train_loss": float(tr["loss"]),
            "val_loss": float(va["loss"]),
            "val_rmse": float(va["rmse"]),
            "val_mae": float(va["mae"]),
            "val_macro_mae": float(va["macro_mae"]),
            "epoch_seconds": float(tr["seconds"]),
        }
        history.append(ep_row)
        print(
            f"[{cfg.run_name}] Epoch {epoch}/{cfg.epochs} | train_loss={tr['loss']:.4f} | "
            f"val_rmse={va['rmse']:.4f} | val_mae={va['mae']:.4f} | macro_mae={va['macro_mae']:.4f} | {tr['seconds']:.1f}s"
        )

        is_best = va["rmse"] < best_val_rmse
        if is_best:
            best_val_rmse = float(va["rmse"])
            best_val_macro_mae = float(va["macro_mae"])
            best_epoch = int(epoch)

        ckpt_state = {
            "epoch": int(epoch),
            "best_epoch": int(best_epoch),
            "best_val_rmse": float(best_val_rmse),
            "best_val_macro_mae": float(best_val_macro_mae),
            "val_rmse": float(va["rmse"]),
            "val_mae": float(va["mae"]),
            "val_macro_mae": float(va["macro_mae"]),
            "run_config": json.loads(json.dumps(cfg.to_dict())),
            "backbone_config": json.loads(json.dumps(base_model.backbone.config.to_dict())),
            "model_state_dict": {k: v.cpu() for k, v in base_model.state_dict().items()},
        }
        if is_best:
            save_checkpoint(best_ckpt_path, ckpt_state)
            val_df = _build_pred_frame(va, split_id, canonical_ids=val_canonical_ids)
            write_atomic(preds_dir / f"{cfg.run_name}_val.csv", lambda p: val_df.to_csv(p, index=False))
            write_json(
                preds_dir / f"{cfg.run_name}_val_meta.json",
                {
                    "model": cfg.run_name,
                    "split": "val",
                    "checkpoint_epoch": int(epoch),
                    "rmse": float(va["rmse"]),
                    "mae": float(va["mae"]),
                    "macro_mae": float(va["macro_mae"]),
                    "rmse_raw": float(metrics.rmse(va["y_true"], va["y_pred_raw"], clip=False)),
                    "split_id": split_id,
                },
            )
            print(f"  -> Saved new best_model.pt + {cfg.run_name}_val.csv (val_rmse={best_val_rmse:.4f})")

        last_state = {
            **ckpt_state,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "history": history,
        }
        save_checkpoint(last_ckpt_path, last_state)

    train_seconds = float(sum(r["epoch_seconds"] for r in history))
    epoch_seconds_mean = float(np.mean([r["epoch_seconds"] for r in history])) if history else 0.0
    run_meta = {
        "run_name": cfg.run_name,
        "backbone": cfg.backbone,
        "n_params": n_params,
        "best_epoch": best_epoch,
        "best_val_rmse": best_val_rmse,
        "best_val_macro_mae": best_val_macro_mae,
        "train_seconds": train_seconds,
        "epoch_seconds_mean": epoch_seconds_mean,
        "split_id": split_id,
        "run_config": cfg.to_dict(),
        "history": history,
    }
    write_json(run_dir / "run_meta.json", run_meta)
    return run_meta


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình hồi quy Transformer trên Yelp")
    parser.add_argument("--preset", default="bert", choices=sorted(PRESETS))
    parser.add_argument("--work-dir", default=".")
    parser.add_argument("--set", dest="overrides", action="append", nargs="+", default=[])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    overrides = {}
    for group in args.overrides:
        for item in group:
            if "=" not in item:
                raise ValueError(f"--set phải có dạng key=value, nhận: {item!r}")
            k, v = item.split("=", 1)
            overrides[k] = v

    cfg = get_config(preset=args.preset, work_dir=args.work_dir, overrides=overrides)
    fit(cfg, overwrite=args.overwrite, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())