"""Huấn luyện mô hình hồi quy Transformer: tiện ích nền, train/eval, checkpoint/resume và CLI.

Ví dụ:
    python -m src.train --preset bert --work-dir /kaggle/working
    python -m src.train --preset roberta_v2 --work-dir /kaggle/working --set epochs=3 --overwrite
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import get_linear_schedule_with_warmup

from src import metrics
from src.config import PRESETS, TrainConfig, get_config
from src.data import create_split_loader
from src.model import build_model, build_tokenizer, count_parameters


# ---------------- Tiện ích nền tảng ----------------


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
    """Ghi qua file tạm .tmp cùng thư mục rồi os.replace; lỗi thì dọn file tạm."""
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


# ---------------- Loss, Optimizer & Scheduler ----------------


def build_loss(name: str = "huber", delta: float = 1.0) -> nn.Module:
    if name == "huber":
        return nn.HuberLoss(delta=float(delta))
    if name == "mse":
        return nn.MSELoss()
    raise ValueError(f"loss phải là 'huber' hoặc 'mse', nhận: {name!r}")


def build_optimizer_and_scheduler(
    model: nn.Module, lr: float, weight_decay: float, total_steps: int, warmup_ratio: float
):
    """AdamW (tắt weight decay cho tham số ndim <= 1) + lịch tuyến tính có warmup."""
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


# ---------------- Vòng lặp 1 Epoch & Đánh giá ----------------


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
) -> dict:
    """Huấn luyện 1 epoch với fp16 + gradient accumulation chính xác cả batch dư cuối."""
    model.train()
    device = torch.device(device)
    use_fp16 = scaler is not None or resolve_fp16(fp16, device)
    autocast_ctx = torch.autocast("cuda", dtype=torch.float16) if use_fp16 else contextlib.nullcontext()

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
            preds = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = loss_fn(preds.float(), labels)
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