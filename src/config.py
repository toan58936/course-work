"""Cấu hình huấn luyện tập trung (@dataclass + PRESETS), thay thế toàn bộ file YAML."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

BACKBONES = {
    "bert": {"hf_name": "bert-base-uncased", "model_type": "bert", "drop_pooler": True},
    "distilbert": {"hf_name": "distilbert-base-uncased", "model_type": "distilbert", "drop_pooler": False},
    "roberta": {"hf_name": "roberta-base", "model_type": "roberta", "drop_pooler": True},
}

PRESETS: dict[str, dict[str, Any]] = {
    "smoke": {"run_name": "smoke_bert", "backbone": "bert", "epochs": 1, "batch_size": 8, "log_every": 1},
    "short": {"run_name": "short_bert", "backbone": "bert", "epochs": 1},
    "bert": {"run_name": "bert", "backbone": "bert", "loss": "huber"},
    "bert_mse": {"run_name": "bert_mse", "backbone": "bert", "loss": "mse"},
    "distilbert": {"run_name": "distilbert", "backbone": "distilbert", "loss": "huber"},
    "roberta": {"run_name": "roberta", "backbone": "roberta", "loss": "huber"},
    "roberta_mse": {"run_name": "roberta_mse", "backbone": "roberta", "loss": "mse"},
    # Bộ Ablation đơn biến (mỗi preset chỉ đổi 1 thành phần so với roberta_mse)
    "roberta_e1": {
        "run_name": "roberta_e1_head_tail",
        "backbone": "roberta",
        "loss": "mse",
        "truncation_strategy": "head_tail",
    },
    "roberta_e2": {
        "run_name": "roberta_e2_len512",
        "backbone": "roberta",
        "loss": "mse",
        "max_length": 512,
        "truncation_strategy": "head_tail",
        "batch_size": 8,
        "gradient_accumulation_steps": 2,
        "bucket_by_length": True,
    },
    "roberta_e3": {
        "run_name": "roberta_e3_ep5",
        "backbone": "roberta",
        "loss": "mse",
        "epochs": 5,
    },
    "roberta_e4": {
        "run_name": "roberta_e4_huber",
        "backbone": "roberta",
        "loss": "huber",
        "huber_delta": 1.0,
    },
    "roberta_e5": {
        "run_name": "roberta_e5_aux_cls",
        "backbone": "roberta",
        "loss": "mse",
        "aux_cls_weight": 0.2,
        "aux_blend": 0.3,
    },
    "roberta_v2": {
        "run_name": "roberta_v2",
        "backbone": "roberta",
        "loss": "huber",
        "max_length": 512,
        "batch_size": 8,
        "gradient_accumulation_steps": 2,
        "epochs": 5,
        "truncation_strategy": "head_tail",
        "bucket_by_length": True,
    },
}


@dataclass
class TrainConfig:
    backbone: str = "bert"
    run_name: str = ""
    pooling: str = "mean"
    dropout: float = 0.1
    output_bias_init: str | float | None = "train_mean"

    loss: str = "huber"
    huber_delta: float = 1.0
    aux_cls_weight: float = 0.0   # E5: > 0 kích hoạt đầu phân loại phụ 5 lớp (reg + λ·CE)
    aux_blend: float = 0.0        # E5: tỉ trọng trộn (1-β)·reg + β·E[stars|cls]
    seed: int = 42

    max_length: int = 256
    truncation_strategy: str = "tail"
    bucket_by_length: bool = False  # E2: gom batch theo độ dài để giảm padding thừa ở 512
    batch_size: int = 16
    gradient_accumulation_steps: int = 1
    epochs: int = 3

    lr: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    grad_clip: Optional[float] = 1.0
    fp16: bool = True

    num_workers: int = 0
    device: str = "auto"
    log_every: int = 250

    work_dir: str = "."
    data_dir: Optional[str] = None
    checkpoint_dir: Optional[str] = None
    results_dir: Optional[str] = None

    def __post_init__(self) -> None:
        if self.backbone not in BACKBONES:
            raise ValueError(f"backbone không hợp lệ: {self.backbone!r}. Chọn từ {sorted(BACKBONES)}")
        if self.pooling not in ("mean", "cls"):
            raise ValueError(f"pooling phải là 'mean' hoặc 'cls', nhận: {self.pooling!r}")
        if self.loss not in ("huber", "mse"):
            raise ValueError(f"loss phải là 'huber' hoặc 'mse', nhận: {self.loss!r}")
        if self.truncation_strategy not in ("tail", "head_tail"):
            raise ValueError(f"truncation_strategy phải là 'tail' hoặc 'head_tail', nhận: {self.truncation_strategy!r}")
        if self.epochs < 1 or self.batch_size < 1 or self.max_length < 1 or self.gradient_accumulation_steps < 1:
            raise ValueError("epochs, batch_size, max_length và gradient_accumulation_steps phải >= 1")
        if self.lr <= 0 or not (0.0 <= self.warmup_ratio < 1.0) or not (0.0 <= self.dropout < 1.0):
            raise ValueError("lr > 0, warmup_ratio và dropout phải thuộc [0, 1)")
        if self.aux_cls_weight < 0.0 or not (0.0 <= self.aux_blend <= 1.0):
            raise ValueError("aux_cls_weight >= 0 và aux_blend phải thuộc [0, 1]")
        if self.aux_blend > 0.0 and self.aux_cls_weight == 0.0:
            raise ValueError("aux_blend > 0 yêu cầu aux_cls_weight > 0 để huấn luyện đầu phân loại phụ")

        if not self.run_name:
            self.run_name = self.backbone
        base = Path(self.work_dir)
        self.data_dir = self.data_dir or str(base / "data")
        self.checkpoint_dir = self.checkpoint_dir or str(base / "checkpoints")
        self.results_dir = self.results_dir or str(base / "results")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_override(raw: str) -> Any:
    val = raw.strip()
    low = val.lower()
    if low in ("none", "null"):
        return None
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def get_config(
    preset: str = "bert",
    work_dir: str = ".",
    overrides: Optional[dict[str, Any]] = None,
) -> TrainConfig:
    """Tạo TrainConfig từ preset có sẵn, áp dụng work_dir và các tham số ghi đè."""
    if preset not in PRESETS:
        raise ValueError(f"Preset không tồn tại: {preset!r}. Chọn từ {sorted(PRESETS)}")
    params: dict[str, Any] = {**PRESETS[preset], "work_dir": work_dir}
    valid_fields = set(TrainConfig.__dataclass_fields__)
    for key, val in (overrides or {}).items():
        if key not in valid_fields:
            raise ValueError(f"Tham số cấu hình không hợp lệ: {key!r}")
        params[key] = _parse_override(val) if isinstance(val, str) else val
    return TrainConfig(**params)