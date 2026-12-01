"""Kiến trúc hồi quy văn bản: Pretrained Transformer Encoder + Pooling + Linear(H -> 1) [+ Aux 5-class]."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from src.config import BACKBONES


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Masked mean pooling trên float32 để an toàn với fp16 và bất biến theo phần đệm."""
    hidden = last_hidden_state.float()
    mask = attention_mask.to(hidden.dtype).unsqueeze(-1)
    denom = mask.sum(dim=1).clamp(min=1.0)
    return (hidden * mask).sum(dim=1) / denom


def cls_pool(last_hidden_state: torch.Tensor) -> torch.Tensor:
    """Lấy vector token đầu tiên ([CLS] hoặc <s>) làm đại diện câu."""
    return last_hidden_state[:, 0]


class TextRegressor(nn.Module):
    """Transformer backbone (full fine-tune) + pooling + regression head [+ optional 5-class aux head]."""

    def __init__(
        self,
        backbone: nn.Module,
        pooling: str = "mean",
        dropout: float = 0.1,
        output_bias_init: Optional[float] = None,
        use_aux_cls: bool = False,
        aux_blend: float = 0.0,
    ):
        super().__init__()
        if pooling not in ("mean", "cls"):
            raise ValueError(f"pooling phải là 'mean' hoặc 'cls', nhận: {pooling!r}")
        self.backbone = backbone
        self.pooling = pooling
        self.dropout = nn.Dropout(dropout)
        hidden_size = backbone.config.hidden_size
        self.head = nn.Linear(hidden_size, 1)
        if output_bias_init is not None:
            with torch.no_grad():
                self.head.bias.fill_(float(output_bias_init))

        self.aux_blend = float(aux_blend) if use_aux_cls else 0.0
        if use_aux_cls:
            self.cls_head: Optional[nn.Linear] = nn.Linear(hidden_size, 5)
            self.register_buffer("star_values", torch.arange(1.0, 6.0, dtype=torch.float32))
        else:
            self.cls_head = None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        pooled = mean_pool(hidden, attention_mask) if self.pooling == "mean" else cls_pool(hidden)
        feat = self.dropout(pooled)
        reg = self.head(feat).squeeze(-1)

        if self.cls_head is None:
            return reg
        logits = self.cls_head(feat)
        if return_aux:
            return reg, logits
        if self.aux_blend > 0.0:
            probs = torch.softmax(logits.float(), dim=-1)
            cls_exp = (probs * self.star_values.to(probs.dtype)).sum(dim=-1)
            return (1.0 - self.aux_blend) * reg.float() + self.aux_blend * cls_exp
        return reg


def _backbone_spec(backbone: str) -> dict:
    if backbone not in BACKBONES:
        raise ValueError(f"backbone không hợp lệ: {backbone!r}. Chọn từ {sorted(BACKBONES)}")
    return BACKBONES[backbone]


def build_model(
    backbone: str = "bert",
    pooling: str = "mean",
    dropout: float = 0.1,
    *,
    pretrained: bool = True,
    backbone_config=None,
    output_bias_init: Optional[float] = None,
    use_aux_cls: bool = False,
    aux_blend: float = 0.0,
) -> TextRegressor:
    """Dựng TextRegressor cho bert / distilbert / roberta (bỏ pooler thừa nếu có)."""
    spec = _backbone_spec(backbone)
    extra = {"add_pooling_layer": False} if spec["drop_pooler"] else {}

    if pretrained:
        encoder = AutoModel.from_pretrained(spec["hf_name"], **extra)
    else:
        cfg = backbone_config or AutoConfig.from_pretrained(spec["hf_name"])
        encoder = AutoModel.from_config(cfg, **extra)

    return TextRegressor(
        encoder,
        pooling=pooling,
        dropout=dropout,
        output_bias_init=output_bias_init,
        use_aux_cls=use_aux_cls,
        aux_blend=aux_blend,
    )


def build_tokenizer(backbone: str = "bert"):
    """Tải tokenizer đồng bộ với checkpoint pretrained."""
    return AutoTokenizer.from_pretrained(_backbone_spec(backbone)["hf_name"])


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Đếm tổng số tham số (hoặc chỉ tham số requires_grad)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)