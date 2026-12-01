"""Xử lý dữ liệu Yelp: làm sạch, chia tập phân tầng 60k, head_tail và DataLoader (Dynamic Padding + Length Bucketing)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

SPLITS = ("train", "val", "test")
STARS = (1, 2, 3, 4, 5)
PARQUET_COLUMNS = ["review_id", "user_id", "business_id", "text", "stars"]

_MOJIBAKE_MAP = (
    ("â€™", "'"), ("â€˜", "'"), ("â€œ", '"'), ("â€\x9d", '"'),
    ("â€”", "-"), ("â€“", "-"), ("â€¦", "..."), ("â¿", '"'), ("â€", '"'),
)


def clean_noise(text: str) -> str:
    """Làm sạch nhiễu nhẹ ở runtime: URL, hashtag chữ, '... (more)', mojibake."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"(?<!\w)#[A-Za-z]\w*", "", text)  # giữ số thứ tự như #1, #2
    text = re.sub(r"\.\.\.\s*\(more\)", "", text)
    for bad, good in _MOJIBAKE_MAP:
        text = text.replace(bad, good)
    return " ".join(text.split())


def normalize_text(text: str, lowercase: bool = True) -> str:
    """Làm sạch nhiễu + chuẩn hóa NFC + (tùy chọn) hạ chữ thường."""
    cleaned = clean_noise(text)
    if lowercase:
        cleaned = cleaned.lower()
    return " ".join(unicodedata.normalize("NFC", cleaned.strip()).split())


def _parse_star(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value in STARS else None
    if isinstance(value, float) and value.is_integer():
        star = int(value)
        return star if star in STARS else None
    return None


def _allocate_counts(total: int, weights: Sequence[float]) -> list[int]:
    """Phân bổ số nguyên theo tỉ lệ (tổng đúng bằng total), ưu tiên phần dư lớn nhất."""
    quotas = [total * float(w) for w in weights]
    counts = [math.floor(q) for q in quotas]
    order = sorted(range(len(weights)), key=lambda i: (-(quotas[i] - counts[i]), i))
    for i in order[: total - sum(counts)]:
        counts[i] += 1
    return counts


def _iter_clean_rows(review_path: Path):
    """Đọc review.json theo từng dòng (không nạp hết vào RAM)."""
    with open(review_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            star = _parse_star(row.get("stars"))
            text = normalize_text(row.get("text", ""), lowercase=True)
            if star is None or not text:
                continue
            yield {
                "review_id": str(row["review_id"]),
                "user_id": str(row["user_id"]),
                "business_id": str(row["business_id"]),
                "text": text,
                "stars": star,
            }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_splits(
    review_path: str | Path,
    output_dir: str | Path,
    n_samples: int = 60000,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
    overwrite: bool = False,
) -> dict:
    """Lấy mẫu phân tầng 60k review, chia 70/15/15, lọc trùng text Val/Test vs Train."""
    review_path, output_dir = Path(review_path), Path(output_dir)
    if not overwrite and any((output_dir / f"{s}.parquet").exists() for s in SPLITS):
        raise FileExistsError(f"Đã có dữ liệu trong {output_dir}. Dùng overwrite=True để ghi đè.")

    rng = np.random.default_rng(seed)

    # Lượt 1: đếm phân phối sao gốc
    counts_by_star = {s: 0 for s in STARS}
    for row in _iter_clean_rows(review_path):
        counts_by_star[row["stars"]] += 1
    total_valid = sum(counts_by_star.values())
    if total_valid < n_samples:
        raise ValueError(f"Chỉ có {total_valid} review hợp lệ < n_samples={n_samples}")

    # Chọn vị trí mẫu phân tầng theo tỉ lệ sao gốc
    weights = [counts_by_star[s] / total_valid for s in STARS]
    sample_per_star = dict(zip(STARS, _allocate_counts(n_samples, weights)))
    chosen = {
        s: set(int(p) for p in rng.choice(counts_by_star[s], size=sample_per_star[s], replace=False))
        for s in STARS
    }

    # Lượt 2: trích đúng các dòng đã chọn
    seen = {s: 0 for s in STARS}
    rows_by_star = {s: [] for s in STARS}
    for row in _iter_clean_rows(review_path):
        s = row["stars"]
        if seen[s] in chosen[s]:
            rows_by_star[s].append(row)
        seen[s] += 1

    # Chia từng mức sao theo ratios
    split_rows = {sp: [] for sp in SPLITS}
    for s in STARS:
        rows = [rows_by_star[s][i] for i in rng.permutation(len(rows_by_star[s]))]
        pos = 0
        for sp, count in zip(SPLITS, _allocate_counts(len(rows), ratios)):
            split_rows[sp].extend(rows[pos : pos + count])
            pos += count

    # Loại review ở Val/Test có text trùng với Train
    train_texts = {r["text"] for r in split_rows["train"]}
    dup_removed = {}
    for sp in ("val", "test"):
        kept = [r for r in split_rows[sp] if r["text"] not in train_texts]
        dup_removed[sp] = len(split_rows[sp]) - len(kept)
        split_rows[sp] = kept

    output_dir.mkdir(parents=True, exist_ok=True)
    frames = {}
    for sp in SPLITS:
        rows = [split_rows[sp][i] for i in rng.permutation(len(split_rows[sp]))]
        df = pd.DataFrame(rows, columns=PARQUET_COLUMNS)
        df["stars"] = df["stars"].astype("int64")
        df.to_parquet(output_dir / f"{sp}.parquet", index=False)
        frames[sp] = df

    def _overlap(subset_ids, train_ids) -> float:
        sub = set(subset_ids)
        return len(sub & set(train_ids)) / len(sub) if sub else 0.0

    train_u, train_b = frames["train"]["user_id"], frames["train"]["business_id"]
    test_ids = sorted(frames["test"]["review_id"].tolist())
    now = datetime.now(timezone.utc)

    stats = {
        "split_id": hashlib.sha256("\n".join(test_ids).encode("utf-8")).hexdigest()[:12],
        "seed": seed,
        "data_version": f"yelp_{now.year:04d}_{now.month:02d}_{_file_sha256(review_path)[:8]}",
        "n_samples": n_samples,
        "train_size": len(frames["train"]),
        "val_size": len(frames["val"]),
        "test_size": len(frames["test"]),
        "stars_per_split": {
            sp: {str(s): int((frames[sp]["stars"] == s).sum()) for s in STARS} for sp in SPLITS
        },
        "stars_distribution_original": {str(s): counts_by_star[s] for s in STARS},
        "duplicate_text_removed": dup_removed,
        "user_id_overlap_rate": {
            "train_val": _overlap(frames["val"]["user_id"], train_u),
            "train_test": _overlap(frames["test"]["user_id"], train_u),
        },
        "business_id_overlap_rate": {
            "train_val": _overlap(frames["val"]["business_id"], train_b),
            "train_test": _overlap(frames["test"]["business_id"], train_b),
        },
        "created_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (output_dir / "split_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return stats


def _cut_head_tail(seq: Sequence[int], max_length: int) -> list[int]:
    """Giữ [BOS] + nửa đầu + nửa cuối + [EOS] nếu chuỗi vượt max_length."""
    seq = list(seq)
    if len(seq) <= max_length:
        return seq
    if max_length <= 2:
        return seq[:max_length]
    head_n = (max_length - 2) // 2
    tail_n = max_length - 2 - head_n
    return seq[:1] + seq[1 : 1 + head_n] + seq[len(seq) - 1 - tail_n : len(seq) - 1] + seq[-1:]


def encode_batch(
    texts: Sequence[str],
    tokenizer,
    *,
    max_length: int = 256,
    truncation_strategy: str = "tail",
    lowercase: bool = False,
) -> dict[str, torch.Tensor]:
    """Tokenize một batch với Dynamic Padding, dùng chung cho DataLoader và evaluate."""
    cleaned = [normalize_text(t, lowercase=lowercase) for t in texts]

    if truncation_strategy == "tail":
        enc = tokenizer(cleaned, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        return {"input_ids": enc["input_ids"].long(), "attention_mask": enc["attention_mask"].long()}

    if truncation_strategy != "head_tail":
        raise ValueError(f"truncation_strategy không hợp lệ: {truncation_strategy!r}")

    enc = tokenizer(cleaned, padding=False, truncation=False)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    pad_id = int(pad_id) if pad_id is not None else 0

    cut_ids = [_cut_head_tail(ids, max_length) for ids in enc["input_ids"]]
    cut_masks = [_cut_head_tail(m, max_length) for m in enc["attention_mask"]]
    target_len = max(1, max(len(ids) for ids in cut_ids))

    padded_ids = [ids + [pad_id] * (target_len - len(ids)) for ids in cut_ids]
    padded_masks = [m + [0] * (target_len - len(m)) for m in cut_masks]
    return {
        "input_ids": torch.tensor(padded_ids, dtype=torch.long),
        "attention_mask": torch.tensor(padded_masks, dtype=torch.long),
    }


class ReviewDataset(Dataset):
    """Dataset nhẹ lưu list Python để tránh overhead df.iloc ở mỗi bước."""

    def __init__(self, df: pd.DataFrame):
        self.texts = df["text"].astype(str).tolist()
        self.stars = df["stars"].astype(np.float32).tolist()
        self.review_ids = df["review_id"].astype(str).tolist()

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[str, float, str]:
        return self.texts[idx], self.stars[idx], self.review_ids[idx]


class BatchCollator:
    """Collate callable (picklable trên Windows) thực hiện Dynamic Padding theo batch."""

    def __init__(self, tokenizer, max_length: int = 256, truncation_strategy: str = "tail"):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.truncation_strategy = truncation_strategy

    def __call__(self, batch: list[tuple[str, float, str]]) -> dict:
        texts, stars, review_ids = zip(*batch)
        enc = encode_batch(
            texts,
            self.tokenizer,
            max_length=self.max_length,
            truncation_strategy=self.truncation_strategy,
            lowercase=False,
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": torch.tensor(stars, dtype=torch.float32),
            "review_id": list(review_ids),
        }


class LengthBucketBatchSampler(Sampler[list[int]]):
    """Gom các review có độ dài gần nhau vào cùng batch để giảm padding thừa ở max_length=512."""

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        *,
        shuffle: bool = True,
        mega_batch_mult: int = 50,
        seed: int = 42,
    ):
        self.lengths = [int(x) for x in lengths]
        self.batch_size = max(1, int(batch_size))
        self.shuffle = bool(shuffle)
        self.mega_batch_mult = max(1, int(mega_batch_mult))
        self.seed = int(seed)
        self._epoch = 0

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size) if self.lengths else 0

    def __iter__(self):
        n = len(self.lengths)
        if n == 0:
            return
        if not self.shuffle:
            # Sắp giảm dần theo độ dài: tối ưu tốc độ suy luận và phát hiện OOM ngay batch đầu
            order = sorted(range(n), key=lambda i: self.lengths[i], reverse=True)
            for pos in range(0, n, self.batch_size):
                yield order[pos : pos + self.batch_size]
            return

        rng = np.random.default_rng(self.seed + self._epoch)
        self._epoch += 1
        perm = rng.permutation(n).tolist()
        pool_size = self.batch_size * self.mega_batch_mult

        batches: list[list[int]] = []
        for start in range(0, n, pool_size):
            pool = perm[start : start + pool_size]
            pool.sort(key=lambda i: self.lengths[i], reverse=True)
            for pos in range(0, len(pool), self.batch_size):
                batches.append(pool[pos : pos + self.batch_size])

        for b_idx in rng.permutation(len(batches)).tolist():
            yield batches[b_idx]


def create_split_loader(
    parquet_path: str | Path,
    tokenizer,
    *,
    batch_size: int = 16,
    max_length: int = 256,
    truncation_strategy: str = "tail",
    shuffle: bool = False,
    bucket_by_length: bool = False,
    num_workers: int = 0,
    seed: int = 42,
) -> DataLoader:
    """Tạo DataLoader cho một file parquet đơn lẻ (hỗ trợ length-bucketed batching cho E2)."""
    df = pd.read_parquet(parquet_path)
    dataset = ReviewDataset(df)
    collate_fn = BatchCollator(tokenizer, max_length=max_length, truncation_strategy=truncation_strategy)

    if bucket_by_length:
        approx_lengths = [len(t.split()) for t in dataset.texts]
        batch_sampler = LengthBucketBatchSampler(
            approx_lengths, batch_size=batch_size, shuffle=shuffle, seed=seed
        )
        return DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=collate_fn,
        )

    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
        collate_fn=collate_fn,
    )


def create_dataloaders(
    data_dir: str | Path,
    tokenizer,
    *,
    batch_size: int = 16,
    max_length: int = 256,
    truncation_strategy: str = "tail",
    bucket_by_length: bool = False,
    num_workers: int = 0,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Tạo bộ ba (train_loader, val_loader, test_loader) từ data_dir."""
    data_dir = Path(data_dir)
    common = dict(
        batch_size=batch_size,
        max_length=max_length,
        truncation_strategy=truncation_strategy,
        bucket_by_length=bucket_by_length,
        num_workers=num_workers,
        seed=seed,
    )
    train_loader = create_split_loader(data_dir / "train.parquet", tokenizer, shuffle=True, **common)
    val_loader = create_split_loader(data_dir / "val.parquet", tokenizer, shuffle=False, **common)
    test_loader = create_split_loader(data_dir / "test.parquet", tokenizer, shuffle=False, **common)
    return train_loader, val_loader, test_loader