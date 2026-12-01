"""RoBERTa-v2 · Yelp Star Rating Regression: dashboard đánh giá và suy luận (Streamlit).

Chạy:  streamlit run app.py
Biến môi trường tùy chọn: ROBERTA_V2_EXPORT_DIR, ROBERTA_V2_REPO_DIR
"""

import csv
import io
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

DEFAULT_EXPORT_DIR = Path(r"D:\DEEP LEARNING\course work\outputs\roberta_v2_results_for_app")
DEFAULT_REPO_DIR = Path(r"D:\DEEP LEARNING\course work")
DEFAULT_MAX_LEN = 512
DEFAULT_BACKBONE = "roberta-base"
GOAL_RMSE = 0.65
MAX_BATCH = 2000

st.set_page_config(page_title="RoBERTa-v2 · Yelp Star Rating", page_icon="⭐", layout="wide")
st.markdown(
    """<style>
    .block-container{padding-top:1.6rem;max-width:1400px}
    [data-testid="stMetric"]{background:var(--secondary-background-color);border:1px solid rgba(128,128,128,.25);
      border-radius:12px;padding:12px 16px}
    </style>""",
    unsafe_allow_html=True,
)


# ---------------- Mô hình & suy luận ----------------
class FallbackTextRegressor(nn.Module):
    """Chỉ dùng khi không import được src.model. Tên tham số (backbone, head) khớp TextRegressor."""

    def __init__(self, hf_name: str = DEFAULT_BACKBONE, dropout: float = 0.1, pooling: str = "mean"):
        super().__init__()
        self.pooling = pooling
        self.backbone = AutoModel.from_pretrained(hf_name)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.backbone.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        if self.pooling == "cls":
            pooled = h[:, 0]
        else:
            m = attention_mask.unsqueeze(-1).float()
            pooled = (h * m).sum(1) / torch.clamp(m.sum(1), min=1e-6)
        return self.head(self.drop(pooled)).squeeze(-1)


def head_tail_encode(tokenizer, text: str, max_length: int):
    """Trả về (input_ids, truncated). Giữ nửa đầu + nửa cuối khi vượt giới hạn."""
    raw = tokenizer.encode(text, add_special_tokens=False)
    budget = max(4, max_length - 2)
    bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.cls_token_id
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.sep_token_id
    truncated = len(raw) > budget
    if truncated:
        half = budget // 2
        raw = raw[:half] + raw[-(budget - half):]
    return [t for t in [bos, *raw, eos] if t is not None], truncated


def read_json_safe(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def read_csv_cached(path_str: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path_str)


def read_csv_safe(path: Path) -> pd.DataFrame:
    return read_csv_cached(str(path), path.stat().st_mtime) if path.is_file() else pd.DataFrame()


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Xuất DataFrame sang UTF-8-SIG CSV bằng csv.writer để tránh cấp phát mảng numpy lớn trong pandas.to_csv."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(df.columns.tolist())
    writer.writerows(df.itertuples(index=False, name=None))
    return buf.getvalue().encode("utf-8-sig")


@st.cache_resource(show_spinner="Đang nạp best_model.pt của roberta_v2...")
def load_bundle(export_dir_str: str, repo_dir_str: str, ckpt_mtime: float):
    ckpt_path = Path(export_dir_str) / "checkpoints" / "roberta_v2" / "best_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ckpt.get("run_config", {}) if isinstance(ckpt, dict) else {}
    state = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt

    backbone = str(cfg.get("backbone") or DEFAULT_BACKBONE)
    hf_name = backbone if ("/" in backbone or "base" in backbone) else DEFAULT_BACKBONE
    pooling, dropout = str(cfg.get("pooling", "mean")), float(cfg.get("dropout", 0.1))
    max_length = int(cfg.get("max_length") or DEFAULT_MAX_LEN)
    strategy = str(cfg.get("truncation_strategy") or "head_tail")

    repo = Path(repo_dir_str)
    if repo.exists() and str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    model, normalize, source = None, (lambda t: t.strip().lower()), "fallback"
    try:
        from src.data import normalize_text  # cùng bước tiền xử lý lúc huấn luyện (chữ thường, làm sạch)

        normalize = lambda t: normalize_text(t, lowercase=True)  # noqa: E731
    except Exception:
        pass
    try:
        from src.model import build_model

        model, source = build_model(backbone, pooling=pooling, dropout=dropout), "src.model"
    except Exception:
        model = None
    if model is None:
        model = FallbackTextRegressor(hf_name, dropout, pooling)

    res = model.load_state_dict(state, strict=False)
    missing = [k for k in res.missing_keys if "pooler" not in k]
    if missing or res.unexpected_keys:
        raise RuntimeError(
            "Checkpoint không khớp kiến trúc "
            f"(nguồn mô hình: {source}). Thiếu: {missing[:5]} · Thừa: {list(res.unexpected_keys)[:5]}. "
            "Hãy trỏ 'Thư mục mã nguồn' tới repo chứa src/model.py đã dùng để huấn luyện."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    return {
        "model": model, "tokenizer": AutoTokenizer.from_pretrained(hf_name), "device": str(device),
        "max_length": max_length, "strategy": strategy, "normalize": normalize, "source": source,
        "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "val_rmse": ckpt.get("val_rmse") if isinstance(ckpt, dict) else None,
    }


def predict_texts(bundle: dict[str, Any], texts: list[str], batch_size: int = 16, progress=None) -> list[dict]:
    tok, model, dev = bundle["tokenizer"], bundle["model"], torch.device(bundle["device"])
    enc = [head_tail_encode(tok, bundle["normalize"](t), bundle["max_length"]) for t in texts]
    order = np.argsort([len(e[0]) for e in enc])
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    raw: dict[int, float] = {}
    for s in range(0, len(order), batch_size):
        idx = order[s:s + batch_size]
        width = max(len(enc[i][0]) for i in idx)
        ids = torch.full((len(idx), width), pad, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, :len(enc[i][0])] = torch.tensor(enc[i][0])
            mask[r, :len(enc[i][0])] = 1
        with torch.no_grad():
            out = model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).float().cpu().numpy().reshape(-1)
        for r, i in enumerate(idx):
            raw[int(i)] = float(out[r])
        if progress:
            progress.progress(min(1.0, (s + len(idx)) / len(order)))
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for i, t in enumerate(texts):
        clipped = max(1.0, min(5.0, raw[i]))
        rows.append({
            "index": i + 1, "text": t, "pred_star_clipped": round(clipped, 4), "pred_star": round(raw[i], 4),
            "rounded_star": int(round(clipped)), "n_tokens": len(enc[i][0]), "truncated": enc[i][1],
            "model": "roberta_v2", "truncation_strategy": bundle["strategy"], "max_length": bundle["max_length"],
            "device": bundle["device"], "predicted_at": now,
        })
    return rows


# ---------------- Dữ liệu đánh giá ----------------
def normalize_pred_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    pick = lambda names: next((c for c in names if c in out.columns), None)  # noqa: E731
    t, p = pick(["true_stars", "stars", "rating", "label", "y_true"]), pick(["pred_stars_clipped", "pred_stars", "pred", "prediction", "y_pred"])
    i, x = pick(["review_id", "id"]), pick(["text", "review_text", "review"])
    out["_id"] = out[i] if i else out.index
    out["_true"] = pd.to_numeric(out[t], errors="coerce") if t else np.nan
    out["_pred"] = pd.to_numeric(out[p], errors="coerce") if p else np.nan
    out["_err"] = out["_pred"] - out["_true"]
    out["_abs_err"] = out["_err"].abs()
    out["_text"] = out[x].astype(str) if x else ""
    return out


def metrics_of(meta: Optional[dict]) -> dict:
    if not isinstance(meta, dict):
        return {}
    return meta["metrics"] if isinstance(meta.get("metrics"), dict) else meta


def f4(v, d=4) -> str:
    try:
        return f"{float(v):.{d}f}"
    except (TypeError, ValueError):
        return "—"


# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Cấu hình")
    export_dir = Path(st.text_input("Thư mục roberta_v2_results_for_app", os.environ.get("ROBERTA_V2_EXPORT_DIR", str(DEFAULT_EXPORT_DIR))))
    repo_dir_input = st.text_input("Thư mục mã nguồn (chứa src/)", os.environ.get("ROBERTA_V2_REPO_DIR", str(DEFAULT_REPO_DIR)))
    expected = {
        "roberta_v2_app_summary.json": export_dir / "roberta_v2_app_summary.json",
        "preds/roberta_v2_test.csv": export_dir / "results" / "preds" / "roberta_v2_test.csv",
        "preds/roberta_v2_val.csv": export_dir / "results" / "preds" / "roberta_v2_val.csv",
        "split_stats.json": export_dir / "split_stats.json",
        "checkpoints/best_model.pt": export_dir / "checkpoints" / "roberta_v2" / "best_model.pt",
    }
    st.subheader("Trạng thái file")
    for name, p in expected.items():
        st.markdown(f"{'✅' if p.exists() else '❌'} `{name}`")
    st.caption(f"Thiết bị: **{'CUDA' if torch.cuda.is_available() else 'CPU'}**")

summary = read_json_safe(expected["roberta_v2_app_summary.json"]) or {}
split_stats = read_json_safe(expected["split_stats.json"])
preds_dir = export_dir / "results" / "preds"
test_meta = read_json_safe(preds_dir / "roberta_v2_test_meta.json") or summary.get("test_meta")
val_meta = read_json_safe(preds_dir / "roberta_v2_val_meta.json") or summary.get("val_meta")
run_meta = read_json_safe(export_dir / "results" / "runs" / "roberta_v2" / "run_meta.json") or summary.get("run_meta") or {}
dfs = {"test": normalize_pred_df(read_csv_safe(expected["preds/roberta_v2_test.csv"])),
       "val": normalize_pred_df(read_csv_safe(expected["preds/roberta_v2_val.csv"]))}

st.title("⭐ RoBERTa-v2 · Yelp Star Rating Regression")
st.caption(f"Nguồn dữ liệu: `{export_dir}`")
tab_eval, tab_pred = st.tabs(["📊 Đánh giá output v2", "🔮 Dự đoán mới & xuất kết quả"])

# ================= TAB 1: ĐÁNH GIÁ =================
with tab_eval:
    tm, vm = metrics_of(test_meta), metrics_of(val_meta)
    rmse = tm.get("rmse", tm.get("test_rmse", tm.get("clipped_rmse")))
    n_test = tm.get("num_samples", tm.get("n_samples", len(dfs["test"]) or None))
    hist_rows = summary.get("history_rows") or run_meta.get("history") or (summary.get("run_meta") or {}).get("history") or []
    hist = pd.DataFrame(hist_rows)
    if hist.empty and isinstance(summary.get("history_csv"), str) and summary["history_csv"].strip():
        hist = pd.read_csv(io.StringIO(summary["history_csv"]))
    val_rmse, val_epoch = vm.get("rmse", vm.get("val_rmse")), run_meta.get("best_epoch", summary.get("best_epoch"))
    if not hist.empty and "val_rmse" in hist.columns:
        bi = pd.to_numeric(hist["val_rmse"], errors="coerce").idxmin()
        if pd.notna(bi):
            val_rmse = hist.loc[bi, "val_rmse"]
            val_epoch = hist.loc[bi, "epoch"] if "epoch" in hist.columns else val_epoch

    c = st.columns(5)
    c[0].metric("Test RMSE (clip)", f4(rmse), delta=f"{float(rmse) - GOAL_RMSE:+.4f} so với mục tiêu {GOAL_RMSE}" if rmse is not None else None, delta_color="inverse")
    c[1].metric("Test MAE", f4(tm.get("mae", tm.get("test_mae"))))
    c[2].metric("Test Macro-MAE", f4(tm.get("macro_mae", tm.get("test_macro_mae"))))
    c[3].metric("Val RMSE tốt nhất", f4(val_rmse), delta=f"Epoch {val_epoch}" if val_epoch is not None else None, delta_color="off")
    tt = next((v for v in (tm.get("elapsed_sec"), tm.get("inference_seconds"), (test_meta or {}).get("elapsed_sec"), (test_meta or {}).get("inference_seconds")) if v is not None), None)
    c[4].metric("Thời gian suy luận Test", f"{float(tt):.2f}s" if tt is not None else "—", delta=f"{int(n_test):,} mẫu" if n_test else None, delta_color="off")
    if rmse is not None:
        (st.success if float(rmse) < GOAL_RMSE else st.warning)(f"{'Đạt' if float(rmse) < GOAL_RMSE else 'Chưa đạt'} mục tiêu Test RMSE < {GOAL_RMSE}.")

    s_over, s_diag, s_table, s_meta = st.tabs(["Lịch sử huấn luyện", "Chẩn đoán sai số", "Bảng dự đoán", "Metadata"])

    with s_over:
        if hist.empty:
            st.info("Chưa có lịch sử epoch trong summary JSON.")
        else:
            cols = [k for k in hist.columns if k != "epoch" and pd.api.types.is_numeric_dtype(hist[k])]
            st.line_chart(hist.set_index("epoch")[cols] if "epoch" in hist.columns else hist[cols])
            st.dataframe(hist, width="stretch", hide_index=True)

    with s_diag:
        sp = st.radio("Tập dữ liệu", ["test", "val"], horizontal=True, key="diag_split")
        d = dfs[sp].dropna(subset=["_true", "_pred"]) if not dfs[sp].empty else dfs[sp]
        if d.empty:
            st.info(f"Chưa có CSV dự đoán cho tập {sp}.")
        else:
            d = d.assign(_star=d["_true"].round().clip(1, 5).astype(int))
            per = d.groupby("_star").agg(n=("_id", "count"), MAE=("_abs_err", "mean"),
                                         RMSE=("_err", lambda s: float(np.sqrt((s ** 2).mean()))), bias=("_err", "mean")).round(4)
            g1, g2 = st.columns(2)
            g1.markdown("**Sai số theo sao thật**")
            g1.bar_chart(per["MAE"])
            g1.dataframe(per, width="stretch")
            cm = pd.crosstab(d["_star"], d["_pred"].round().clip(1, 5).astype(int), normalize="index").reindex(index=range(1, 6), columns=range(1, 6), fill_value=0) * 100
            g2.markdown("**Ma trận nhầm lẫn (làm tròn, % theo hàng)**")
            g2.dataframe(cm.round(1).rename_axis("Sao thật").rename(columns=lambda v: f"Dự đoán {v}★"), width="stretch")
            counts, edges = np.histogram(d["_err"].clip(-3, 3), bins=np.arange(-3, 3.01, 0.25))
            g2.markdown("**Phân phối sai số có dấu (dự đoán − thật)**")
            g2.bar_chart(pd.Series(counts, index=[f"{e:+.2f}" for e in edges[:-1]]))
            q = d["_abs_err"].sort_values(ascending=False)
            share = float((q.head(max(1, len(q) // 100)) ** 2).sum() / (q ** 2).sum() * 100)
            st.caption(f"Top 1% mẫu sai nặng nhất chiếm **{share:.1f}%** tổng bình phương sai số · {int((q >= 2).sum())} mẫu có |lỗi| ≥ 2★.")

    with s_table:
        f = st.columns([1, 1, 1, 1.4, 1.2, 1])
        sp = f[0].selectbox("Tập", ["test", "val"])
        star = f[1].selectbox("Sao thật", ["all", 1, 2, 3, 4, 5], format_func=lambda v: "Tất cả" if v == "all" else f"{v}★")
        min_err = f[2].number_input("|Lỗi| ≥", min_value=0.0, value=0.0, step=0.1)
        kw = f[3].text_input("Tìm trong ID / nội dung")
        order = f[4].selectbox("Sắp xếp", ["Sai số giảm dần", "Sai số tăng dần", "Dự đoán cao → thấp", "Dự đoán thấp → cao"])
        nrows = f[5].number_input("Số dòng", 10, 5000, 200, 50)
        base = dfs[sp]
        if base.empty:
            st.info(f"Không có CSV cho tập {sp} tại `{preds_dir}`.")
        else:
            v = base
            if star != "all":
                v = v[v["_true"].round() == int(star)]
            if min_err > 0:
                v = v[v["_abs_err"] >= min_err]
            if kw:
                v = v[(v["_id"].astype(str) + " " + v["_text"]).str.contains(kw, case=False, regex=False)]
            col, asc = {"Sai số giảm dần": ("_abs_err", False), "Sai số tăng dần": ("_abs_err", True),
                        "Dự đoán cao → thấp": ("_pred", False), "Dự đoán thấp → cao": ("_pred", True)}[order]
            v = v.sort_values(col, ascending=asc)
            show = v[["_id", "_true", "_pred", "_err", "_abs_err", "_text"]].rename(columns={
                "_id": "ID", "_true": "Sao thật", "_pred": "Dự đoán", "_err": "Sai số (dự đoán − thật)", "_abs_err": "|Sai số|", "_text": "Review"})
            st.caption(f"Khớp bộ lọc: **{len(v):,}** / {len(base):,} mẫu (hiển thị tối đa {int(nrows):,}).")
            st.dataframe(show.head(int(nrows)), width="stretch", hide_index=True, column_config={
                "Sao thật": st.column_config.NumberColumn(format="%.0f★"), "Dự đoán": st.column_config.NumberColumn(format="%.3f"),
                "Sai số (dự đoán − thật)": st.column_config.NumberColumn(format="%+.3f"), "|Sai số|": st.column_config.NumberColumn(format="%.3f"),
                "Review": st.column_config.TextColumn(width="large")})
            st.download_button("Xuất bảng đã lọc (.CSV)", df_to_csv_bytes(show), f"roberta_v2_{sp}_filtered.csv", "text/csv")

    with s_meta:
        names = {"test_meta": test_meta, "val_meta": val_meta, "run_meta": run_meta, "split_stats": split_stats,
                 "app_summary": {k: v for k, v in summary.items() if k != "history_csv"}}
        pick = st.selectbox("Tệp metadata", list(names))
        st.json(names[pick] or {"status": "Chưa có dữ liệu hoặc chưa tìm thấy file."})

# ================= TAB 2: DỰ ĐOÁN MỚI =================
with tab_pred:
    st.subheader("Chấm điểm review mới bằng best_model.pt")
    up = st.file_uploader("Nạp file (.txt mỗi dòng 1 review, hoặc .csv)", type=["txt", "csv"])
    file_texts: list[str] = []
    if up is not None:
        raw = up.getvalue().decode("utf-8", errors="replace")
        if up.name.lower().endswith(".csv"):
            bdf = pd.read_csv(io.StringIO(raw))
            guess = next((k for k in ["text", "review", "review_text", "content"] if k in bdf.columns), bdf.columns[0])
            tcol = st.selectbox("Cột chứa review", list(bdf.columns), index=list(bdf.columns).index(guess))
            file_texts = bdf[tcol].dropna().astype(str).str.strip().tolist()
        else:
            file_texts = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        file_texts = [t for t in file_texts if t]
        st.success(f"Đã đọc {len(file_texts):,} review từ file (file được ưu tiên hơn ô nhập tay).")
    manual = st.text_area("Hoặc nhập tay (mỗi dòng 1 review)", height=140, placeholder="Great food and super friendly staff!\nAverage meal, a bit pricey for what you get.")

    st.session_state.setdefault("records", [])
    b1, b2, _ = st.columns([1.3, 1.1, 4])
    run, clear = b1.button("Chạy dự đoán", type="primary"), b2.button("Xóa kết quả")
    if clear:
        st.session_state["records"] = []
        st.rerun()
    if run:
        texts = file_texts or [ln.strip() for ln in manual.splitlines() if ln.strip()]
        if not texts:
            st.warning("Hãy nhập hoặc nạp ít nhất 1 review.")
        else:
            if len(texts) > MAX_BATCH:
                st.warning(f"Chỉ xử lý {MAX_BATCH:,} review đầu tiên (đang có {len(texts):,}).")
                texts = texts[:MAX_BATCH]
            try:
                ck = expected["checkpoints/best_model.pt"]
                bundle = load_bundle(str(export_dir), repo_dir_input, ck.stat().st_mtime if ck.exists() else 0.0)
                bar = st.progress(0.0, text=f"Đang chấm điểm {len(texts):,} review trên {bundle['device']}...")
                st.session_state["records"] = predict_texts(bundle, texts, progress=bar)
                bar.empty()
            except Exception as exc:
                st.error(f"Lỗi khi nạp mô hình hoặc suy luận: {exc}")

    recs = st.session_state["records"]
    if recs:
        out = pd.DataFrame(recs)
        m = st.columns(4)
        m[0].metric("Số review", f"{len(out):,}")
        m[1].metric("Điểm trung bình", f"{out['pred_star_clipped'].mean():.2f}")
        m[2].metric("Bị cắt (> giới hạn token)", f"{int(out['truncated'].sum()):,}")
        m[3].metric("Thiết bị", out["device"].iloc[0])
        st.bar_chart(out["rounded_star"].value_counts().reindex(range(1, 6), fill_value=0).rename("Số review"))
        st.dataframe(out, width="stretch", hide_index=True, column_config={
            "pred_star_clipped": st.column_config.NumberColumn("Dự đoán (clip)", format="%.3f"),
            "text": st.column_config.TextColumn("Review", width="large")})
        d1, d2, _ = st.columns([1.3, 1.3, 4])
        d1.download_button("Xuất (.CSV)", df_to_csv_bytes(out), "roberta_v2_new_predictions.csv", "text/csv")
        d2.download_button("Xuất (.JSON)", json.dumps(recs, ensure_ascii=False, indent=2).encode("utf-8"), "roberta_v2_new_predictions.json", "application/json")