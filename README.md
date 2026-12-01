# Yelp Review Star Rating Regression

Dự án hồi quy văn bản (Text Regression) dự đoán điểm đánh giá sao liên tục (`1.0` – `5.0★`) từ nội dung bình luận trên bộ dữ liệu **Yelp Academic Dataset**. Dự án triển khai quy trình chuẩn hóa và đối chiếu có kiểm soát từ các mốc cơ sở (`Mean Predictor`, `TF-IDF + Ridge`), các mô hình Transformer nền (`DistilBERT`, `BERT-base`, `RoBERTa-base`), phân tích lỗi định lượng đa chiều, đến mô hình cải tiến **`RoBERTa-v2`** (**Test RMSE = `0.5101`**, **Test MAE = `0.3146`**) cùng ứng dụng tương tác Streamlit.

---

## Mục lục
- [1. Tổng quan & Điểm nổi bật](#1-tổng-quan--điểm-nổi-bật)
- [2. Dữ liệu & Kiểm soát phân chia (`split_id`)](#2-dữ-liệu--kiểm-soát-phân-chia-split_id)
- [3. Cấu trúc dự án & Các module lõi](#3-cấu-trúc-dự-án--các-module-lõi)
- [4. Kết quả thực nghiệm & Phân tích lỗi](#4-kết-quả-thực-nghiệm--phân-tích-lỗi)
- [5. Cài đặt môi trường](#5-cài-đặt-môi-trường)
- [6. Hướng dẫn sử dụng](#6-hướng-dẫn-sử-dụng)
- [7. Giới hạn & Lưu ý kỹ thuật](#7-giới-hạn--lưu-ý-kỹ-thuật)

---

## 1. Tổng quan & Điểm nổi bật

- **Bài toán:** Dự đoán điểm sao liên tục từ văn bản thô; mọi đầu ra đánh giá được cắt biên (`clip`) về khoảng `[1.0, 5.0]`.
- **Pipeline chuẩn hóa 7 module (`src/`):** Tách biệt rõ xử lý dữ liệu, baseline cổ điển, kiến trúc mô hình PyTorch/HuggingFace, tính toán metric (độc lập PyTorch), huấn luyện AMP FP16 và đánh giá/suy luận CLI.
- **Đối chiếu thống kê chặt chẽ:** Mọi tập dữ liệu, dự đoán và metadata đều gắn khóa `split_id = 8cf09ae2933a` nhằm chống lệch tập hoặc rò rỉ dữ liệu; cải thiện giữa các tầng mô hình đều được kiểm định bằng **Paired Bootstrap (`B = 2000`, `p = 0.0000`)**.
- **Cải tiến dựa trên phân tích lỗi (`RoBERTa-v2`):** Từ chẩn đoán sai số trên `RoBERTa-base (MSE)` (`256` token `tail`), mô hình nâng cấp `roberta_v2` tăng độ dài ngữ cảnh lên `512` token với chiến lược cắt **`head_tail`**, dùng **`HuberLoss` (`delta = 1.0`)**, tích lũy gradient (`batch = 16 × 2`) và huấn luyện `5` epoch — giúp hạ **Test RMSE** từ **`0.5240`** xuống **`0.5101`** (vượt xa mục tiêu `< 0.65`).
- **Ứng dụng & Trực quan hóa:** Tích hợp dashboard Streamlit ([app/app.py](app/app.py)) để xem kết quả `roberta_v2`, lọc/tra cứu sai số và chấm điểm review mới hàng loạt, cùng giao diện HTML phân tích lỗi ([app/outputs_analyst.html](app/outputs_analyst.html)).

---

## 2. Dữ liệu & Kiểm soát phân chia (`split_id`)

Dữ liệu được lấy mẫu phân tầng (stratified sampling) từ **6,990,270** review hợp lệ của Yelp (`seed = 42`, `data_version = yelp_2026_11_a4edc050`, `split_id = 8cf09ae2933a`) với tổng **60,000** mẫu theo tỉ lệ **70% / 15% / 15%**:

| Tập dữ liệu | Đường dẫn | Số mẫu | Phân bố sao (`1★ / 2★ / 3★ / 4★ / 5★`) | Vai trò |
| :--- | :--- | ---: | :--- | :--- |
| **Train** | `data/train.parquet` | 41,999 | 6,426 / 3,270 / 4,157 / 8,730 / 19,416 | Huấn luyện & tính `train_mean` khởi tạo bias |
| **Validation** | `data/val.parquet` | 9,001 | 1,377 / 701 / 891 / 1,871 / 4,161 | Dò lưới baseline, theo dõi hội tụ & chọn `best_model.pt` |
| **Test** | `data/test.parquet` | 9,000 | 1,377 / 701 / 891 / 1,870 / 4,161 | Đánh giá cuối cùng & phân tích sai số |

### Quy tắc tiền xử lý & chống rò rỉ (`src/data.py`)
- **Chuẩn hóa văn bản (`clean_noise`, `normalize_text`):** Chuẩn hóa Unicode `NFC`, xử lý lỗi mã hóa (`mojibake`), loại bỏ URL, ký tự `#` ở hashtag, hậu tố `... (more)`, chuẩn hóa khoảng trắng và chuyển chữ thường (`lowercase=True` khi dùng cho `baseline` và `TextRegressor`).
- **Chống trùng lặp giữa các tập:** Loại bỏ toàn bộ văn bản ở tập `val` và `test` bị trùng với `train` sau chuẩn hóa (`duplicate_text_removed = 0` trên bộ split hiện tại).
- **Truy vết metadata:** Toàn bộ thống kê phân chia được lưu tại [data/split_stats.json](data/split_stats.json).

---

## 3. Cấu trúc dự án & Các module lõi

```text
course work/
├── app/
│   ├── app.py                                # Ứng dụng Streamlit: đánh giá RoBERTa-v2 & suy luận review mới
│   └── outputs_analyst.html                  # Trình xem tương tác kết quả so sánh & phân tích lỗi (HTML/JS)
├── data/
│   ├── train.parquet / val.parquet / test.parquet
│   └── split_stats.json                      # Siêu dữ liệu & phân phối phân chia (split_id = 8cf09ae2933a)
├── notebooks/
│   └── 04_error_analysis.ipynb               # So sánh 5 mô hình, Paired Bootstrap, vẽ biểu đồ & chẩn đoán lỗi
├── outputs/
│   ├── baseline/                             # Mean Predictor & TF-IDF + Ridge (model.joblib, meta, test preds)
│   ├── distilbert_mse_saved/                 # Kết quả & checkpoint DistilBERT (MSE)
│   ├── bert_mse_saved/                       # Kết quả & checkpoint BERT-base (MSE)
│   ├── roberta_mse_saved/                    # Kết quả & checkpoint RoBERTa-base (MSE)
│   ├── roberta_v2_results_for_app/           # Gói kết quả & checkpoint chính của RoBERTa-v2 cho ứng dụng
│   │   ├── roberta_v2_app_summary.json
│   │   ├── split_stats.json
│   │   ├── checkpoints/roberta_v2/best_model.pt
│   │   └── results/                          # run_meta.json, roberta_v2_{val,test}.csv & *_meta.json
│   └── analysis/                             # CSV tổng hợp, payload JSON/JS & 4 biểu đồ (figures/*.png)
├── src/
│   ├── __init__.py
│   ├── config.py                             # BACKBONES, TrainConfig và các PRESETS huấn luyện
│   ├── data.py                               # Chuẩn hóa text, prepare_splits, tail/head_tail encoding, DataLoader
│   ├── baseline.py                           # TF-IDF + Ridge (grid search trên Val, lưu/nạp joblib)
│   ├── model.py                              # TextRegressor (HF encoder + mean/cls pooling + dropout + Linear head)
│   ├── metrics.py                            # MAE, RMSE, R², Pearson, Spearman, per-star, Macro-MAE, Bootstrap
│   ├── train.py                              # Vòng lặp huấn luyện (AMP FP16, grad accumulation, resume/overwrite)
│   └── evaluate.py                           # Đánh giá val/test, gộp dự đoán & suy luận văn bản qua CLI
├── requirements.txt
└── README.md
```

### Tóm tắt trách nhiệm các module trong `src/`

| Module | Vai trò chính |
| :--- | :--- |
| **`src/config.py`** | Khai báo `BACKBONES` (`bert`, `distilbert`, `roberta`), dataclass `TrainConfig`, hàm ép kiểu ghi đè `get_config()` và 8 `PRESETS` (`smoke`, `short`, `bert`, `bert_mse`, `distilbert`, `roberta`, `roberta_mse`, `roberta_v2`). |
| **`src/data.py`** | Tiền xử lý văn bản, chia tập `prepare_splits()`, chiến lược cắt chuỗi `tail` và `head_tail` (`_cut_head_tail` giữ nửa đầu + nửa cuối quanh `[BOS]`/`[EOS]`), `ReviewDataset`, `BatchCollator` (dynamic padding). |
| **`src/baseline.py`** | Mô hình `TF-IDF + Ridge` độc lập PyTorch; dò lưới trên tập `val` (`max_features ∈ {5k, 10k, 20k}`, `ngram_range ∈ {(1,1), (1,2)}`, `min_df ∈ {2, 5}`, `alpha ∈ 10^[-3..3]`), chọn tổ hợp tốt nhất (`20000`, `(1,2)`, `min_df=5`, `alpha=1.0`). |
| **`src/model.py`** | Lớp `TextRegressor`: nạp pretrained backbone (bỏ pooler khi không cần), `mean_pool` tính trên `float32` có che `attention_mask` (an toàn khi bật `fp16`), `Dropout`, `Linear(H, 1)` khởi tạo bias theo trung bình tập train. |
| **`src/metrics.py`** | Bộ hàm đánh giá thuần NumPy/SciPy: `clip_scores`, `rmse`, `mae`, `compute_metrics`, `per_star_metrics`, `paired_bootstrap_diff`, `mean_predictor_metrics`, `build_model_summary`. |
| **`src/train.py`** | Huấn luyện PyTorch (`AdamW` + linear warmup, `Huber`/`MSE` loss, AMP `fp16`, gradient clipping, hỗ trợ `DataParallel`), lưu nguyên tử `best_model.pt`, `last_model.pt`, `run_meta.json` và dự đoán tốt nhất trên `val`. |
| **`src/evaluate.py`** | Nạp checkpoint (`load_trained_model`), đánh giá `val`/`test` (`evaluate_split_run`), gộp dự đoán đa mô hình (`merge_test_predictions`) và suy luận trực tiếp từng câu review qua CLI. |

---

## 4. Kết quả thực nghiệm & Phân tích lỗi

### 4.1. Bảng so sánh toàn bộ mô hình trên tập Test (`n = 9,000`, `split_id = 8cf09ae2933a`)

Tất cả dự đoán đều được `clip` về `[1.0, 5.0]` khi tính `RMSE`, `MAE` và `Macro-MAE`:

| Mô hình | Cấu hình chính | Tham số | Val RMSE | Test RMSE | Test MAE | Trong ±0.5★ | Pearson $r$ | Spearman $\rho$ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Mean Predictor** | Hằng số trung bình Train (`3.7486`) | — | 1.4787 | 1.4787 | 1.2616 | 20.78% | — | — |
| **TF-IDF + Ridge** | `max_feat=20k`, `(1,2)-gram`, `alpha=1.0` | — | — | 0.7663 | 0.5670 | 52.92% | 0.8575 | 0.7784 |
| **DistilBERT (MSE)** | `256` token (`tail`), `MSE`, 3 epoch | 66.36M | 0.5710 | 0.5774 | 0.3720 | 71.54% | 0.9211 | 0.8513 |
| **BERT-base (MSE)** | `256` token (`tail`), `MSE`, 3 epoch | 108.89M | 0.5511 | 0.5487 | 0.3458 | 72.66% | 0.9293 | 0.8605 |
| **RoBERTa-base (MSE)** | `256` token (`tail`), `MSE`, 3 epoch | 124.06M | 0.5297 | 0.5240 | 0.3176 | 74.07% | 0.9364 | 0.8703 |
| **RoBERTa-v2 (Huber)** ⭐ | **`512` (`head_tail`), `Huber`, 5 epoch (best ep 4)** | **124.06M** | **0.5072** | **0.5101** | **0.3146** | — | — | — |

> **Thông số bổ sung của `RoBERTa-v2`:** `Test Macro-MAE = 0.3993`, `Test RMSE (raw) = 0.5129`, thời gian suy luận Test `47.26s` trên GPU (`fp16`, ~`5.25 ms/review`), tổng thời gian huấn luyện `3434.79s` (~`57.25` phút cho 5 epoch, kích thước checkpoint `473.3 MB`).

### 4.2. Tiến trình huấn luyện `RoBERTa-v2` theo từng Epoch

Từ [roberta_v2_app_summary.json](outputs/roberta_v2_results_for_app/roberta_v2_app_summary.json):

| Epoch | Train Loss | Val Loss | Val RMSE | Val MAE | Val Macro-MAE | Thời gian |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.2153 | 0.1325 | 0.5438 | 0.3537 | 0.4187 | 684.9s |
| 2 | 0.1201 | 0.1189 | 0.5097 | 0.3511 | 0.4074 | 689.0s |
| 3 | 0.0947 | 0.1197 | 0.5153 | 0.3373 | 0.4196 | 687.4s |
| **4 (Best)** | **0.0768** | **0.1178** | **0.5072** | **0.3083** | **0.3959** | **688.0s** |
| 5 | 0.0641 | 0.1191 | 0.5108 | 0.3002 | 0.3926 | 685.4s |

### 4.3. Các phát hiện từ phân tích lỗi (`notebooks/04_error_analysis.ipynb` & `outputs/analysis/`)
1. **Kiểm định ý nghĩa thống kê (`bootstrap_significance.csv`, `B = 2000`):** Mức giảm Test RMSE qua từng bước nâng cấp (`Mean Predictor → TF-IDF + Ridge → DistilBERT → BERT-base → RoBERTa-base`) đều có ý nghĩa thống kê ở ngưỡng 95% với `p = 0.0000` (riêng `RoBERTa-base (MSE)` giảm **31.62%** RMSE so với `TF-IDF + Ridge`, đạt **95.06%** dự đoán nằm trong `±1.0★`).
2. **Hiệu ứng cắt chuỗi ở giới hạn `256` token (`length_diagnostics.csv`):** Có **10.62%** review trên tập Test vượt quá `256` token theo tokenizer RoBERTa (`8.90%` trong `257–512` token và `1.72%` trên `512` token). Trên `RoBERTa-base (MSE)`, RMSE của nhóm `≤ 256` token là `0.5133` nhưng vọt lên **`0.6068`** ở nhóm `> 256` token (riêng nhóm `> 512` token lên tới **`0.7370`**). Điều này trực tiếp thúc đẩy cấu hình `max_length = 512` + `head_tail` ở `roberta_v2`.
3. **Điểm mù ở mức sao trung tính & ngoại lai (`star_diagnostics.csv`):** Mức `3★` có sai số cao nhất (`RMSE = 0.7870`) do nội dung pha trộn khen/chê; top **1%** mẫu lỗi nặng nhất chiếm tới **21.2%** tổng MSE của `RoBERTa-base (MSE)`, và có `22` mẫu (`0.24%`) mà cả 3 mô hình Transformer nền đều lệch `> 2.0★`. Ngoài ra, `25.22%` giá trị dự đoán thô của `RoBERTa-base (MSE)` vượt ra ngoài biên `[1, 5]`. Việc chuyển sang `HuberLoss` giúp giảm ảnh hưởng của các ngoại lai/nhiễu nhãn cực đoan này.

Các biểu đồ phân tích đã được xuất sẵn trong `outputs/analysis/figures/`:
- `01_learning_curves.png` — Đường học train/val của các mô hình Transformer
- `02_pareto_efficiency.png` — Đánh đổi giữa Test RMSE và tốc độ suy luận / kích thước
- `03_rating_bias_and_cm.png` — Độ lệch dự đoán theo từng mức sao & ma trận nhầm lẫn làm tròn
- `04_length_stratified_error.png` — Sai số phân tầng theo độ dài token

---

## 5. Cài đặt môi trường

Khuyến nghị sử dụng Python **64-bit** cùng môi trường ảo `.venv` trên Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install streamlit pyarrow
```

> **Lưu ý:** `streamlit` (chạy dashboard [app/app.py](app/app.py)) và `pyarrow` (đọc/ghi các file `.parquet` trong `data/` và `notebooks/04_error_analysis.ipynb`) chưa được liệt kê trong `requirements.txt`, vì vậy cần cài bổ sung như lệnh trên.

---

## 6. Hướng dẫn sử dụng

### 6.1. Chạy ứng dụng Streamlit (`app/app.py`)

```powershell
.\.venv\Scripts\python.exe -m streamlit run "D:\DEEP LEARNING\course work\app\app.py"
```

Mặc định ứng dụng đọc dữ liệu từ `outputs/roberta_v2_results_for_app` và mã nguồn từ thư mục gốc dự án (có thể cấu hình lại trực tiếp trên Sidebar hoặc qua biến môi trường `ROBERTA_V2_EXPORT_DIR`, `ROBERTA_V2_REPO_DIR`):
- **Tab `📊 Đánh giá output v2`:** Hiển thị các chỉ số tổng quan so với mục tiêu `RMSE < 0.65`, biểu đồ & bảng lịch sử `5` epoch, chẩn đoán sai số theo từng mức sao / ma trận nhầm lẫn / phân phối lỗi, bảng dự đoán có bộ lọc + xuất `.CSV`, và trình xem JSON metadata.
- **Tab `🔮 Dự đoán mới & xuất kết quả`:** Chấm điểm review mới bằng `checkpoints/roberta_v2/best_model.pt` thông qua nhập tay hoặc tải lên file `.txt` / `.csv` (tối đa `2,000` review/lần), hỗ trợ xuất kết quả `.CSV` và `.JSON`.

### 6.2. Xem báo cáo phân tích lỗi tương tác & Notebook

- **Notebook phân tích lỗi:** Mở và chạy [notebooks/04_error_analysis.ipynb](notebooks/04_error_analysis.ipynb) để tái tạo toàn bộ bảng so sánh, kiểm định Bootstrap, biểu đồ trong `outputs/analysis/figures/` và các tệp payload phân tích.
- **Trình xem HTML tương tác:** Mở [app/outputs_analyst.html](app/outputs_analyst.html) trên trình duyệt (tự động nạp `outputs/analysis/analysis_data.js` hoặc cho phép tải lên `outputs/analysis/analysis_payload.json`) để duyệt các mẫu lỗi điển hình và gán nhãn chẩn đoán thủ công.

### 6.3. Huấn luyện mô hình qua CLI (`src/train.py`)

Chạy huấn luyện bằng các preset đã định nghĩa trong [src/config.py](src/config.py):

```powershell
python -m src.train --preset roberta_v2 --work-dir . --overwrite
```

Các preset hỗ trợ:
- **Thử nghiệm nhanh:** `smoke`, `short`
- **Mô hình nền (`max_length=256`, `tail`, `3` epoch):** `distilbert`, `bert`, `bert_mse`, `roberta`, `roberta_mse`
- **Mô hình chính (`roberta_v2`):** `backbone="roberta"`, `pooling="mean"`, `loss="huber"` (`delta=1.0`), `max_length=512`, `truncation_strategy="head_tail"`, `batch_size=16`, `gradient_accumulation_steps=2`, `epochs=5`, `lr=2e-5`, `fp16=True`

Tham số dòng lệnh hữu ích:
- `--set key=value ...`: ghi đè thuộc tính của `TrainConfig` (ví dụ `--set epochs=5 batch_size=8`)
- `--overwrite`: ghi đè nếu đã tồn tại `best_model.pt`
- `--resume`: tiếp tục huấn luyện từ `last_model.pt`

### 6.4. Đánh giá & suy luận nhanh (`src/evaluate.py`)

Đánh giá checkpoint trên tập `test` hoặc `val`:

```powershell
python -m src.evaluate test --checkpoint outputs/roberta_v2_results_for_app/checkpoints/roberta_v2/best_model.pt --model roberta_v2 --work-dir .
```

Suy luận nhanh cho một đoạn review:

```powershell
python -m src.evaluate text --checkpoint outputs/roberta_v2_results_for_app/checkpoints/roberta_v2/best_model.pt --text "Great food, warm staff, and quick service!"
```

---

## 7. Giới hạn & Lưu ý kỹ thuật

- **Bản chất hồi quy liên tục trên nhãn rời rạc:** Tập huấn luyện chỉ chứa nhãn nguyên `{1, 2, 3, 4, 5}`, trong khi mô hình xuất giá trị thực liên tục; độ lệch tự nhiên thường cao hơn ở các review `3★` mang sắc thái trung tính hoặc hai chiều khen/chê.
- **Lệch phân phối lớp & trùng lặp thực thể:** Lớp `5★` chiếm ~46.2% dữ liệu; tồn tại tỉ lệ trùng lặp `user_id` (~13.7%–14.0%) và `business_id` (~50.0%) giữa tập `train` với `val`/`test` theo thống kê trong `split_stats.json`.
- **Phạm vi dữ liệu trong `outputs/analysis/`:** Thư mục `outputs/analysis/` hiện chứa phân tích đối chiếu chi tiết của 5 mô hình giai đoạn đầu (`mean_predictor`, `baseline`, `distilbert_mse`, `bert_mse`, `roberta_mse`), còn toàn bộ kết quả & checkpoint của mô hình nâng cấp `roberta_v2` được đóng gói riêng tại `outputs/roberta_v2_results_for_app/`.
