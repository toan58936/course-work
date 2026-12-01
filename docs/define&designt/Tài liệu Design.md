# Tài liệu Design – Đề tài 7: Text Regression (Yelp)

Bản thiết kế chi tiết theo flow triển khai & cấu trúc thư mục · @Toan

Tài liệu này mô tả cách xây dựng hệ thống theo flow triển khai hiện tại và cấu trúc thư mục thực tế của dự án: phân tầng hệ thống, vai trò từng module trong `src/`, cấu trúc các thư mục chính, luồng dữ liệu và quy tắc đánh giá, định hướng chọn mô hình tốt nhất để cải tiến và đưa vào ứng dụng, cùng cơ chế kiểm soát rủi ro và kiểm thử. Mục tiêu và phạm vi bài toán nằm ở tài liệu Define; các thay đổi phát sinh trong quá trình thực nghiệm sẽ được ghi nhận vào `docs/ai_log.md`.

## 1. Kiến trúc tổng thể & phân tầng hệ thống

Hệ thống được tổ chức tách bạch giữa mã nguồn, dữ liệu/trọng số, môi trường thực thi và giao diện/báo cáo nhằm đảm bảo tính tái lập, dễ kiểm thử và dễ bảo trì:

* **Tầng mã nguồn (`src/`):** Chứa toàn bộ logic xử lý dữ liệu, cấu hình, mô hình hồi quy, huấn luyện, đánh giá/suy luận, chỉ số và baseline; đồng bộ qua Git và tách biệt với tầng giao diện.
* **Tầng đặc tả & kiểm thử (`docs/`, `tests/`):** Đặc tả giao diện/luồng xử lý trước khi triển khai, kết hợp kiểm thử tự động (`pytest`) chạy nhanh trên CPU với dữ liệu tổng hợp hoặc cấu hình nhỏ để phát hiện lỗi sớm trước khi chạy quy mô lớn.
* **Tầng lưu trữ dữ liệu, checkpoint & kết quả (`data/`, kho lưu trữ thực thi / `results/`):** Lưu bộ dữ liệu chia cố định (`train.parquet`, `val.parquet`, `test.parquet`, `split_stats.json`), trọng số mô hình (`.pt`, `.joblib`), lịch sử huấn luyện và các bảng/biểu đồ kết quả, có kiểm soát `split_id` để chống trộn kết quả giữa các lần chia dữ liệu.
* **Tầng thực thi & ứng dụng (`notebooks/`, `app/`, `reports/`):** Thực thi huấn luyện và đánh giá trên môi trường có CPU/GPU (như Kaggle), sử dụng mô hình tốt nhất sau đối chiếu và cải tiến để phục vụ ứng dụng dự đoán, đồng thời trình bày kết quả đánh giá và phân tích lỗi.

## 2. Cấu trúc các thư mục chính trong dự án

```text
toan58936-course-work/
├── app/                # Giao diện ứng dụng và trình bày phân tích kết quả/lỗi (app.html, outputs_analyst.html)
├── data/               # Thống kê phân chia cố định (split_stats.json) và dữ liệu chia ở môi trường thực thi
├── docs/               # Tài liệu đặc tả (Define, Design, kiến trúc) và nhật ký làm việc với AI (ai_log.md)
├── notebooks/          # Các notebook thực nghiệm: chuẩn bị dữ liệu/EDA/baseline, huấn luyện và phân tích lỗi
├── reports/            # Báo cáo phân tích dữ liệu, báo cáo đánh giá/lỗi và các bảng/biểu đồ kết quả
├── src/                # Mã nguồn dạng module: config.py, data.py, model.py, train.py, evaluate.py, metrics.py, baseline.py
├── tests/              # Các bài kiểm thử tự động (pytest) chạy trên CPU với dữ liệu nhỏ/tổng hợp
├── README.md           # Hướng dẫn khởi tạo môi trường và thông tin dự án
└── requirements.txt    # Danh sách thư viện phụ thuộc của dự án
```

* **Lưu ý quản lý dữ liệu & file nặng:** Các file dữ liệu lớn, file dự đoán đầy đủ kèm nội dung văn bản hoặc checkpoint trọng số nặng được quản lý ở môi trường thực thi / kho lưu trữ riêng, không đẩy file rác hoặc dữ liệu nhạy cảm lên Git.

## 3. Chi tiết vai trò từng module trong `src/`

* **`src/config.py`:** Quản lý cấu hình tập trung qua `@dataclass` và `PRESETS` (`BACKBONES`, `TrainConfig`, `get_config`), hỗ trợ ghi đè tham số, kiểm tra tính hợp lệ của đầu vào và chuẩn hóa đường dẫn `data_dir`, `checkpoint_dir`, `results_dir`.
* **`src/data.py`:** Phụ trách làm sạch nhiễu nhẹ (`clean_noise`, `normalize_text`), lấy mẫu phân tầng và chia tập dữ liệu một lần (`prepare_splits` sinh `split_stats.json` với `split_id`), hỗ trợ chiến lược cắt chuỗi (`tail` hoặc `head_tail`), `ReviewDataset`, `BatchCollator` (dynamic padding) và các hàm tạo `DataLoader` (`create_split_loader`, `create_dataloaders`).
* **`src/model.py`:** Xây dựng kiến trúc hồi quy văn bản `TextRegressor` (`backbone` + `mean`/`cls` pooling trên `last_hidden_state` có nhân `attention_mask` + `dropout` + lớp `Linear(H -> 1)` hỗ trợ khởi tạo bias theo trung bình nhãn tập train), đi kèm `build_model`, `build_tokenizer` và `count_parameters`.
* **`src/train.py`:** Điều phối vòng lặp huấn luyện và kiểm định (`set_seed`, `get_device`, `resolve_fp16`, `build_loss`, `build_optimizer_and_scheduler`, `train_one_epoch`, `evaluate`, `fit`), ghi file nguyên tử (`write_atomic`), lưu `best_model.pt` và `last_model.pt` (hỗ trợ `--overwrite` và `--resume`), xuất dự đoán validation tốt nhất và ghi `run_meta.json`.
* **`src/evaluate.py`:** Nạp mô hình từ checkpoint (`load_trained_model`), dự đoán cho một hoặc nhiều câu review (`predict_texts`), đánh giá trên tập `val` hoặc `test` (`evaluate_split_run`, `evaluate_test_run`), gộp bảng dự đoán (`merge_test_predictions`) và xuất bảng tổng hợp (`export_model_summary`).
* **`src/metrics.py`:** Nguồn công thức đánh giá độc lập với PyTorch (`clip_scores`, `rmse`, `mae`, `compute_metrics`, `per_star_metrics`, `paired_bootstrap_diff`, `build_model_summary`, `save_model_summary`), để cả huấn luyện, đánh giá và giao diện phân tích đều dùng chung một chuẩn tính toán.
* **`src/baseline.py`:** Cài đặt mô hình baseline `TF-IDF + Ridge` không phụ thuộc PyTorch: tìm tổ hợp siêu tham số tốt nhất trên tập `val` cố định, huấn luyện lại trên tập `train`, lưu/nạp pipeline qua `joblib` và dự đoán trên văn bản mới.

## 4. Flow dữ liệu & quy trình đánh giá

1. **Chuẩn bị & khóa dữ liệu phân tầng:** Đọc dữ liệu gốc, lọc mẫu thiếu sao hoặc rỗng nội dung, chuẩn hóa văn bản, lấy mẫu phân tầng theo sao (`60.000` mẫu, chia `70/15/15`, `seed = 42`), loại bỏ review ở tập `val` và `test` trùng văn bản với tập `train`, và ghi `split_stats.json` kèm `split_id`.
2. **Thiết lập mốc tham chiếu & Baseline:** Tính mốc dự đoán trung bình từ nhãn tập `train` và huấn luyện `TF-IDF + Ridge` (chọn siêu tham số theo `val`) để làm chuẩn đối chiếu ban đầu.
3. **Huấn luyện & so sánh trên tập Validation:** Huấn luyện các mô hình hồi quy theo thiết lập đồng nhất, lưu checkpoint nguyên tử theo `val` tốt nhất và dùng tập `val` làm căn cứ so sánh/lựa chọn trước khi đánh giá tập `test`.
4. **Đánh giá tập Test một lần & phân tích lỗi:** Chấm điểm trên tập `test` (giữ phân phối sao tự nhiên, `clip` điểm dự đoán về `[1.0, 5.0]`, ghi nhận `rmse_raw`), tính đầy đủ `RMSE`, `MAE`, `Macro-MAE`, `R²`, `Pearson`, `Spearman`, chỉ số theo từng mức sao kèm số mẫu `n` và chi phí huấn luyện/suy luận; kết hợp phân tích lỗi theo mức sao, độ dài chuỗi và các ca sai điển hình.

## 5. Chọn mô hình tốt nhất, cải tiến và đưa vào ứng dụng

* **Chọn mô hình tốt nhất:** Đối chiếu kết quả định lượng và chẩn đoán lỗi giữa các mô hình để chọn ra mô hình đạt hiệu quả tốt nhất làm nền tảng chính thay vì quyết định cảm tính từ đầu.
* **Cải tiến có trọng tâm trên mô hình đã chọn:** Từ các điểm yếu phát hiện qua đánh giá và phân tích lỗi (như xử lý review dài, lịch huấn luyện, hàm mất mát hoặc hậu xử lý/hiệu chỉnh), tập trung cải tiến mô hình tốt nhất theo các hướng có căn cứ thực nghiệm và giữ các thí nghiệm tinh chỉnh khác làm bước mở rộng có chọn lọc.
* **Đưa vào ứng dụng:** Sử dụng phiên bản mô hình tốt nhất sau đánh giá/cải tiến để phục vụ ứng dụng dự đoán (nạp model ở chế độ suy luận `eval`, không tính gradient, `clip` điểm về `[1.0, 5.0]`), song song với giao diện trình bày kết quả so sánh và phân tích lỗi.

## 6. Kiểm soát rủi ro & quy trình kiểm thử

* **Rủi ro & cách kiểm soát:**
  * *Ngắt phiên hoặc hết bộ nhớ VRAM khi huấn luyện/suy luận:* Sử dụng `fp16` khi có CUDA, lưu checkpoint nguyên tử (`write_atomic`) kèm `best_model.pt` và `last_model.pt` để hỗ trợ `--resume` hoặc `--overwrite`, cân đối `batch_size` và tích lũy gradient khi tăng độ dài chuỗi.
  * *Trộn lẫn kết quả khác lần chia dữ liệu:* Kiểm tra `split_id` giữa dữ liệu, checkpoint và file dự đoán trước khi đánh giá hoặc gộp kết quả.
  * *Dồn dự đoán về trung bình hoặc lệch lớp sao:* Theo dõi `Macro-MAE`, sai số theo từng mức sao kèm số mẫu `n` và báo cáo rõ các giới hạn của dữ liệu/nhãn.
* **Quy trình kiểm thử:** Triển khai theo thứ tự phụ thuộc rõ ràng giữa các module; chạy `pytest` trên CPU với dữ liệu nhỏ/tổng hợp để kiểm tra `shape`, khoảng điểm `[1.0, 5.0]`, tính nhất quán `split_id` và luồng chạy trước khi huấn luyện toàn bộ dữ liệu thật.