# Báo cáo so sánh mô hình và đề xuất mô hình cải tiến

**Đề tài:** Text Regression: dự đoán điểm sao (1–5★) từ review Yelp
**Dữ liệu:** 60,000 review, Test = 9,000 mẫu, `split_id = 8cf09ae2933a`
**Nguồn số liệu:** `model_comparison_summary.csv`, `bootstrap_significance.csv`, `star_diagnostics.csv`, `length_diagnostics.csv`, `merged_test_predictions.csv`, `analysis_payload.json`, `error_samples.json`, `04_error_analysis.ipynb` và 4 biểu đồ (`01`–`04`).

> **Quy ước.** Các số lấy trực tiếp từ file CSV/JSON được ghi như nguyên bản. Số đọc từ hình được đánh dấu *(đọc từ hình)*. Các con số **ước lượng** hoặc **giả thuyết** (mức cải thiện kỳ vọng, thời gian chạy dự kiến) được ghi rõ và cần kiểm chứng bằng thực nghiệm.

---

## 1. Tóm tắt điều hành

**Kết luận:** chọn **RoBERTa-base** làm mô hình chính. Bước cải tiến tiếp theo là **RoBERTa-base v2**: giữ nguyên backbone và đổi từng thành phần một cách có kiểm soát, ưu tiên (1) xử lý độ dài chuỗi, (2) lịch huấn luyện, (3) cải thiện các lớp giữa 2–4★, (4) hàm mất mát.

| Hạng mục | Kết luận |
|---|---|
| Mô hình tốt nhất hiện tại | RoBERTa-base (MSE): Test RMSE **0.5240**, MAE 0.3176, giảm **31.6%** RMSE so với TF-IDF + Ridge |
| Mục tiêu dự án | Đạt cả hai: RMSE < 0.65 và giảm ≥ 15% so với baseline |
| Vì sao RoBERTa thay vì BERT | RoBERTa tốt hơn BERT có ý nghĩa thống kê (ΔRMSE −0.0247, KTC 95% [−0.0376, −0.0125]) và suy luận nhanh hơn một chút (3.77 so với 3.91 ms); BERT chỉ thắng ở thời gian huấn luyện (−2.6 phút) và dung lượng (−58 MB) |
| Vì sao không chọn DistilBERT | Nhanh gấp khoảng 1.9 lần, nhưng RMSE cao hơn khoảng 10% (0.5774 so với 0.5240) và kém hơn rõ ở review dài. Giữ làm phương án nhẹ dự phòng |
| Điểm yếu lớn nhất | Cải thiện tập trung ở 1★ và 5★. Ở 3★ cả ba Transformer **không hơn** baseline; Macro-MAE của RoBERTa là 0.414 so với MAE tổng 0.318 |
| Sàn sai số | Khoảng 0.3% mẫu có lỗi ≥ 2.5★ (nghi nhiễu nhãn). Loại nhóm này, RMSE RoBERTa giảm từ 0.5240 xuống 0.4963 |
| Kỳ vọng thực tế cho v2 | Test RMSE khoảng **0.505–0.515** *(ước lượng, cần kiểm chứng)*, Macro-MAE dưới 0.40 |

---

## 2. Kết quả tổng hợp

| Mô hình | Val RMSE | Test RMSE | Gen. gap | MAE | ±0.5★ | ±1.0★ | Pearson | Spearman |
|---|---|---|---|---|---|---|---|---|
| Mean Predictor | n/a | 1.4787 | n/a | 1.2616 | 20.78% | 30.68% | n/a | n/a |
| TF-IDF + Ridge | n/a | 0.7663 | n/a | 0.5670 | 52.92% | 82.64% | 0.8575 | 0.7784 |
| DistilBERT (MSE) | 0.5710 | 0.5774 | +0.0065 | 0.3720 | 71.54% | 93.04% | 0.9211 | 0.8513 |
| BERT-base (MSE) | 0.5511 | 0.5487 | −0.0024 | 0.3458 | 72.66% | 93.94% | 0.9293 | 0.8605 |
| **RoBERTa-base (MSE)** | **0.5297** | **0.5240** | −0.0057 | **0.3176** | **74.07%** | **95.06%** | **0.9364** | **0.8703** |

Chi phí:

| Mô hình | Tham số (M) | Checkpoint (MB) | Thời gian train (phút, 3 epoch) | Suy luận 9,000 mẫu (s) | ms/review | Ước tính 100k review |
|---|---|---|---|---|---|---|
| TF-IDF + Ridge | n/a | 0.9 | 0.19 | n/a | n/a | n/a |
| DistilBERT | 66.36 | 253.2 | 16.83 | 17.68 | 1.965 | khoảng 3.3 phút |
| BERT-base | 108.89 | 415.5 | 28.89 | 35.23 | 3.914 | khoảng 6.5 phút |
| RoBERTa-base | 124.06 | 473.3 | 31.46 | 33.91 | 3.768 | khoảng 6.3 phút |

Mức giảm RMSE so với baseline (0.7663): DistilBERT **24.7%**, BERT **28.4%**, RoBERTa **31.6%** (KPI `gain_vs_baseline_pct` = 31.62).

**Nhận xét**
- Val và Test khớp nhau (chênh tối đa 0.0065, và Test còn thấp hơn Val ở BERT/RoBERTa), nên không có dấu hiệu lạc quan do chọn theo Val.
- Thời gian phụ thuộc phần cứng và batch size, cần ghi rõ cấu hình đo khi nộp báo cáo.

---

## 3. Phân tích theo hình

### Hình 1: Đường học (`01_learning_curves.png`)
Val RMSE theo epoch 1 → 2 → 3 *(đọc từ hình, khớp với giá trị epoch 3 trong CSV)*:

| Mô hình | Epoch 1 | Epoch 2 | Epoch 3 |
|---|---|---|---|
| DistilBERT | 0.597 | 0.576 | 0.571 |
| BERT | 0.577 | 0.552 | 0.551 |
| RoBERTa | 0.553 | 0.542 | 0.530 |

- Thứ hạng RoBERTa > BERT > DistilBERT giữ nguyên ở mọi epoch, và RoBERTa hội tụ nhanh nhất: sau epoch 1 đã gần bằng BERT sau epoch 3.
- **BERT bão hòa:** Val gần như đứng yên từ epoch 2 sang 3 (0.552 → 0.551) trong khi train loss vẫn giảm. Train loss epoch 3 của BERT thấp hơn RoBERTa nhưng Val lại kém hơn, tức BERT khớp Train chặt hơn mà không tổng quát hóa tốt hơn.
- **RoBERTa và DistilBERT chưa bão hòa ở epoch 3.** RoBERTa vẫn giảm 0.012 từ epoch 2 sang 3. Một phần mức giảm này do learning rate decay về 0 ở cuối, nên vẫn cần thử nghiệm mới biết thêm epoch có giúp hay không.
- Train loss là trung bình chạy trong epoch (có dropout) còn Val tính cuối epoch, nên hai đường không so sánh trực tiếp được.

### Hình 2: Hiệu năng so với tốc độ (`02_pareto_efficiency.png`)
- RoBERTa vừa chính xác nhất vừa nhanh hơn BERT một chút, nên **BERT bị RoBERTa thống trị** về RMSE và tốc độ suy luận.
- Biên Pareto gồm **DistilBERT** (nhanh nhất) và **RoBERTa** (chính xác nhất). BERT chỉ nhỉnh về thời gian huấn luyện và dung lượng.
- Nhãn của DistilBERT bị tiêu đề đè lên trong hình; nên chỉnh vị trí tiêu đề trước khi dùng vào báo cáo.

### Hình 3: Độ chệch có dấu và ma trận nhầm lẫn (`03_rating_bias_and_cm.png`)
- Transformer giảm mạnh thiên lệch ở hai đầu so với baseline. Ở 1★ độ lệch giảm từ +0.85 (TF-IDF) xuống +0.22 (RoBERTa); ở 5★ từ −0.48 xuống −0.16. Một phần độ lệch ở hai đầu là hệ quả của biên [1, 5].
- Ở **4★**, các Transformer lệch dương (khoảng +0.25 đến +0.27), cao hơn baseline (+0.10). Ma trận nhầm lẫn của RoBERTa cho thấy 38.9% review 4★ bị làm tròn thành 5.
- Độ chính xác làm tròn theo từng sao của RoBERTa: 1★ 84.9%, 2★ 47.6%, 3★ 49.8%, 4★ 52.3%, 5★ 89.7%. Lỗi chủ yếu chỉ lệch 1 sao.
- Heatmap mới chỉ có RoBERTa; nên bổ sung các mô hình còn lại.

### Hình 4: RMSE theo độ dài (`04_length_stratified_error.png`)
- RMSE của Transformer gần như phẳng đến 256 token rồi tăng vọt sau điểm cắt.
- TF-IDF gần như không đổi theo độ dài (khoảng 0.75–0.79) vì đọc toàn văn, nên đóng vai trò nhóm đối chứng: phần lớn sự suy giảm của Transformer ở nhóm dài là do bị cắt, không chỉ do review dài vốn khó.
- Nhóm > 512 token có 155 mẫu, nên mỗi điểm có sai số lớn.

---

## 4. Phân tích từ các file kết quả

### 4.1 Kiểm định bootstrap (`bootstrap_significance.csv`)

| So sánh | ΔRMSE | KTC 95% | p | Ý nghĩa |
|---|---|---|---|---|
| TF-IDF so với Mean | −0.7125 | [−0.7313, −0.6940] | 0.0000 | Có |
| DistilBERT so với TF-IDF | −0.1888 | [−0.2043, −0.1732] | 0.0000 | Có |
| BERT so với DistilBERT | −0.0287 | [−0.0386, −0.0189] | 0.0000 | Có |
| RoBERTa so với BERT | −0.0247 | [−0.0376, −0.0125] | 0.0000 | Có |

Thứ hạng giữa các mô hình là vững. Khoảng tin cậy của RoBERTa so với BERT khá rộng: lợi thế thật có thể chỉ khoảng 0.013 RMSE, nên dùng cách nói "tốt hơn có ý nghĩa thống kê" thay vì "vượt trội".

### 4.2 Sai số theo từng mức sao (tính từ `merged_test_predictions.csv`)

RMSE:

| Sao | n | TF-IDF | DistilBERT | BERT | RoBERTa |
|---|---|---|---|---|---|
| 1★ | 1,377 | 1.083 | 0.635 | 0.577 | 0.519 |
| 2★ | 701 | 0.809 | 0.751 | 0.731 | 0.693 |
| 3★ | 891 | **0.759** | 0.821 | 0.797 | 0.787 |
| 4★ | 1,870 | **0.635** | 0.633 | 0.637 | 0.630 |
| 5★ | 4,161 | 0.683 | 0.410 | 0.364 | 0.336 |

MAE theo sao và Macro-MAE:

| Sao | TF-IDF | DistilBERT | BERT | RoBERTa |
|---|---|---|---|---|
| 1★ | 0.846 | 0.306 | 0.272 | 0.221 |
| 2★ | 0.647 | 0.590 | 0.577 | 0.566 |
| 3★ | 0.611 | 0.652 | 0.625 | 0.616 |
| 4★ | 0.514 | 0.519 | 0.526 | 0.510 |
| 5★ | 0.476 | 0.231 | 0.190 | 0.157 |
| **Macro-MAE** | 0.619 | 0.460 | 0.438 | **0.414** |

**Phát hiện chính:** mức giảm RMSE tổng thể đến chủ yếu từ 1★ và 5★ (khoảng 60% dữ liệu). Ở 3★ cả ba Transformer đều kém hơn TF-IDF (RMSE 0.787–0.821 so với 0.759), và ở 4★ chỉ ngang baseline. Chỉ 2★ cải thiện vừa phải. Vì vậy con số 0.524 là đúng nhưng chưa phản ánh việc các lớp giữa vẫn khó; báo cáo cuối cần nêu cả Macro-MAE và chỉ số theo từng sao.

### 4.3 Sai số theo độ dài (`length_diagnostics.csv`)

| Nhóm token | n | % | TF-IDF | DistilBERT | BERT | RoBERTa |
|---|---|---|---|---|---|---|
| ≤ 64 | 3,008 | 33.42 | 0.7482 | 0.5577 | 0.5352 | 0.5133 |
| 65–128 | 2,830 | 31.44 | 0.7721 | 0.5668 | 0.5329 | 0.5209 |
| 129–256 | 2,206 | 24.51 | 0.7760 | 0.5603 | 0.5342 | 0.5032 |
| 257–512 (bị cắt) | 801 | 8.90 | 0.7857 | 0.6633 | 0.6246 | 0.5783 |
| > 512 (cắt sâu) | 155 | 1.72 | 0.7643 | 0.8466 | 0.8144 | 0.7370 |

- Review > 256 token chiếm 10.62% Test (956 mẫu). RoBERTa có RMSE 0.6068 ở nhóm này so với 0.5133 ở nhóm ≤ 256 (chênh +0.0936).
- Ở nhóm > 512, DistilBERT (0.847) và BERT (0.814) **tệ hơn baseline** (0.764); chỉ RoBERTa (0.737) nhỉnh hơn.
- **Cận trên của cải thiện nếu giải quyết hết vấn đề cắt chuỗi:** nếu nhóm dài đạt cùng sai số với nhóm ngắn thì RMSE RoBERTa giảm từ 0.5240 xuống khoảng 0.5133, tức khoảng 0.011 (2%). Đây là cận trên lạc quan vì review dài vốn khó hơn; mức đạt được thực tế sẽ thấp hơn.

### 4.4 Cấu trúc sai số của RoBERTa

| Ngưỡng \|lỗi\| | Số mẫu (% Test) | RMSE sau khi loại nhóm đó |
|---|---|---|
| ≥ 3.0 | 12 (0.13%) | 0.5081 |
| ≥ 2.5 | 26 (0.29%) | 0.4963 |
| ≥ 2.0 | 57 (0.63%) | 0.4811 |
| ≥ 1.5 | 164 (1.82%) | 0.4448 |

- Top 1% mẫu sai nặng nhất chiếm **21.2%** tổng bình phương sai số (KPI `top1_mse_share_pct`), top 5% chiếm 45.7%, top 10% chiếm 62.5%.
- Tỉ lệ 0.29% ở ngưỡng 2.5★ gần khớp với EDA trên Train (0.36%), nên mức nhiễu nhãn khoảng 0.3% được xác nhận bằng một mô hình mạnh hơn.
- 22 mẫu (0.24%) có cả ba Transformer sai hơn 2★ (KPI `consensus_n`); 11 mẫu thì cả bốn mô hình đều sai ≥ 2★. Ví dụ đầu tiên trong `error_samples.json` (nhãn 1★ nhưng nội dung trung tính đến khen, nhãn 5★ nhưng nội dung chê) trông như nhãn sai thật.
- Hướng sai cân bằng (28 đoán cao, 29 đoán thấp ở ngưỡng ≥ 2), nên không có thiên lệch một chiều.
- Review dài chỉ hơi được đại diện nhiều hơn trong nhóm sai lớn (15.9–19.2% so với 10.62% tỉ lệ chung). Cắt chuỗi góp phần nhưng không phải nguyên nhân chính của sai số lớn.
- Ba Transformer dự đoán rất giống nhau (tương quan dự đoán thô 0.973–0.985), nên ensemble khó mang lại nhiều: sai số còn lại có tính hệ thống (nhiễu nhãn, câu mơ hồ).

### 4.5 Dự đoán thô vượt ngoài [1, 5]
Tỉ lệ dự đoán thô nằm ngoài [1, 5]: DistilBERT 13.16%, BERT 21.02%, RoBERTa 25.22%. Clip gần như không đổi RMSE (RoBERTa 0.5255 → 0.5240), nên đây không phải lỗi mà phản ánh nhãn có biên. Có thể thử đầu ra bị chặn (ví dụ `1 + 4·sigmoid`) nếu muốn gọn hơn.

### 4.6 Ghi chú về `error_samples.json`
File gồm 232 mẫu được chọn có chủ đích theo thẻ (`worst_roberta` 120, `truncated` 67, `win_ridge` 48, `win_distil` 40, `consensus` 22). Dùng để minh họa và đọc tay, **không** dùng để tính thống kê chung; mọi con số tổng thể lấy từ `merged_test_predictions.csv`.

---

## 5. So sánh đa tiêu chí và chọn mô hình chính

### 5.1 Ma trận quyết định

| Tiêu chí | DistilBERT | BERT-base | RoBERTa-base | Tốt nhất |
|---|---|---|---|---|
| Test RMSE | 0.5774 | 0.5487 | **0.5240** | RoBERTa |
| Macro-MAE | 0.4596 | 0.4380 | **0.4140** | RoBERTa |
| RMSE review > 256 token | 0.696 | 0.659 | **0.607** | RoBERTa |
| Suy luận (ms/review) | **1.965** | 3.914 | 3.768 | DistilBERT |
| Thời gian huấn luyện (phút) | **16.83** | 28.89 | 31.46 | DistilBERT |
| Dung lượng checkpoint (MB) | **253.2** | 415.5 | 473.3 | DistilBERT |
| Ổn định Val–Test (gen. gap) | +0.0065 | −0.0024 | −0.0057 | RoBERTa |

(RMSE nhóm > 256 token của DistilBERT và BERT được tính gộp từ `length_diagnostics.csv`, trọng số theo số mẫu của hai nhóm.)

### 5.2 Điểm tổng hợp có trọng số

Mỗi tiêu chí được chuẩn hóa min–max trên ba mô hình (1 = tốt nhất, 0 = kém nhất), rồi lấy trung bình có trọng số. **Trọng số là giả định của người làm báo cáo**, nên được thử ở ba kịch bản.

| Kịch bản | RMSE | Macro-MAE | RMSE dài | Suy luận | Train | Dung lượng | **DistilBERT** | **BERT** | **RoBERTa** |
|---|---|---|---|---|---|---|---|---|---|
| Cân bằng | 0.35 | 0.15 | 0.10 | 0.20 | 0.10 | 0.10 | 0.400 | 0.345 | **0.615** |
| Ưu tiên chính xác | 0.40 | 0.20 | 0.10 | 0.15 | 0.08 | 0.07 | 0.300 | 0.384 | **0.711** |
| Ưu tiên chi phí | 0.25 | 0.10 | 0.05 | 0.30 | 0.15 | 0.15 | **0.600** | 0.268 | 0.422 |

**Đọc kết quả**
- RoBERTa thắng ở hai kịch bản đầu. DistilBERT chỉ thắng khi chi phí chiếm trọng số lớn hơn độ chính xác (kịch bản thứ ba, chi phí 60%).
- BERT không thắng ở kịch bản nào, nên không có lý do chọn BERT làm mô hình chính.
- Chuẩn hóa min–max trên chỉ ba mô hình làm phóng đại chênh lệch nhỏ (ví dụ 3.77 so với 3.91 ms), nên điểm số chỉ dùng để so sánh tương đối, không phải thước đo tuyệt đối.

### 5.3 Vì sao chi phí của RoBERTa chấp nhận được
- Người dùng của đề tài là các nền tảng đánh giá và nhà phân tích dữ liệu, chủ yếu xử lý theo lô. Ở 3.77 ms/review, 100k review mất khoảng 6.3 phút, tức khác DistilBERT chỉ khoảng 3 phút.
- Chênh lệch chất lượng (RMSE cao hơn 10% ở DistilBERT, và kém hơn rõ ở review dài) quan trọng hơn chênh lệch 3 phút cho 100k review.
- Nếu sau này cần suy luận gần thời gian thực với lưu lượng rất lớn, DistilBERT là phương án thay thế hợp lý; đề xuất giữ làm "mô hình nhẹ" trong báo cáo.

### 5.4 Quyết định
- **Mô hình chính:** RoBERTa-base (regression head, mean pooling).
- **Mô hình nhẹ dự phòng:** DistilBERT.
- **BERT-base:** giữ làm điểm so sánh trong báo cáo, không phát triển tiếp.

---

## 6. Mô hình cải tiến tiếp theo: RoBERTa-base v2

### 6.1 Nguyên tắc
Giữ backbone RoBERTa-base và cải tiến theo bằng chứng đã đo được. Mỗi thành phần được thử **riêng** trước (đổi đúng một biến), rồi mới kết hợp những thay đổi thực sự giúp ích. Cách này tránh tình trạng không biết cải thiện đến từ đâu, như khi preset `roberta_v2` hiện tại đổi bốn yếu tố cùng lúc (độ dài, chiến lược cắt, số epoch, batch/tích lũy).

### 6.2 Các thành phần cải tiến, xếp theo ưu tiên

| # | Thành phần | Bằng chứng | Thay đổi | Mức cải thiện kỳ vọng *(giả thuyết)* | Chi phí | Rủi ro |
|---|---|---|---|---|---|---|
| 1 | **Lịch huấn luyện** | Val RMSE của RoBERTa còn giảm 0.012 giữa epoch 2 và 3 (hình 1) | 5 epoch thay vì 3 | −0.003 đến −0.010 | +67% thời gian train (khoảng 52 phút) | Thấp; có thể quá khớp nên chọn checkpoint theo Val |
| 2 | **Cắt chuỗi** | RMSE nhóm > 256 là 0.607 so với 0.513; cận trên cải thiện 0.011 | (a) `head_tail` ở 256; (b) `max_length=512` có gom batch theo độ dài | (a) 0 đến −0.005; (b) −0.003 đến −0.008 | (a) không đổi; (b) xem 6.3 | Trung bình; (b) tốn thời gian nếu không gom batch |
| 3 | **Các lớp giữa 2–4★** | 3★ RMSE 0.787 (kém hơn baseline 0.759), Macro-MAE 0.414, 38.9% 4★ → 5 | Thêm đầu phân loại phụ 5 lớp (loss = hồi quy + hệ số × cross-entropy), điểm cuối là kỳ vọng hoặc trung bình có trọng số | 0 đến −0.010, và Macro-MAE dưới 0.40 | +1 lớp tuyến tính, thời gian gần như không đổi | Trung bình; cần chỉnh hệ số, có thể lệch RMSE tổng |
| 4 | **Hàm mất mát** | 0.3% mẫu lỗi ≥ 2.5★; top 1% mẫu chiếm 21.2% MSE | So sánh Huber (δ = 1.0) với MSE trên RoBERTa | −0.003 đến +0.003 (có thể làm RMSE tệ hơn) | Như một lần train bình thường | Metric là RMSE nên Huber có thể kéo dự đoán về trung vị, làm RMSE tệ đi; giữ chỉ khi Val RMSE cải thiện |
| 5 | **Hiệu chuẩn sau huấn luyện** | Lệch có dấu ở 4★ (+0.27) và 1★ (+0.22) | Hồi quy isotonic trên Val (dự đoán thô → điểm hiệu chuẩn), áp dụng lên Test | 0 đến −0.003 | Gần như không có | Thấp; chỉ sửa độ lệch theo điểm dự đoán, không sửa độ lệch theo nhãn thật |

**Lý do xếp thứ tự:** thứ tự dựa trên tỉ lệ lợi ích trên chi phí và độ mạnh của bằng chứng. Epoch và cắt chuỗi có bằng chứng trực tiếp từ hình; thành phần 3 giải quyết điểm yếu lớn nhất nhưng kết quả chưa chắc; Huber được xếp thấp vì vừa chưa chắc có lợi vừa có rủi ro với metric RMSE.

### 6.3 Lưu ý về chi phí của `max_length=512`
Với batch 16 và 10.62% review dài hơn 256 token, xác suất một batch chứa ít nhất một review > 256 token là khoảng **83%** (khoảng 59% với batch 8). Vì padding động đệm theo review dài nhất trong batch, phần lớn batch sẽ bị kéo lên độ dài lớn hơn nhiều. Nếu không gom batch theo độ dài (bucket/sort theo độ dài), thời gian mỗi epoch có thể tăng đáng kể *(ước lượng 1.3–1.8 lần, cần đo thực tế)*. Phương án giảm: lấy mẫu gom nhóm theo độ dài (length-bucketed sampler) và dùng gradient accumulation để giữ batch hiệu dụng bằng 16.

### 6.4 Không đề xuất ở giai đoạn này
- **Backbone lớn hơn hoặc khác họ** (RoBERTa-large, DeBERTa-v3): vượt phạm vi so sánh BERT/RoBERTa/DistilBERT của đề tài và tốn thời gian gấp nhiều lần; nên nhắc như hướng mở rộng.
- **Ensemble nhiều mô hình:** các Transformer dự đoán rất giống nhau (tương quan 0.97–0.985) nên lợi ích thấp, trong khi chi phí suy luận tăng gấp nhiều lần.
- **Loại bỏ hoặc gán lại nhãn nhiễu:** chỉ khoảng 0.3% mẫu, và việc gán lại dựa trên chính mô hình sẽ làm sai lệch đánh giá. Giữ làm tài liệu phân tích lỗi.

---

## 7. Kế hoạch thực nghiệm

Nguyên tắc: quyết định bằng **Val** (kèm paired bootstrap trên Val), tập Test chỉ chạy **một lần** cho cấu hình cuối. Tất cả dùng seed 42 trước, rồi thêm 2 seed cho cấu hình cuối.

| Thí nghiệm | Thay đổi (so với RoBERTa-MSE hiện tại) | Thời gian ước tính *(giả định cùng phần cứng)* | Tiêu chí giữ lại |
|---|---|---|---|
| E1 | `head_tail` ở `max_length=256` | khoảng 31 phút | Val RMSE giảm ≥ 0.003 |
| E2 | `max_length=512` + gom batch theo độ dài | khoảng 40–60 phút | Val RMSE giảm ≥ 0.003 và RMSE nhóm > 256 giảm |
| E3 | 5 epoch | khoảng 52 phút | Val RMSE giảm ≥ 0.003, không quá khớp (epoch cuối không tệ hơn epoch tốt nhất đáng kể) |
| E4 | Huber (δ = 1.0) | khoảng 31 phút | Val RMSE giảm (không chỉ MAE) |
| E5 | Đầu phân loại phụ 5 lớp | khoảng 32 phút | Macro-MAE giảm và RMSE không tăng |
| E6 | Hiệu chuẩn isotonic trên Val | vài giây | Val (qua cross-validation trên Val) RMSE giảm |
| **Cuối** | Kết hợp những thay đổi được giữ lại | khoảng 60–90 phút | Test RMSE, Macro-MAE, so với RoBERTa-MSE bằng bootstrap |
| Seed bổ sung | Cấu hình cuối với 2 seed khác | khoảng 2 × thời gian cuối | Độ lệch chuẩn giữa các seed |

Tổng thời gian GPU ước tính khoảng **5–7 giờ** *(ước lượng, phụ thuộc phần cứng)*.

### Tiêu chí thành công cho v2
- Test RMSE giảm so với 0.5240, có ý nghĩa theo paired bootstrap (KTC 95% không chứa 0).
- Macro-MAE xuống dưới 0.40 (hiện 0.414), và RMSE ở 1★ và 5★ không tệ đi.
- RMSE nhóm > 256 token thu hẹp khoảng cách với nhóm ≤ 256 (hiện chênh +0.094).
- Chi phí suy luận không vượt quá khoảng 1.5 lần RoBERTa hiện tại.

### Kỳ vọng thực tế
Do nhiễu nhãn khoảng 0.3% tạo sàn sai số khoảng 0.49–0.50 (RMSE khi bỏ nhóm lỗi ≥ 2.5★ là 0.4963), mục tiêu hợp lý cho v2 là Test RMSE khoảng **0.505–0.515** *(ước lượng, chưa kiểm chứng)*. Cải thiện lớn hơn mức này khó đạt nếu chỉ thay đổi cấu hình huấn luyện.

---

## 8. Hạn chế và rủi ro

1. Mọi kết quả hiện tại là **MSE, một seed, 3 epoch**; chưa có Huber, `head_tail`, 512 hay seed khác. Khoảng tin cậy bootstrap chỉ phản ánh sai số lấy mẫu của Test, không phản ánh biến thiên giữa các lần huấn luyện.
2. Số liệu thời gian thiếu thông tin phần cứng và batch size; không so sánh trực tiếp với môi trường khác.
3. Sai số theo nhóm độ dài > 512 dựa trên 155 mẫu, nên cần thận trọng khi kết luận từng điểm.
4. Chia dữ liệu ngẫu nhiên theo review: khoảng 55.7% review Val thuộc business đã xuất hiện ở Train, và RMSE của baseline trên nhóm này thấp hơn (0.7270 so với 0.7939). Điểm Test của Transformer có thể hơi lạc quan với business hoàn toàn mới; nên báo cáo thêm RMSE theo hai nhóm này.
5. Nhiễu nhãn chưa được xác minh bằng đọc tay toàn bộ; 22 ca đồng thuận nên được xem xét thủ công trước khi kết luận là nhãn sai.
6. Các con số "mức cải thiện kỳ vọng" ở mục 6 là giả thuyết, không phải kết quả đo.


## 9. Kết luận

RoBERTa-base là mô hình chính phù hợp nhất cho bài toán: chính xác nhất ở mọi chỉ số chất lượng, tốt hơn BERT có ý nghĩa thống kê, và chi phí huấn luyện hay suy luận chỉ cao hơn DistilBERT ở mức chấp nhận được với cách dùng theo lô của đề tài. Điểm đáng cải thiện nhất không nằm ở việc đổi sang backbone khác mà ở **cách dùng RoBERTa**: lịch huấn luyện, xử lý review dài, và các lớp giữa 2–4★ nơi mô hình chưa hơn baseline. Kế hoạch ở mục 7 cho phép kiểm chứng từng thay đổi riêng lẻ trước khi kết hợp, để kết luận cuối cùng có cơ sở và giải thích được.
