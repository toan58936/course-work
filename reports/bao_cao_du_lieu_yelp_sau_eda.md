# Báo cáo dữ liệu Yelp sau quy trình EDA

**Đề tài:** Text Regression: dự đoán điểm sao (1–5★) từ nội dung review Yelp
**Nguồn dữ liệu:** Yelp Academic Dataset (`yelp_academic_dataset_review.json`)
**Mã nguồn:** `toan58936/course-work`
**Split ID:** `8cf09ae2933a` (seed = 42, chia phân tầng theo sao 70/15/15)

---

## 1. Tóm tắt điều hành

Bộ dữ liệu 60,000 review sau EDA có chất lượng tốt và đủ điều kiện để chuyển sang giai đoạn huấn luyện mà **không cần chỉnh sửa nội dung dữ liệu**.

| Hạng mục | Kết luận |
|---|---|
| Chia tập Train/Val/Test | Đồng đều, lệch tối đa 0.01% giữa các tập |
| Phân phối nhãn | Lệch về 5★ (46.2%), là phân phối tự nhiên, giữ nguyên |
| Nhiễu cục bộ trong văn bản | Rất thấp (0.053%) |
| Nhiễu nhãn | Thấp (khoảng 0.36% Train lệch ≥ 2.5★) |
| Độ dài văn bản | 12.4% review vượt 256 token, tập trung ở nhãn 1–2★ |
| Rò rỉ theo thực thể | Có hiện diện ở mức vừa phải theo `business_id`, cần ghi nhận như hạn chế |

**Các quyết định rút ra:** giữ nguyên `split_id` và phân phối tự nhiên; không loại mẫu hay gán lại nhãn; coi độ dài chuỗi là quyết định cấu hình (256 so với 512) chứ không phải lỗi dữ liệu; báo cáo kết quả theo từng mức sao và theo nhóm business đã/chưa thấy.

---

## 2. Quy mô và cấu trúc dữ liệu

- **Tổng số mẫu:** 60,000 review
- **Các cột:** `review_id`, `user_id`, `business_id`, `text`, `stars`
- **Số user duy nhất:** 53,187 (trung bình 1.13 review/user)
- **Số business duy nhất:** 33,462 (trung bình 1.79 review/business)

| Tập | Số mẫu |
|---|---|
| Train | 41,999 |
| Val | 9,001 |
| Test | 9,000 |

Lệch 1 mẫu so với 42,000 / 9,000 / 9,000 do làm tròn khi chia phân tầng, không ảnh hưởng đến kết quả.

---

## 3. Phân phối nhãn (điểm sao)

| Sao | 1★ | 2★ | 3★ | 4★ | 5★ |
|---|---|---|---|---|---|
| Train (%) | 15.30 | 7.79 | 9.90 | 20.79 | 46.23 |
| Val (%) | 15.30 | 7.79 | 9.90 | 20.79 | 46.23 |
| Test (%) | 15.30 | 7.79 | 9.90 | 20.78 | 46.23 |

**Nhận xét**
- Việc chia phân tầng cho kết quả gần như tuyệt đối: ba tập có cùng phân phối.
- Dữ liệu lệch về phía 5★ và 1★, trong khi 2★ và 3★ là các lớp hiếm. Điều này kéo theo mô hình hồi quy có xu hướng đoán về giá trị trung bình, nên các lớp giữa thường có sai số khó giảm.
- Điểm sao trung bình của Train xấp xỉ 3.75. Dự đoán hằng số (`mean_predictor`) có RMSE khoảng 1.48 (tính từ phân phối nhãn ở trên).
- **Quyết định:** giữ phân phối tự nhiên; báo cáo MAE/RMSE theo từng mức sao cùng Macro-MAE.

---

## 4. Độ dài văn bản

| Chỉ số (Train) | Giá trị |
|---|---|
| Ký tự trung bình | 564.7 |
| Số từ trung bình | 104.7 |
| Trung vị (p50) | 74 từ |
| p90 / p95 / p99 | 218 / 290 / 488 từ |
| Tối đa | 975 từ |

Tỉ lệ review vượt ngưỡng token (ước lượng token = số từ × 1.3):

| Tập | > 256 token | > 512 token |
|---|---|---|
| Train | 12.42% | 1.94% |
| Val | 12.45% | 2.00% |
| Test | 11.97% | 2.00% |

### Độ dài theo mức sao

| Sao | Số mẫu | Từ TB | p90 | > 256 tok (%) | > 512 tok (%) |
|---|---|---|---|---|---|
| 1★ | 9,180 | 131.7 | 271 | 18.83 | 4.08 |
| 2★ | 4,672 | 133.6 | 276 | 20.40 | 3.23 |
| 3★ | 5,939 | 124.5 | 251 | 17.56 | 2.73 |
| 4★ | 12,471 | 108.8 | 226 | 13.61 | 1.72 |
| 5★ | 27,738 | 84.5 | 173 | 7.19 | 0.98 |

Theo nhóm cảm xúc: nhóm chê (1–2★) trung bình 132.4 từ, nhóm trung lập (3★) 124.5 từ, nhóm khen (4–5★) 92.0 từ. Độ dài và điểm sao có tương quan âm.

**Nhận xét**
- Review càng tiêu cực càng dài, nên việc cắt ở 256 token gây thiệt hại không đều: khoảng 19–20% review 1–2★ bị cắt so với 7.2% review 5★.
- Đây là lý do mạnh nhất để thử nghiệm cấu hình 512 token hoặc chiến lược `head_tail`.
- **Lưu ý:** số token mới là ước lượng. Cần đếm lại bằng tokenizer thật (BERT, RoBERTa, DistilBERT) trước khi chốt cấu hình.

---

## 5. Độ sạch của dữ liệu

### 5.1 Cấp bản ghi
- Không có giá trị null ở các cột `text`, `review_id`, `user_id`, `business_id`, `stars`.
- Kiểm tra trùng lặp nội bộ và giao thoa văn bản giữa các tập được thực hiện ở mục 4.4 của notebook (cần xác nhận lại số liệu từ biểu đồ trước khi đưa vào báo cáo cuối).

### 5.2 Nhiễu cục bộ trong chuỗi

| Loại nhiễu | Tổng (60k) | Tỉ lệ (%) | Train | Val | Test |
|---|---|---|---|---|---|
| URL (http/www) | 2 | 0.003 | 2 | 0 | 0 |
| Hashtag chữ | 0 | 0.000 | 0 | 0 | 0 |
| Rác scraping `... (more)` | 0 | 0.000 | 0 | 0 | 0 |
| Lỗi mã hóa (mojibake) | 0 | 0.000 | 0 | 0 | 0 |
| Lặp đoạn nội bộ (≥ 10 từ) | 30 | 0.050 | 17 | 7 | 6 |
| **Tổng mẫu dính ≥ 1 lỗi** | **32** | **0.053** | 19 | 7 | 6 |

Hàm `clean_noise()` chỉ làm thay đổi 2 review trong Train (0.00%).

**Nhận xét**
- Dữ liệu đã sạch, nhiễu cục bộ gần như không đáng kể.
- Văn bản trong các ví dụ quan sát được đều ở dạng chữ thường (lowercase), cho thấy dữ liệu đã qua tiền xử lý. Cần xác định bước nào thực hiện việc này vì nó ảnh hưởng đến việc chọn mô hình cased hay uncased.
- Việc hashtag và mojibake bằng đúng 0 là hợp lý với dữ liệu đã tiền xử lý, nhưng nên kiểm tra nhanh regex trên chuỗi mẫu để chắc chắn.

---

## 6. Nhóm review dạng `Update:` / `Revised review:`

| Chỉ số | Giá trị |
|---|---|
| Số review phát hiện | 224 / 60,000 (0.37%) |
| Phân bố theo tập | Train 156, Val 32, Test 36 |
| Độ dài trung bình | 224.0 từ (gấp 2.15 lần review thường: 104.1 từ) |
| Tỉ lệ > 256 token | 41.5% (review thường: 12.2%) |
| Mốc Update rơi sau token 256 | 38 ca (17.0% nhóm Update) |
| Được giữ lại bằng 512 + `head_tail` | 31 / 38 (81.6%) |

### Kiểm tra "đảo chiều cảm xúc" (Polarity Flip)

Dùng bộ chấm TF-IDF + Ridge chấm riêng nửa đầu và nửa cuối review, so với nhóm đối chứng (review không Update, cùng phân bố độ dài, lấy từ Val, 200 lần lấy mẫu).

| Nhóm | Số mẫu | Tỉ lệ đảo chiều | Chênh lệch đầu–cuối TB |
|---|---|---|---|
| Update | 221 | 21.3% | 0.748★ |
| Đối chứng (không Update) | cùng cỡ | 16.4% ± 2.3% | 0.672★ |

**Nhận xét**
- Nhóm Update chiếm tỉ lệ rất nhỏ (0.37%), nên tác động lên chỉ số tổng thể là không đáng kể. Chỉ khoảng 38 review (0.06% toàn tập) bị mất đoạn Update ở ngưỡng 256.
- Review bình thường cũng "đảo chiều" khoảng 16% theo bộ chấm này, nên phần lớn tỉ lệ 21.3% là nhiễu của bộ chấm. Phần dư của nhóm Update chỉ khoảng 5 điểm phần trăm.
- Với 221 mẫu, khoảng tin cậy 95% của tỉ lệ 21.3% (khoảng 16–27%) vẫn chứa mức 16.4%. Do đó chưa đủ bằng chứng thống kê để kết luận Update khác biệt rõ rệt.
- Một số ví dụ in ra cho thấy bộ chấm không ổn định (ví dụ nửa cuối tích cực nhưng bị chấm rất thấp), và có ví dụ giống nhiễu nhãn hơn là review cập nhật.
- **Kết luận:** nhóm Update nên được xem là hiện tượng phụ, không phải căn cứ chính cho quyết định kỹ thuật.

---

## 7. Nhiễu nhãn và review lạc đề

Phát hiện bằng 5-fold Out-of-Fold (TF-IDF + Ridge) chỉ trên tập Train, không dùng Test.

| Chỉ số | Giá trị |
|---|---|
| OOF RMSE (Train) | 0.7767 |
| Mâu thuẫn mạnh (\|lỗi\| ≥ 2.5★) | 152 mẫu (0.36% Train) |
| Cực đoan (\|lỗi\| ≥ 3.0★) | 23 mẫu (0.05% Train) |
| Nghi vấn nhiễu nhãn thuần (ngắn ≤ 256 token, không Update) | 136 mẫu (0.32%) |
| Review báo lỗi hành chính (sai địa chỉ, đóng cửa...) | 411 mẫu (toàn tập) |

### Phân rã theo mức sao (Train)

| Sao | Số mẫu | Lệch ≥ 2.5★ | Tỉ lệ (%) | OOF MAE |
|---|---|---|---|---|
| 1★ | 6,426 | 100 | 1.56 | 0.872 |
| 2★ | 3,270 | 1 | 0.03 | 0.654 |
| 3★ | 4,157 | 0 | 0.00 | 0.615 |
| 4★ | 8,730 | 6 | 0.07 | 0.502 |
| 5★ | 19,416 | 45 | 0.23 | 0.491 |

**Nhận xét**
- Các ca mâu thuẫn tập trung ở nhãn 1★ (100/152 ca). Các ví dụ mạnh nhất cho thấy nhiễu nhãn thật: review khen hết lời gắn 1★, review chê gắn 5★; ngoài ra có ca mỉa mai hoặc hiểu nhầm phủ định.
- Ở 2★ và 3★ gần như không có ca cực đoan, nhưng MAE vẫn 0.62–0.65. Đây là lỗi hồi quy về giá trị trung bình, không phải nhiễu nhãn.
- Tỉ lệ nhiễu khoảng 0.3% là thấp. Việc dùng Huber thay MSE nên được coi là giả thuyết cần kiểm chứng bằng ablation, đặc biệt vì metric chính là RMSE.
- Con số 411 ca "lạc đề hành chính" chưa được kiểm tra độ chính xác của regex (ví dụ cụm `moved to` dễ bắt nhầm câu bình thường).

---

## 8. Rò rỉ theo thực thể (`user_id`, `business_id`)

| Thực thể | Số duy nhất | % ID có > 1 review | % review thuộc ID lặp |
|---|---|---|---|
| `user_id` | 53,187 | 8.39 | 18.79 |
| `business_id` | 33,462 | 33.08 | 62.68 |

Vì chia ngẫu nhiên theo review nên cùng một business có thể nằm ở cả Train và Test. Kiểm tra trên Val bằng baseline TF-IDF + Ridge:

| Nhóm | Số mẫu Val | RMSE |
|---|---|---|
| Business đã xuất hiện ở Train | 5,016 (55.7%) | 0.7270 |
| Business chưa xuất hiện ở Train | 3,985 (44.3%) | 0.7939 |

**Nhận xét**
- Chênh lệch RMSE là 0.067 (khoảng 9% tương đối), cho thấy mô hình dự đoán tốt hơn trên business đã gặp.
- Hai nhóm không hoàn toàn tương đương (business xuất hiện nhiều lần thường là quán đông khách hoặc chuỗi), nên 0.067 là cận trên của mức rò rỉ chứ chưa phải mức rò rỉ thuần.
- **Quyết định:** không chia lại dữ liệu (để giữ `split_id`). Ghi nhận như một hạn chế và báo cáo kết quả Test tách theo hai nhóm business đã/chưa thấy.

---

## 9. Các hạn chế của EDA hiện tại

1. Số token là ước lượng (số từ × 1.3), chưa đếm bằng tokenizer thật.
2. Một số thống kê mô tả ở mục 6–8 tính trên toàn bộ 60,000 mẫu (gồm cả Test). Chỉ mục nhiễu nhãn (OOF) cô lập Test hoàn toàn.
3. Bộ chấm cảm xúc TF-IDF + Ridge nhiễu khi chấm từng nửa review; ngưỡng đảo chiều (1.2★, 2.7, 3.5) là tự chọn.
4. Regex phát hiện `Update:` và review lạc đề chưa được kiểm tra độ chính xác bằng đọc mẫu thủ công.
5. Chưa kiểm tra review không phải tiếng Anh và chưa dùng metadata (thời gian, `useful`).
6. Kết quả baseline TF-IDF + Ridge trên Val/Test chưa có trong phần EDA này.

---

## 10. Quyết định và việc cần làm trước khi huấn luyện

### Giữ nguyên
- `split_id` và phân phối tự nhiên của nhãn.
- Toàn bộ mẫu: không loại, không gán lại nhãn.
- `clean_noise()` giữ như bước phòng ngừa (ảnh hưởng 2 mẫu).

### Việc cần làm
1. Đếm độ dài bằng tokenizer thật của từng mô hình (BERT, RoBERTa, DistilBERT).
2. Chốt cấu hình độ dài: dùng 256 token làm cấu hình chính để so sánh công bằng; coi 512 token và `head_tail` là thí nghiệm ablation.
3. Chạy baseline TF-IDF + Ridge trên Val/Test để có mốc chính thức cho mục tiêu giảm RMSE.
4. Xác định bước nào làm văn bản thành chữ thường và ghi vào tài liệu thiết kế.
5. Xác nhận lại số văn bản trùng giữa các tập từ mục 4.4.
6. Đóng gói và đưa lên Drive: `train.parquet`, `val.parquet`, `test.parquet`, `split_stats.json`, `deep_eda_insights.json`.

### Chuyển sang giai đoạn huấn luyện
- Ablation Huber so với MSE.
- Báo cáo kết quả theo từng mức sao, Macro-MAE, và theo nhóm business đã/chưa thấy.
- Phân tích lỗi cuối dự án dựa trên: nhóm 152 ca mâu thuẫn nhãn, nhãn 1★ (MAE cao nhất) và các review vượt 256 token.

---

## 11. Kết luận

Dữ liệu đủ sạch và cân đối giữa các tập để huấn luyện mô hình hồi quy. Các rủi ro chính không nằm ở lỗi dữ liệu mà ở ba điểm cần xử lý bằng cấu hình và cách báo cáo: **(1)** review tiêu cực dài hơn nên chịu thiệt hại nhiều hơn khi cắt chuỗi, **(2)** các lớp 2–3★ khó dự đoán do hồi quy về trung bình, và **(3)** điểm Test có thể hơi lạc quan do business lặp giữa các tập. Những điểm này nên được phản ánh trung thực trong báo cáo kết quả cuối.
