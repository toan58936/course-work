# Tài liệu Define – Đề tài 7: Text Regression (Yelp)

Bản đặc tả khởi đầu sau yêu cầu gốc · @Toan

Tài liệu này xác định định hướng, mục tiêu, phạm vi, dữ liệu, phương pháp và tiêu chí đánh giá của dự án ngay sau khi tiếp nhận yêu cầu gốc. Mọi quyết định về kiến trúc chi tiết, luồng xử lý và kiểm thử được triển khai ở tài liệu Design; mọi điều chỉnh phát sinh trong quá trình thực thi sau này sẽ được ghi nhận vào `docs/ai_log.md`[cite: 9, 10].

## 1. Tên dự án

Dự đoán điểm cảm xúc liên tục (Sentiment Score) từ văn bản đánh giá khách hàng bằng mô hình hồi quy trên Transformer Encoder (khởi đầu từ BERT, mở rộng đối chiếu các mô hình Transformer và chọn mô hình tốt nhất để cải tiến đưa vào ứng dụng)[cite: 9, 10].

- **Công nghệ:** Pretrained Transformer Encoder + Linear Regression Head[cite: 9, 10].
- **Hành động:** Dự đoán bằng hồi quy (Regression)[cite: 9, 10].
- **Bài toán:** Ước lượng điểm cảm xúc liên tục từ văn bản review[cite: 9, 10].
- **Phạm vi:** Review trong Yelp Dataset (chủ yếu tiếng Anh, giữ nguyên phân phối tự nhiên, không lọc ngôn ngữ); đối chiếu các mô hình theo định hướng đề bài, chọn mô hình hiệu quả nhất để tiếp tục cải tiến và đưa vào ứng dụng[cite: 9, 10].

## 2. Hướng chính

Hướng chính của dự án là **AI dự đoán** (dự đoán điểm số liên tục trên thang `1.0–5.0` từ văn bản review), đồng thời sử dụng mô hình tốt nhất sau đánh giá/cải tiến để phục vụ ứng dụng demo của đề tài[cite: 9, 10].

- **AI dự đoán & ứng dụng mô hình:** Trọng tâm là xây dựng mô hình hồi quy chính xác, đối chiếu các phương án, chọn mô hình tốt nhất để cải tiến thêm và đưa vào chạy trong ứng dụng[cite: 9, 10].
- **Không đặt yêu cầu hạ tầng realtime quy mô lớn hay tối ưu ràng buộc toàn cục:** Ứng dụng phục vụ mục tiêu minh họa và kiểm thử dự đoán ở phạm vi đồ án, không cam kết SLA độ trễ cho hệ thống tải lớn[cite: 9, 10].

## 3. Vấn đề và người dùng

- **Người dùng:** Nền tảng đánh giá dịch vụ/nhà hàng, nhóm phân tích dữ liệu và người dùng trải nghiệm dự đoán điểm review qua ứng dụng[cite: 9, 10].
- **Vấn đề:** Thang sao rời rạc và lệch về các mức sao cao khiến việc so sánh mức độ hài lòng giữa các review còn nhiều hạn chế[cite: 10].
- **Giá trị mang lại:** Ước lượng điểm số liên tục (`1.0–5.0`) trực tiếp từ nội dung văn bản, chọn ra mô hình tốt nhất sau đối chiếu để cải tiến sâu hơn và đưa vào ứng dụng dự đoán[cite: 9, 10]. Vì nhãn huấn luyện là sao nguyên, điểm dự đoán phản ánh mức độ tái tạo thang sao trên dữ liệu hiện có và sẽ được nêu rõ trong mục Giới hạn của báo cáo[cite: 9, 10].

## 4. Mục tiêu

- Xây dựng mô hình hồi quy dự đoán điểm cảm xúc liên tục từ văn bản review và cải thiện rõ rệt so với Baseline (`TF-IDF + Ridge`) cũng như mốc dự đoán trung bình trên cùng dữ liệu cố định[cite: 9, 10].
- **Tiêu chí hiệu năng:** Đạt mục tiêu đồ án (`RMSE < 0.65` và giảm tối thiểu `15%` RMSE so với baseline), đồng thời theo dõi `Macro-MAE` và sai số theo từng mức sao để đánh giá độ cân bằng giữa các lớp[cite: 9, 10].
- **Mục tiêu chọn mô hình & ứng dụng:** So sánh công bằng các mô hình theo kế hoạch để chọn ra mô hình tốt nhất, tiến hành cải tiến có kiểm soát trên mô hình đó và đưa phiên bản tốt nhất vào ứng dụng[cite: 9, 10].

## 5. Phạm vi

- **Bắt buộc:**
  - Chuẩn bị, làm sạch nhẹ và chia dữ liệu phân tầng cố định (`70/15/15`, `seed = 42`) kèm thống kê dữ liệu[cite: 9, 10].
  - Mốc dự đoán trung bình và Baseline `TF-IDF + Ridge`[cite: 10].
  - Huấn luyện mô hình hồi quy Transformer (`BERT + Linear regression head`) và đánh giá đầy đủ[cite: 9, 10].
  - Phân tích lỗi, báo cáo kết quả và ứng dụng phục vụ dự đoán/trình bày kết quả[cite: 9, 10].
- **Mở rộng theo đề bài & hướng cải tiến:**
  - Đối chiếu công bằng với các mô hình Transformer mở rộng theo đề bài (`DistilBERT`, `RoBERTa`)[cite: 9, 10].
  - Sau khi xác định mô hình tốt nhất từ kết quả đánh giá và chẩn đoán lỗi, tập trung cải tiến mô hình đó và đưa vào ứng dụng[cite: 9, 10].
  - Các thí nghiệm tinh chỉnh từng thành phần/tiêu chí có thể triển khai như bước mở rộng có chọn lọc dựa trên kết quả thực nghiệm[cite: 9, 10].
- **Ngoài phạm vi:**
  - Lọc ngôn ngữ tự động, gán lại nhãn thủ công trên toàn bộ tập dữ liệu, hoặc triển khai hệ thống phân tán phục vụ tải lớn[cite: 9, 10].

## 6. Input / Output

| Thành phần | Mô tả |
| --- | --- |
| Input | Một review dạng chuỗi văn bản (chủ yếu tiếng Anh); độ dài chuỗi và chiến lược cắt được cấu hình thống nhất theo từng mô hình/giai đoạn |
| Output | Điểm dự đoán số thực trên thang `1.0–5.0`, được giới hạn (`clip`) về `[1.0, 5.0]` khi suy luận và khi đánh giá |
| Nhãn huấn luyện | Số sao nguyên `1–5` của review, coi như giá trị liên tục |

## 7. Tính năng cốt lõi

1. Đọc, làm sạch nhẹ, lấy mẫu phân tầng và chia dữ liệu (`70/15/15`, `seed = 42`)[cite: 9, 10].
2. Xây dựng mốc dự đoán trung bình và Baseline `TF-IDF + Ridge`[cite: 10].
3. Huấn luyện mô hình hồi quy Transformer và mở rộng đối chiếu các mô hình theo đề bài[cite: 9, 10].
4. Đánh giá hồi quy toàn diện và phân tích lỗi[cite: 9, 10].
5. Chọn mô hình tốt nhất để tiếp tục cải tiến và đưa vào ứng dụng cùng báo cáo/trực quan hóa kết quả[cite: 9, 10].

## 8. Dữ liệu

| Hạng mục | Mô tả |
| --- | --- |
| Nguồn | Yelp Dataset (`review.json`), theo gợi ý của đề bài[cite: 9, 10] |
| Trường dữ liệu | Văn bản review, số sao (`1–5`), `user_id`, `business_id`, `review_id`[cite: 10] |
| Quy mô & phân chia | `60.000` review lấy mẫu phân tầng theo sao, chia `70/15/15` (`41.999` train / `9.001` val / `9.000` test), `seed = 42`[cite: 10] |
| Tiền xử lý | Bỏ review rỗng/thiếu sao hợp lệ, chuẩn hóa khoảng trắng/ký tự lỗi nhẹ, loại bỏ review trùng văn bản ở Val/Test so với Train[cite: 10] |
| Giới hạn | Phân phối sao lệch tự nhiên; có thể tồn tại nhiễu nhãn nhỏ, trùng `user_id`/`business_id` giữa các tập và một phần review không phải tiếng Anh[cite: 10] |
| Dữ liệu dự phòng | Nếu không sử dụng được Yelp Dataset, chuyển sang bộ dữ liệu đánh giá có điểm số theo quy ước của đề tài và giữ nguyên phương pháp[cite: 9, 10] |

## 9. Phương pháp

- **Mốc tham chiếu & Baseline:** Dự đoán trung bình nhãn Train và mô hình `TF-IDF + Ridge` (tối ưu siêu tham số trên tập Val)[cite: 10].
- **Mô hình hồi quy Transformer:** Tách token văn bản, đưa qua Transformer Encoder, gộp biểu diễn câu (Mean pooling có nhân `attention_mask`) và qua lớp `Linear(H -> 1)` để dự đoán điểm liên tục, tối ưu bằng hàm mất mát phù hợp (mặc định Huber hoặc đối chứng MSE theo quy tắc đánh giá)[cite: 10].
- **Chọn mô hình tốt nhất & cải tiến cho ứng dụng:** Sau khi đánh giá và phân tích lỗi các mô hình, chọn mô hình tốt nhất làm nền tảng để cải tiến thêm các điểm còn yếu trước khi đưa vào ứng dụng[cite: 9, 10].

## 10. Sản phẩm

- Mã nguồn dạng module (`src/`) trên GitHub, kèm hướng dẫn cài đặt/chạy (`requirements.txt`, `README.md`)[cite: 10].
- Bộ dữ liệu đã chia cố định và file thống kê phân chia (`split_stats.json`)[cite: 10].
- Trọng số mô hình (`.pt`/`.joblib`), kết quả đánh giá và nhật ký huấn luyện[cite: 10].
- Ứng dụng sử dụng mô hình tốt nhất sau cải tiến cùng giao diện trực quan hóa kết quả / phân tích lỗi và báo cáo dự án[cite: 9, 10].

## 11. Ràng buộc công nghệ

- **Môi trường:** Huấn luyện trên GPU (Kaggle / môi trường có CUDA), bật `fp16` và lưu checkpoint để hỗ trợ tiếp tục hoặc chạy lại an toàn khi ngắt phiên[cite: 10].
- **Tái lập:** Cố định `seed = 42`, khóa `split_id`, đồng bộ mã nguồn và ghi nhận phiên bản thư viện/môi trường khi chạy[cite: 10].
- **Thư viện:** Python, PyTorch, Hugging Face `transformers`, `scikit-learn`, `pandas`, `numpy`[cite: 10].

## 12. Tiêu chí đánh giá

- Đánh giá trên tập Test cố định với giá trị dự đoán được `clip` về `[1.0, 5.0]` (ghi thêm `rmse_raw` khi tham chiếu)[cite: 10].
- **Chỉ số:** `MAE`, `RMSE`, `R²`, `Pearson`, `Spearman`, `MAE/RMSE` theo từng mức sao (kèm số mẫu `n`), `Macro-MAE`, tỉ lệ giảm RMSE so với baseline và chi phí huấn luyện/suy luận[cite: 10].
- **Phân tích lỗi & lựa chọn:** Đối chiếu sai số theo mức sao, độ dài văn bản và các trường hợp dự đoán sai điển hình để làm căn cứ chọn mô hình tốt nhất, cải tiến và báo cáo giới hạn của mô hình[cite: 9, 10].

## 13. Kế hoạch và rủi ro

- **Triển khai theo từng chặng:** Dữ liệu & Baseline -> Mô hình Transformer nền & mở rộng đối chiếu -> Phân tích lỗi, chọn mô hình tốt nhất & cải tiến -> Đưa mô hình vào ứng dụng và hoàn thiện báo cáo[cite: 9, 10].
- **Rủi ro chính:** Ngắt phiên GPU hoặc hết bộ nhớ VRAM khi tăng độ dài chuỗi/batch; dồn dự đoán về trung bình ở các mức sao giữa; nhiễu nhãn và trùng thực thể giữa các tập; trộn lẫn kết quả giữa các lần chia dữ liệu khác nhau[cite: 10].

## 14. Các quyết định đã chốt

- Giữ nguyên phân phối sao tự nhiên của dữ liệu chia phân tầng `70/15/15` (`seed = 42`)[cite: 10].
- Clip điểm dự đoán về `[1.0, 5.0]` khi đánh giá và suy luận[cite: 10].
- So sánh các mô hình theo kế hoạch, chọn ra mô hình tốt nhất để cải tiến và đưa vào ứng dụng[cite: 9, 10].
- Ghi nhận rõ các giới hạn dữ liệu và mô hình trong báo cáo cuối[cite: 10].