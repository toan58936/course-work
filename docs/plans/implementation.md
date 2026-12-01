# Kế hoạch triển khai (Bản mock báo cáo) — Đề tài 7: Text Regression (Yelp)



---

## 1. Tổng quan lộ trình triển khai

Lộ trình triển khai được chia thành 5 giai đoạn nối tiếp nhau để đảm bảo dữ liệu nhất quán, mô hình nền được đối chiếu công bằng, phiên bản mô hình tốt nhất được cải tiến có trọng tâm, và ứng dụng cùng báo cáo được hoàn thiện đúng hạn:

| Giai đoạn | Nội dung trọng tâm | Mốc / Trạng thái mô phỏng |
|---|---|---|
| **Giai đoạn 1** | Khởi tạo môi trường, cấu trúc thư mục, chuẩn hóa và chia tập dữ liệu phân tầng | Mốc 1 — Hoàn tất |
| **Giai đoạn 2** | Xây dựng mốc tham chiếu, Baseline hồi quy và khung mô hình Transformer thống nhất | Mốc 1 — Hoàn tất |
| **Giai đoạn 3** | Huấn luyện đối chiếu các mô hình, đánh giá tập kiểm thử và chẩn đoán sai số | Mốc 2 — Hoàn tất |
| **Giai đoạn 4** | Nâng cấp mô hình tốt nhất để phục vụ ứng dụng và kiểm thử suy luận | Mốc 2 / Đang chốt |
| **Giai đoạn 5** | Hoàn thiện ứng dụng, trực quan hóa kết quả/lỗi, tổng hợp nhật ký và báo cáo | Mốc 3 — Đang hoàn thiện |

---

## 2. Chi tiết từng giai đoạn

### Giai đoạn 1: Dữ liệu & Khóa phân chia (`data`)
- **Công việc chính:** Làm sạch văn bản nhẹ, lấy mẫu phân tầng theo mức sao (`60.000` mẫu, chia `70/15/15`, `seed = 42`), loại bỏ các đánh giá trùng nội dung giữa tập kiểm định/kiểm thử và tập huấn luyện, đồng thời sinh mã nhận diện phân chia (`split_id`).
- **Tiêu chí hoàn tất:** Bộ dữ liệu chia cố định có phân phối đồng đều giữa các tập, không rò rỉ trùng văn bản sang tập huấn luyện, và `split_id` được kiểm soát xuyên suốt.

### Giai đoạn 2: Mốc tham chiếu, Baseline & Mô hình hồi quy (`src/`)
- **Công việc chính:** Thiết lập mốc dự đoán trung bình và mô hình baseline (`TF-IDF + Ridge` tối ưu siêu tham số trên tập validation); xây dựng kiến trúc hồi quy Transformer (`Mean pooling` có nhân `attention_mask`, `dropout`, đầu ra tuyến tính cho điểm liên tục), hàm mất mát và cơ chế lưu checkpoint an toàn.
- **Tiêu chí hoàn tất:** Các mô hình chạy thử thành công trên dữ liệu mẫu, điểm dự đoán được giới hạn (`clip`) trong `[1.0, 5.0]`, và luồng huấn luyện/đánh giá hoạt động ổn định.

### Giai đoạn 3: Đánh giá đối chiếu & Chẩn đoán lỗi (`notebooks/`, `reports/`)
- **Công việc chính:** Huấn luyện và so sánh công bằng các mô hình hồi quy trên cùng bộ dữ liệu; đánh giá trên tập test cố định với các chỉ số `RMSE`, `MAE`, `Macro-MAE`, `R²`, tương quan và sai số theo từng mức sao; phân tích các nhóm lỗi điển hình (như văn bản dài bị cắt, các mức sao giữa hoặc ca sai biệt lớn).
- **Tiêu chí hoàn tất:** Xác định được mô hình nền tốt nhất dựa trên bằng chứng định lượng và chẩn đoán lỗi, làm cơ sở cho bước nâng cấp phục vụ ứng dụng.

### Giai đoạn 4: Nâng cấp mô hình tốt nhất cho ứng dụng
- **Công việc chính:** Áp dụng các cải tiến có trọng tâm lên mô hình tốt nhất đã chọn (mở rộng độ dài chuỗi kết hợp chiến lược giữ đầu–cuối cho đánh giá dài, tinh chỉnh lịch huấn luyện và hàm mất mát, lưu checkpoint tốt nhất theo tập validation), sau đó đánh giá lại trên tập test và kiểm thử suy luận trên các câu mẫu.
- **Tiêu chí hoàn tất:** Có phiên bản mô hình chính ổn định, cải thiện rõ rệt so với baseline và sẵn sàng nạp vào ứng dụng.

### Giai đoạn 5: Ứng dụng, Trực quan hóa & Báo cáo (`app/`, `docs/`, `reports/`)
- **Công việc chính:** Tích hợp mô hình chính vào ứng dụng dự đoán điểm đánh giá, hoàn thiện giao diện hiển thị kết quả/phân tích lỗi, cập nhật tài liệu đặc tả (`Define`, `Design`), nhật ký làm việc với AI và báo cáo tổng kết.
- **Tiêu chí hoàn tất:** Ứng dụng chạy suy luận mượt mà, số liệu trên giao diện và báo cáo đồng nhất, có nêu rõ các giới hạn của dữ liệu và mô hình.

---

## 3. Các mốc kiểm tra (Milestones) & Kiểm soát rủi ro

- **Mốc 1 (Dữ liệu & Baseline sẵn sàng):** Hoàn tất phân chia dữ liệu có `split_id`, chỉ số mốc trung bình và baseline; kiểm thử đơn vị pass.
- **Mốc 2 (Đối chiếu & Nâng cấp mô hình chính):** Hoàn tất đánh giá các mô hình đối chiếu, chẩn đoán lỗi và nâng cấp mô hình chính cho ứng dụng.
- **Mốc 3 (Ứng dụng & Báo cáo hoàn chỉnh):** Hoàn tất ứng dụng, bảng/biểu đồ kết quả, phân tích giới hạn và tài liệu báo cáo.
- **Rủi ro & Cách xử lý mô phỏng:**
  - *Ngắt phiên hoặc hết bộ nhớ khi huấn luyện chuỗi dài:* Bật `fp16`, lưu checkpoint an toàn hỗ trợ tiếp tục (`resume`), cân chỉnh kích thước lô (`batch_size`) và tích lũy gradient.
  - *Trộn lẫn kết quả giữa các lần chạy:* Đối chiếu `split_id` trước khi đánh giá hoặc gộp kết quả.
  - *Dồn dự đoán về giá trị trung bình hoặc lệch lớp sao:* Báo cáo kèm `Macro-MAE`, sai số từng mức sao kèm số lượng mẫu và nêu rõ giới hạn trong báo cáo.