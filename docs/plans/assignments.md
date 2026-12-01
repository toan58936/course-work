# Phân công công việc (Bản mock báo cáo) — Đề tài 7: Text Regression (Yelp)

> 

## 1. Quy trình làm việc & phối hợp chung

Các mảng triển khai phối hợp theo luồng thống nhất để tránh lệch giao diện hoặc chồng chéo kết quả:

1. **Xác nhận đặc tả & cấu hình:** Thống nhất đầu vào/đầu ra, chỉ số đánh giá và định danh phân chia (`split_id`) trước khi viết hoặc chạy thử.

2. **Triển khai theo module / chặng:** Hoàn thiện các thành phần độc lập trước, kiểm thử bằng dữ liệu nhỏ/tổng hợp để đảm bảo tính ổn định.

3. **Huấn luyện & đánh giá có kiểm soát:** Chạy huấn luyện theo cấu hình đã thống nhất, lưu checkpoint an toàn và đánh giá trên tập kiểm thử cố định.

4. **Kiểm tra & bàn giao đầu ra:** Đối chiếu tính nhất quán kết quả, tích hợp mô hình tốt nhất sau nâng cấp vào ứng dụng và cập nhật báo cáo/tài liệu.

## 2. Phân công chi tiết theo vai trò & mảng phụ trách

### 2.1. Trưởng nhóm / Điều phối & Huấn luyện (`Leader`)

* **Phạm vi phụ trách:** Điều phối tiến độ các giai đoạn, quản lý phiên bản/cấu hình, vận hành huấn luyện và đánh giá trên môi trường GPU, kiểm soát chất lượng đầu ra và tổng hợp báo cáo.

* **Đầu việc chính:**

  * Khóa bộ dữ liệu phân chia và kiểm tra tính nhất quán `split_id` qua các bước.

  * Điều phối các lượt huấn luyện đối chiếu, nâng cấp mô hình chính và xuất kết quả đánh giá.

  * Kiểm tra sự đồng bộ giữa số liệu báo cáo, giao diện trình bày và tài liệu dự án.

### 2.2. Thành viên A — Dữ liệu & Tiền xử lý (`src/data.py`)

* **Phạm vi phụ trách:** Làm sạch văn bản nhẹ, lấy mẫu phân tầng, chia tập dữ liệu (`train / val / test`), khử trùng lặp văn bản giữa tập kiểm định/kiểm thử với tập huấn luyện, và xây dựng bộ nạp dữ liệu (`DataLoader`) hỗ trợ cắt chuỗi.

* **Đầu việc chính:**

  * Đảm bảo phân phối sao giữ tính tự nhiên và tái lập được với `seed = 42`.

  * Xuất thống kê phân chia (`split_stats.json`) và cung cấp luồng dữ liệu ổn định cho huấn luyện lẫn đánh giá.

### 2.3. Thành viên B — Đánh giá & Baseline (`src/metrics.py`, `src/baseline.py`)

* **Phạm vi phụ trách:** Xây dựng bộ công thức đánh giá độc lập (`RMSE`, `MAE`, `Macro-MAE`, `R²`, tương quan, chỉ số theo từng mức sao, giới hạn điểm `clip` về `[1.0, 5.0]`) và mô hình đối chiếu nền (`Mean Predictor` và `TF-IDF + Ridge`).

* **Đầu việc chính:**

  * Tối ưu siêu tham số baseline trên tập validation cố định làm mốc so sánh.

  * Đảm bảo cách tính chỉ số thống nhất giữa các mô hình và giao diện phân tích.

### 2.4. Thành viên C — Kiến trúc mô hình hồi quy (`src/model.py`)

* **Phạm vi phụ trách:** Xây dựng kiến trúc hồi quy trên nền Transformer Encoder (`Mean pooling` có nhân `attention_mask`, `dropout`, lớp đầu ra tuyến tính cho điểm liên tục), bộ tokenizer tương ứng và tiện ích đếm tham số.

* **Đầu việc chính:**

  * Đảm bảo giao diện mô hình đồng nhất giữa các cấu hình huấn luyện, đánh giá và suy luận.

  * Kiểm tra kích thước đầu ra (`shape`) và khả năng khởi tạo trọng số/bias ổn định.

### 2.5. Thành viên D — Huấn luyện & Suy luận (`src/train.py`, `src/evaluate.py`, `src/config.py`)

* **Phạm vi phụ trách:** Quản lý cấu hình tập trung, vòng lặp huấn luyện/kiểm định (`fp16`, tích lũy gradient, lưu checkpoint nguyên tử `best_model.pt` / `last_model.pt`, hỗ trợ tiếp tục hoặc ghi đè), đánh giá tập dữ liệu và hàm suy luận văn bản.

* **Đầu việc chính:**

  * Đảm bảo quá trình huấn luyện ổn định, hạn chế lỗi hết bộ nhớ khi xử lý chuỗi dài và giữ được checkpoint tốt nhất theo tập validation.

  * Cung cấp hàm suy luận gọn, `clip` điểm trong `[1.0, 5.0]` để phục vụ kiểm thử và ứng dụng.

### 2.6. Thành viên E — Ứng dụng, Phân tích lỗi & Báo cáo (`app/`, `notebooks/`, `reports/`, `docs/`)

* **Phạm vi phụ trách:** Tích hợp mô hình chính sau nâng cấp vào ứng dụng dự đoán, xây dựng giao diện trực quan hóa kết quả và phân tích lỗi (theo mức sao, độ dài văn bản, ca sai điển hình), đồng bộ tài liệu đặc tả và báo cáo.

* **Đầu việc chính:**

  * Kiểm thử luồng nhập văn bản và hiển thị điểm dự đoán trên ứng dụng.

  * Tổng hợp bảng/biểu đồ kết quả, phân tích nguyên nhân lỗi và ghi nhận rõ giới hạn của dữ liệu/mô hình trong báo cáo.

## 3. Ma trận phụ thuộc & trách nhiệm (RACI mô phỏng)

| Hạng mục / Công việc | Leader | Thành viên A | Thành viên B | Thành viên C | Thành viên D | Thành viên E | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| Chuẩn hóa & chia dữ liệu (`split_stats.json`) | A | R | C | I | C | I | 
| Mốc trung bình & Baseline (`TF-IDF + Ridge`) | A | C | R | I | I | I | 
| Kiến trúc mô hình hồi quy (`TextRegressor`) | A | I | I | R | C | I | 
| Huấn luyện, checkpoint & suy luận (`train`/`evaluate`) | A | C | C | C | R | C | 
| Nâng cấp mô hình chính & đánh giá Test | R / A | I | C | C | R | C | 
| Ứng dụng, phân tích lỗi & báo cáo tổng kết | A | I | C | I | C | R | 

*(Ghi chú: **R** = Thực hiện chính, **A** = Chịu trách nhiệm phê duyệt/điều phối, **C** = Tham vấn/phối hợp đầu vào, **I** = Cập nhật thông tin.)*

## 4. Cơ chế đồng bộ & kiểm soát đầu ra

* **Đồng bộ tiến độ:** Rà soát đầu việc theo từng giai đoạn trong kế hoạch triển khai; mọi thay đổi về cấu hình hoặc phạm vi đều được cập nhật thống nhất trên tài liệu và nhật ký.

* **Kiểm soát trước khi bàn giao:** Xác nhận dữ liệu đúng `split_id`, mô hình nạp đúng trọng số tốt nhất, điểm dự đoán nằm trong `[1.0, 5.0]` và số liệu trên ứng dụng khớp với báo cáo.