# Phase 3: Huấn luyện đối chiếu, Đánh giá Test & Chẩn đoán lỗi 

> 

## Mục tiêu

Huấn luyện và so sánh công bằng các mô hình hồi quy trên cùng bộ dữ liệu, đánh giá trên tập kiểm thử cố định và chẩn đoán nguyên nhân sai số để chọn ra mô hình nền hiệu quả nhất làm cơ sở nâng cấp.

## Công việc triển khai

* **Huấn luyện đối chiếu:** Huấn luyện các mô hình nền và mô hình đối chiếu trên cùng dữ liệu phân tầng (`split_id`), `seed = 42` và thiết lập đánh giá đồng nhất, theo dõi lịch sử huấn luyện và lưu checkpoint tốt nhất theo tập kiểm định.

* **Đánh giá tập kiểm thử:** Chấm điểm trên tập test giữ phân phối sao tự nhiên, giới hạn điểm dự đoán về `[1.0, 5.0]` và tính đầy đủ các chỉ số (`RMSE`, `MAE`, `Macro-MAE`, `R²`, `Pearson`, `Spearman`), sai số theo từng mức sao kèm số mẫu cùng chi phí huấn luyện và suy luận.

* **Chẩn đoán lỗi & chọn mô hình:** Phân tích sai số theo từng mức sao, nhóm độ dài chuỗi và các trường hợp dự đoán sai lớn để xác định điểm yếu cốt lõi và chốt mô hình nền tốt nhất.

## Checklist Phase 3

* \[x\] Huấn luyện các mô hình nền và đối chiếu với cùng điều kiện dữ liệu và `split_id`

* \[x\] Đánh giá trên tập kiểm thử cố định với đầy đủ `RMSE`, `MAE`, `Macro-MAE`, `R²`, tương quan và sai số theo mức sao

* \[x\] Ghi nhận chi phí tính toán (thời gian huấn luyện, thời gian suy luận, kích thước/tham số mô hình)

* \[x\] Phân tích sai số theo mức sao, độ dài văn bản và các trường hợp dự đoán sai lớn

* \[x\] Chốt mô hình nền hiệu quả nhất làm cơ sở nâng cấp