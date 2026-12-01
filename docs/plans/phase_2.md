# Phase 2: Mốc tham chiếu, Baseline & Mô hình hồi quy 

> 

## Mục tiêu

Thiết lập các mốc đối chiếu cơ bản và khung mô hình hồi quy trên Transformer Encoder thống nhất, đảm bảo mọi chỉ số đánh giá, phép giới hạn điểm và cấu hình huấn luyện hoạt động nhất quán trước khi chạy đối chiếu quy mô lớn.

## Công việc triển khai

* **Mốc tham chiếu & Baseline:** Tính mốc dự đoán trung bình từ nhãn tập huấn luyện (`Mean Predictor`) và xây dựng mô hình nền (`TF-IDF + Ridge`) chọn siêu tham số trên tập kiểm định cố định.

* **Chỉ số đánh giá & giới hạn điểm:** Cài đặt bộ công thức tính sai số (`RMSE`, `MAE`, `Macro-MAE`, `R²`), tương quan (`Pearson`, `Spearman`), chỉ số theo từng mức sao kèm số mẫu và hàm giới hạn điểm dự đoán (`clip`) về `[1.0, 5.0]` độc lập với framework huấn luyện sâu.

* **Kiến trúc mô hình hồi quy:** Xây dựng mô hình hồi quy văn bản trên Transformer Encoder (`Mean pooling` có nhân `attention_mask`, `dropout`, lớp đầu ra tuyến tính dự đoán điểm liên tục), bộ tokenizer tương ứng và tiện ích đếm tham số.

* **Cấu hình & luồng huấn luyện/đánh giá:** Chuẩn hóa cấu hình tập trung, cơ chế lưu checkpoint nguyên tử hỗ trợ tiếp tục khi ngắt phiên và hàm đánh giá/suy luận thống nhất.

## Checklist Phase 2

* \[x\] Thiết lập mốc dự đoán trung bình từ nhãn tập huấn luyện

* \[x\] Xây dựng mô hình Baseline (`TF-IDF + Ridge`) và tối ưu siêu tham số trên tập kiểm định cố định

* \[x\] Tích hợp phép giới hạn điểm (`clip`) về `[1.0, 5.0]` và bộ chỉ số đánh giá độc lập

* \[x\] Xây dựng kiến trúc hồi quy Transformer (`Mean pooling` có nhân `attention_mask`, `dropout`, đầu ra điểm liên tục)

* \[x\] Chuẩn hóa cấu hình, lưu checkpoint an toàn và kiểm thử smoke test cơ bản trên dữ liệu mẫu