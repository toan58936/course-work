# Phase 4: Nâng cấp mô hình tốt nhất & Kiểm thử suy luận

> 

## Mục tiêu

Nâng cấp có trọng tâm trên mô hình tốt nhất đã chọn để cải thiện độ chính xác, xử lý tốt hơn các đánh giá dài và có phần chốt ở cuối, đồng thời đảm bảo trọng số ổn định để phục vụ suy luận cho ứng dụng.

## Công việc triển khai

* **Cải tiến cấu hình & huấn luyện:** Áp dụng các điều chỉnh có cơ sở lên mô hình tốt nhất (mở rộng độ dài chuỗi kết hợp chiến lược giữ đầu–cuối, sử dụng hàm mất mát phù hợp để giảm ảnh hưởng ngoại lai/nhiễu nhãn, tăng số epoch phù hợp với đà hội tụ và tối ưu kích thước lô kết hợp tích lũy gradient).

* **Quản lý checkpoint & tính ổn định:** Lưu checkpoint an toàn hỗ trợ tiếp tục khi ngắt phiên, giữ bản trọng số tốt nhất theo tập kiểm định và kiểm soát bộ nhớ khi huấn luyện trên chuỗi dài.

* **Đánh giá & kiểm thử suy luận mẫu:** Đánh giá phiên bản nâng cấp trên tập kiểm thử cố định và kiểm thử dự đoán trên các câu đánh giá mẫu phục vụ ứng dụng.

## Checklist Phase 4

* \[x\] Áp dụng các cải tiến có trọng tâm lên mô hình tốt nhất (độ dài chuỗi, cắt đầu–cuối, hàm mất mát và lịch huấn luyện)

* \[x\] Lưu checkpoint an toàn hỗ trợ tiếp tục khi ngắt phiên và chọn bản tốt nhất theo tập kiểm định

* \[ \] Hoàn tất lượt huấn luyện đầy đủ và đánh giá lại trên tập kiểm thử cố định

* \[ \] Kiểm thử suy luận trên văn bản mẫu phục vụ ứng dụng