# Phase 1: Dữ liệu & Khóa phân chia (Bản mock báo cáo)

> Tài liệu mô phỏng phục vụ báo cáo cho **Phase 1** của Đề tài 7 — Text Regression (Yelp).

## Mục tiêu
Chuẩn bị bộ dữ liệu đánh giá Yelp sạch, đồng đều giữa các tập và có mã nhận diện phân chia (`split_id`) để toàn bộ các bước baseline, huấn luyện, đánh giá và phân tích lỗi chạy trên cùng một nền dữ liệu thống nhất.

## Công việc triển khai
- **Đọc & chuẩn hóa dữ liệu:** Đọc dữ liệu nguồn, lọc bỏ các bản ghi thiếu nhãn sao hợp lệ (`1–5`) hoặc rỗng nội dung văn bản; chuẩn hóa khoảng trắng, ký tự lỗi nhẹ và dạng chữ chuẩn (`NFC`).
- **Lấy mẫu phân tầng & chia tập:** Lấy mẫu phân tầng theo mức sao (`60.000` mẫu) và chia theo tỷ lệ `70 / 15 / 15` cho tập huấn luyện, tập kiểm định và tập kiểm thử với `seed = 42`, giữ nguyên phân phối sao tự nhiên.
- **Khử trùng lặp & khóa `split_id`:** Loại bỏ các mẫu ở tập kiểm định và tập kiểm thử có nội dung trùng khớp với tập huấn luyện; sinh `split_id` và lưu thống kê phân chia (`split_stats.json`) cùng các tập dữ liệu chia cố định.

## Checklist Phase 1
- [x] Xác nhận nguồn dữ liệu Yelp và cấu trúc cột cần thiết (`review_id`, `user_id`, `business_id`, `text`, `stars`)
- [x] Cài đặt hàm làm sạch văn bản nhẹ và chuẩn hóa đồng nhất trước khi so sánh trùng lặp
- [x] Thực hiện lấy mẫu phân tầng `60.000` review và chia `70/15/15` với `seed = 42`
- [x] Loại bỏ văn bản trùng lặp giữa tập kiểm định/kiểm thử với tập huấn luyện
- [x] Sinh `split_id` và lưu file thống kê `split_stats.json` cùng các tập dữ liệu chia
- [x] Kiểm tra phân phối sao giữa các tập, số lượng mẫu từng mức sao và tính nhất quán `split_id`