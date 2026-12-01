# ĐỀ CƯƠNG CHI TIẾT BÁO CÁO TIỂU LUẬN MÔN HỌC DEEP LEARNING

**Đề tài:** Dự đoán điểm đánh giá sao liên tục từ nội dung bình luận Yelp bằng mô hình Transformer Regression (`Yelp Review Star Rating Regression`)

> **Ghi chú quy ước trong đề cương:**
> - Các số liệu đã có trong repo được ghi trực tiếp.
> - Các mục đánh dấu **`[CHỜ SỐ LIỆU]`** hoặc **`[CẦN ĐỐI CHIẾU]`** là phần cần chạy bổ sung hoặc xác minh lại trong repo trước khi chốt bản nộp cuối cùng (xem bảng tổng hợp ở mục Kiểm tra trước khi nộp).

---

## PHẦN MỞ ĐẦU (Thủ tục & Tóm tắt)

- **Trang bìa:** Tên trường, khoa/bộ môn, tên học phần, tên đề tài, thông tin sinh viên/nhóm thực hiện, giảng viên hướng dẫn, thời gian hoàn thành.
- **Lời cảm ơn:** Cảm ơn giảng viên hướng dẫn và các nguồn tài nguyên mở (Yelp Open Dataset, Hugging Face, PyTorch, Kaggle).
- **Mục lục, Danh mục hình ảnh, Danh mục bảng biểu, Danh mục chữ viết tắt** (`RMSE`, `MAE`, `BPE`, `AMP`, `FP16`, `EDA`, `NSP`, `CI`...).
- **Tóm tắt (Abstract — khoảng 200–300 từ):**
  > Đề tài giải bài toán hồi quy văn bản: dự đoán điểm đánh giá sao liên tục trong đoạn $[1.0, 5.0]$ từ bình luận tiếng Anh trên Yelp. Dữ liệu gồm $60,000$ review lấy mẫu phân tầng từ $6,990,270$ review hợp lệ, chia theo tỉ lệ $70\% / 15\% / 15\%$ với mã khóa `split_id = 8cf09ae2933a`, có khử trùng lặp văn bản giữa các tập. Nhóm so sánh có kiểm soát hai mốc cơ sở (`Mean Predictor`, `TF-IDF + Ridge`) với ba mô hình Transformer (`DistilBERT`, `BERT-base`, `RoBERTa-base`) bằng các chỉ số RMSE, MAE, Macro-MAE và kiểm định Paired Bootstrap. `RoBERTa-base` đạt Test RMSE $= 0.5240$, giảm $31.6\%$ so với baseline (`0.7663`). Phân tích lỗi cho thấy sai số tăng ở review dài bị cắt chuỗi (RMSE tăng từ $0.5133$ lên $0.6068$ khi vượt $256$ token), ở các mức sao trung gian, và tập trung vào nhóm rất nhỏ mẫu nghi nhiễu nhãn. Từ đó, nhóm xây dựng `RoBERTa-v2` ($512$ token, cắt `head_tail`, `HuberLoss`, $5$ epoch, batch hiệu dụng $32$), đạt Test RMSE $= 0.5101$ và Macro-MAE $= 0.3993$, thấp hơn bản nền $0.0139$ RMSE với chi phí suy luận tăng khoảng $39\%$; do các thay đổi được áp dụng đồng thời và chưa kiểm định thống kê cho cặp này, mức đóng góp riêng của từng thay đổi chưa được tách bạch. Kết quả được đóng gói thành ứng dụng Streamlit để tra cứu đánh giá và suy luận trực tiếp.

---

## CHƯƠNG 1: TỔNG QUAN VÀ ĐẶC TẢ ĐỀ TÀI *(~10% dung lượng)*

### 1.1. Đặt vấn đề và bối cảnh ứng dụng
- **Phân loại cảm xúc (Classification) so với Hồi quy điểm số (Regression):**
  - Phân loại rời rạc (`Positive / Neutral / Negative` hoặc 5 lớp độc lập) bỏ qua tính thứ tự (*ordinality*) và khoảng cách giữa các mức sao (nhầm $1\star$ thành $5\star$ nghiêm trọng hơn nhiều so với $4\star$ thành $5\star$).
  - Hồi quy liên tục trên $[1.0, 5.0]$ bảo toàn cấu trúc thứ tự và lượng hóa chính xác cường độ hài lòng (ví dụ $4.85$ khác với $4.10$).
- **Người dùng mục tiêu và nỗi đau (Pain points):** Doanh nghiệp dịch vụ/F&B và nền tảng đánh giá cần ước lượng mức độ hài lòng chi tiết từ phản hồi văn bản không có sao (mạng xã hội, form góp ý, chat CSKH) và phát hiện nhanh các đánh giá mâu thuẫn giữa nội dung chữ và số sao.

### 1.2. Mục tiêu và hệ thống chỉ số đánh giá
- **Hướng tiếp cận:** AI dự đoán (*Predictive AI* — Supervised Text Regression).
- **Mục tiêu định lượng (theo phiếu đăng ký đề tài):**
  - Đạt **Test RMSE $< 0.65$** và **giảm $\ge 15\%$** so với mô hình baseline (`TF-IDF + Ridge`).
  - Mục tiêu bổ sung (nếu nhóm thống nhất): **Macro-MAE $< 0.40$**.
- **Hệ chỉ số đánh giá đa chiều** (tính sau khi `clip` đầu ra về $[1.0, 5.0]$):
  - **RMSE** (phạt nặng sai số lớn), **MAE** (sai số tuyệt đối trực quan).
  - **Macro-MAE** (trung bình MAE qua 5 mức sao $1\star \dots 5\star$) nhằm tránh bị che lấp sai số ở lớp thiểu số do nhãn lệch mạnh về $5\star$.
  - $R^2$, **Pearson**, **Spearman**, tỷ lệ dự đoán nằm trong ngưỡng $\pm 0.5\star$ và $\pm 1.0\star$.
  - Kiểm định **Paired Bootstrap** ($B = 2,000$, khoảng tin cậy $95\%$) để xác nhận mức chênh lệch có ý nghĩa thống kê.

### 1.3. Phạm vi đề tài
Tách bạch rõ hai phần theo yêu cầu gốc:
- **Phần bắt buộc:** Fine-tuning mô hình Transformer Encoder (`BERT`) gắn đầu hồi quy tuyến tính (`Linear Regression Head`) trên tập Yelp; xây dựng mô hình baseline đối chiếu; đánh giá định lượng và phân tích lỗi.
- **Phần mở rộng:** So sánh thực nghiệm thêm hai biến thể Transformer (`RoBERTa-base` và `DistilBERT`); thiết kế & huấn luyện phiên bản cải tiến `RoBERTa-v2`; xây dựng ứng dụng **Streamlit** phục vụ xem kết quả và suy luận trực tiếp.

### 1.4. Dữ liệu, quyền sử dụng và phương án thay thế
- **Nguồn & quyền sử dụng:** *Yelp Open Dataset* (trích xuất từ Kaggle), tuân thủ điều khoản sử dụng cho mục đích học thuật và nghiên cứu phi thương mại.
- **Các trường dữ liệu sử dụng:** `review_id`, `user_id`, `business_id`, `text`, `stars`.
- **Phương án thay thế:** Bộ dữ liệu *IMDb Movie Reviews* (trong trường hợp cần kiểm chứng trên miền dữ liệu khác hoặc gặp sự cố truy cập dữ liệu Yelp).

### 1.5. Kế hoạch thực hiện, phân công và quản trị rủi ro
- **Tiến độ triển khai 5 Phase:** Tóm tắt ngắn gọn từ Phase 1 đến Phase 5 (Thiết lập & EDA $\rightarrow$ Baseline $\rightarrow$ Huấn luyện đối chiếu vòng 1 & Phân tích lỗi $\rightarrow$ Nâng cấp `roberta_v2` $\rightarrow$ Ứng dụng & Báo cáo).
- **Bảng phân công công việc:** Tóm tắt vai trò Leader và các thành viên A (dữ liệu), B (đánh giá & baseline), C (kiến trúc mô hình), D (huấn luyện & suy luận) — dẫn chiếu chi tiết sang Phụ lục E.
- **Bảng quản trị rủi ro kỹ thuật & phương pháp luận:**
  - *Tràn VRAM trên GPU Kaggle khi tăng `max_length = 512`:* Dùng `AMP FP16` kết hợp `batch_size = 16` và `gradient_accumulation_steps = 2` (batch hiệu dụng $= 32$).
  - *Ngắt phiên Kaggle:* Lưu checkpoint nguyên tử (`best_model.pt`, `last_model.pt`) và hỗ trợ `--resume`.
  - *Rò rỉ dữ liệu văn bản:* Khử trùng lặp văn bản giữa Train với Val/Test, khóa cứng `split_id = 8cf09ae2933a`.
  - *Rò rỉ thực thể (Entity overlap):* Do chia ngẫu nhiên phân tầng theo review, vẫn có trùng lặp `user_id` và `business_id` giữa các tập (đo lường và báo cáo minh bạch ở mục 3.2).
  - *Dùng tập Test để định hướng thiết kế `v2`:* Ghi nhận nguy cơ kết quả Test của `v2` hơi lạc quan và đối chiếu thêm trên tập Val để giảm nhẹ.

---

## CHƯƠNG 2: CƠ SỞ LÝ THUYẾT VÀ PHƯƠNG PHÁP ĐỀ XUẤT *(~15% dung lượng)*

> *Nguyên tắc viết:* Mỗi tiểu mục lý thuyết gắn trực tiếp với một quyết định thiết kế cụ thể của dự án.

### 2.1. Bài toán Text Regression và hàm mất mát
- Bản chất bài toán: nhãn huấn luyện là số nguyên rời rạc $\{1, 2, 3, 4, 5\}$ nhưng đầu ra mô hình là giá trị thực liên tục $\hat{y} \in \mathbb{R}$.
- **MSE Loss:** $\mathcal{L}_{\text{MSE}} = \frac{1}{N}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2$ — tối ưu trực tiếp cho RMSE nhưng nhạy với ngoại lai và nhiễu nhãn.
- **Huber Loss (Smooth L1,** $\delta = 1.0$**):** Bậc hai khi $\vert y_i - \hat{y}_i \vert \le \delta$ và tuyến tính khi $\vert y_i - \hat{y}_i \vert > \delta$, giúp giảm ảnh hưởng của nhóm nhỏ mẫu ngoại lai.
- **Hậu xử lý Clipping:** Ép giá trị dự đoán thô về đoạn $[1.0, 5.0]$ trước khi tính chỉ số đánh giá và hiển thị cho người dùng.

### 2.2. Kiến trúc `TextRegressor` trên nền Transformer Encoder
- Tóm tắt ngắn cơ chế **Self-Attention** và **Multi-Head Attention**.
- **Luồng kiến trúc (`src/model.py`):** Pretrained Encoder $\rightarrow$ **Masked Mean Pooling** trên `last_hidden_state` (tính trên `float32` có nhân `attention_mask` để an toàn khi dùng `FP16`) $\rightarrow$ `Dropout` $\rightarrow$ `Linear(H, 1)`.
- **Khởi tạo bias đầu ra:** Gán bias lớp tuyến tính bằng trung bình nhãn tập Train ($3.7486$) để rút ngắn giai đoạn ổn định ban đầu.
- *Lưu ý học thuật:* Mean Pooling là lựa chọn thiết kế có cơ sở tài liệu nhằm tổng hợp thông tin toàn chuỗi, **chưa chạy thí nghiệm ablation** so sánh trực tiếp với token `[CLS]` trên bộ dữ liệu này.

### 2.3. Các biến thể Transformer đối chiếu
- **DistilBERT (`66.36M` tham số):** Áp dụng Knowledge Distillation, giữ lại phần lớn năng lực biểu diễn nhưng gọn nhẹ và suy luận nhanh.
- **BERT-base (`108.89M` tham số):** Mô hình nền tảng tiêu chuẩn, sử dụng tokenizer **WordPiece** (`uncased` — không phân biệt hoa/thường).
- **RoBERTa-base (`124.06M` tham số):** Cải tiến với Dynamic Masking, bỏ tác vụ NSP, huấn luyện trên tập dữ liệu lớn hơn, sử dụng **Byte-Level BPE** (vốn phân biệt hoa/thường, cần lưu ý tác động khi dữ liệu đầu vào đã được hạ chữ thường).

### 2.4. Các mô hình Baseline (Đường cơ sở)
- **Mean Predictor:** Luôn dự đoán điểm trung bình tập Train ($3.7486$), làm mốc tối thiểu.
- **TF-IDF + Ridge Regression (`src/baseline.py`):** Biểu diễn TF-IDF dạng sublinear kết hợp hồi quy tuyến tính có điều chuẩn $L_2$. Dò lưới $84$ tổ hợp siêu tham số trên tập Validation; cấu hình tối ưu thu được: `max_features = 20000`, `(1, 2)-gram`, `min_df = 5`, `alpha = 1.0`.

### 2.5. Chiến lược xử lý văn bản dài: `tail` so với `head_tail`
- **`tail` truncation** (mặc định ở vòng 1, `max_length = 256`): Cắt bỏ phần đuôi, chỉ giữ phần đầu chuỗi *(cần giải thích rõ tên gọi để tránh hiểu nhầm)* — dễ làm mất câu kết luận hoặc chốt cảm xúc ở cuối review dài.
- **`head_tail` truncation** (áp dụng trong `RoBERTa-v2`, `max_length = 512`): Giữ đồng thời phần mở đầu và phần kết thúc của văn bản khi độ dài vượt ngưỡng token.

---

## CHƯƠNG 3: DỮ LIỆU VÀ THIẾT KẾ HỆ THỐNG THỰC NGHIỆM *(~15% dung lượng)*

### 3.1. Phân tích khám phá dữ liệu (EDA)
- **Quy mô & phân bố 3 tập (`split_id = 8cf09ae2933a`, lấy mẫu phân tầng $60,000$ / $6,990,270$ review hợp lệ):**
  - Train: $41,999$ mẫu ($70\%$) — `1★: 6,426 | 2★: 3,270 | 3★: 4,157 | 4★: 8,730 | 5★: 19,416`.
  - Validation: $9,001$ mẫu ($15\%$) — `1★: 1,377 | 2★: 701 | 3★: 891 | 4★: 1,871 | 5★: 4,161`.
  - Test: $9,000$ mẫu ($15\%$) — `1★: 1,377 | 2★: 701 | 3★: 891 | 4★: 1,870 | 5★: 4,161`.
- **Các phát hiện quan trọng từ EDA:**
  - *Lệch phân phối sao:* Lớp $5\star$ chiếm tới $\approx 46.2\%$, trong khi $2\star$ ($\approx 7.8\%$) và $3\star$ ($\approx 9.9\%$) khá thưa.
  - *Bất đối xứng độ dài theo cảm xúc:* Review tiêu cực dài hơn đáng kể ($1\text{--}2\star$ trung bình khoảng $132$ từ so với $4\text{--}5\star$ khoảng $92$ từ), dẫn tới nguy cơ cắt chuỗi không đồng đều (khoảng $19\text{--}20\%$ review $1\text{--}2\star$ vượt $256$ token so với khoảng $7\%$ ở $5\star$).
  - *Chất lượng dữ liệu:* Nhiễu cục bộ rất thấp ($0.053\%$), tỷ lệ nghi nhiễu nhãn khoảng $0.3\%$, nhóm review có nhãn `Update:` chỉ chiếm $0.37\%$ (không phải căn cứ chính cho sai số).
- **Bảng dữ liệu mẫu:** Trích $3\text{--}5$ review tiêu biểu trước và sau khi tiền xử lý.

### 3.2. Quy trình tiền xử lý và kiểm soát chất lượng dữ liệu
- **7 bước làm sạch (`src/data.py`):** Chuẩn hóa Unicode `NFC` $\rightarrow$ xử lý lỗi mã hóa (`mojibake`) $\rightarrow$ loại bỏ URL $\rightarrow$ bỏ hậu tố `... (more)` $\rightarrow$ bỏ ký tự `#` $\rightarrow$ chuẩn hóa khoảng trắng $\rightarrow$ **chuyển toàn bộ sang chữ thường (`lowercase = True`)**.
  - *Lưu ý quan trọng:* Tỷ lệ nhiễu cục bộ gần bằng $0$ là kết quả của pipeline tiền xử lý, không phải đặc tính gốc của dữ liệu; đồng thời ứng dụng suy luận phải áp dụng đúng quy trình hạ chữ thường này.
- **Chống rò rỉ văn bản:** Loại bỏ các bản ghi ở Val/Test có văn bản trùng khớp với Train sau chuẩn hóa (`duplicate_text_removed = 0`).
- **Rò rỉ thực thể (Entity Overlap):** Đo lường tỷ lệ trùng lặp `user_id` ($\approx 14\%$) và `business_id` ($\approx 50\%$ theo ID duy nhất) giữa Train và Val/Test; trên tập Validation, RMSE của baseline là $0.7270$ trên các cửa hàng đã xuất hiện ở Train so với $0.7939$ trên các cửa hàng mới hoàn toàn.

### 3.3. Giao thức đánh giá
- Phân tách vai trò: **Validation** dùng để dò lưới siêu tham số, theo dõi hội tụ và chọn checkpoint `best_model.pt`; **Test** dùng để báo cáo kết quả độc lập.
- *Ghi nhận minh bạch:* Phân tích lỗi vòng 1 được thực hiện trên tập Test, sau đó dùng để định hướng thiết kế `RoBERTa-v2` và đánh giá lại trên cùng tập Test. Để kiểm soát rủi ro lạc quan nhẹ, báo cáo đối chiếu song song mức cải thiện trên tập Validation (Val RMSE giảm từ $0.5297$ xuống $0.5072$, cùng chiều và lớn hơn mức giảm trên Test).

### 3.4. Thiết lập huấn luyện
- Bộ tối ưu **AdamW** (`lr = 2e-5`, `weight_decay = 0.01`, không áp dụng weight decay cho `bias` và `LayerNorm`).
- Lịch trình học: `warmup = 10%` kết hợp giảm tuyến tính (*linear decay*).
- Ổn định huấn luyện: `gradient clipping = 1.0`, `AMP FP16`, cố định `seed = 42`, tiêu chí lưu `best_model.pt` theo `val_rmse` thấp nhất.

### 3.5. Kiến trúc pipeline và mã nguồn
- **Sơ đồ luồng xử lý:** `Yelp .parquet` $\rightarrow$ `Làm sạch & Chia tập (split_id)` $\rightarrow$ `Tokenizer (tail / head_tail) + Dynamic Padding` $\rightarrow$ `TextRegressor` $\rightarrow$ `Huấn luyện trên Kaggle GPU` $\rightarrow$ `Đánh giá Test & Ứng dụng Streamlit`.
- **Bảng tóm tắt 7 module trong `src/`:** `config.py`, `data.py`, `baseline.py`, `model.py`, `metrics.py`, `train.py`, `evaluate.py` kèm đường dẫn kho mã nguồn GitHub.
- **Bảng siêu tham số các preset vòng 1 và `roberta_v2`:** **`[CẦN ĐỐI CHIẾU]`** lại `batch_size` vòng 1 (`16` hay `32`) và hàm loss thực tế của `distilbert`, `bert` trong `run_meta.json` / notebook `03`.

---

## CHƯƠNG 4: KẾT QUẢ ĐỐI CHIẾU MÔ HÌNH VÀ PHÂN TÍCH LỖI (VÒNG 1) *(~25% dung lượng)*

### 4.1. Kết quả đối chiếu 5 mô hình trên tập Test ($9,000$ mẫu)
- **Bảng so sánh đầy đủ:** `Mean Predictor`, `TF-IDF + Ridge`, `DistilBERT`, `BERT-base`, `RoBERTa-base` theo các cột: Số tham số, Val RMSE, Test RMSE, Test MAE, **Macro-MAE**, **Trong $\pm 0.5\star$**, **Trong $\pm 1.0\star$**, Pearson, Spearman.
- **Kiểm định Paired Bootstrap ($B = 2,000$):** Trình bày chênh lệch RMSE và $p\text{-value} = 0.0000$ giữa từng cặp mô hình kế tiếp, khẳng định `RoBERTa-base (MSE)` (`Test RMSE = 0.5240`, giảm $31.62\%$ so với `TF-IDF + Ridge` ở mức $0.7663$) là mô hình tốt nhất ở vòng 1.
- **Biểu đồ đường học (`01_learning_curves.png`):** Phân tích tiến trình hội tụ — `BERT-base` có dấu hiệu bão hòa từ epoch 2, trong khi `RoBERTa-base` vẫn tiếp tục giảm sai số ở epoch 3.

### 4.2. So sánh đa tiêu chí và lựa chọn mô hình chính
- **Bảng đa tiêu chí (Chất lượng vs. Chi phí):**
  - `DistilBERT`: huấn luyện $16.83$ phút, suy luận $1.97\text{ ms/review}$, dung lượng $253\text{ MB}$.
  - `BERT-base`: huấn luyện $28.89$ phút, suy luận $3.91\text{ ms/review}$, dung lượng $416\text{ MB}$.
  - `RoBERTa-base`: huấn luyện $31.46$ phút, suy luận $3.77\text{ ms/review}$, dung lượng $473\text{ MB}$.
  - Đặt cạnh các cột Test RMSE, Macro-MAE và RMSE trên nhóm review $> 256$ token.
- **Biểu đồ Pareto (`02_pareto_efficiency.png`):** Lập luận `RoBERTa-base` chiếm ưu thế về chất lượng, `DistilBERT` là phương án tối ưu chi phí/tốc độ, còn `BERT-base` bị thống trị ở cả hai chiều (nếu dùng bảng điểm có trọng số thì ghi rõ trọng số mang tính giả định).

### 4.3. Chẩn đoán lỗi của `RoBERTa-base (MSE)`
- **Hiệu ứng cắt chuỗi (`04_length_stratified_error.png`):** Có $10.62\%$ review tập Test dài hơn $256$ token; RMSE tăng từ $0.5133$ ($\le 256$ token) lên $0.6068$ ($> 256$ token) và $0.7370$ ($> 512$ token). Đối chiếu với `TF-IDF + Ridge` (không suy giảm theo độ dài) làm nhóm kiểm chứng.
- **Sai số theo mức sao (`03_rating_bias_and_cm.png`):** Macro-MAE ($0.414$) cao hơn đáng kể so với MAE ($0.318$); đáng chú ý ở các lớp giữa **$3\star$ và $4\star$, các mô hình Transformer không vượt được baseline** (RMSE $3\star$: Ridge $0.759$ so với RoBERTa $0.787$; $4\star$: $0.635$ so với $0.630$).
- **Ngoại lai và sàn nhiễu nhãn:** Top $1\%$ mẫu lỗi nặng nhất đóng góp $21.2\%$ tổng MSE; có $26$ mẫu ($0.29\%$) lệch $\ge 2.5\star$, trong đó $22$ mẫu cả ba Transformer đều sai nặng; dự đoán giữa 3 mô hình Transformer tương quan rất cao ($0.97\text{--}0.985$).
- **Dự đoán vượt biên & phân tích định tính:** Có $25.22\%$ giá trị raw nằm ngoài $[1.0, 5.0]$ (nhưng bước clipping hầu như không làm thay đổi RMSE). Trích dẫn và phân loại nguyên nhân $3\text{--}4$ review sai lệch lớn nhất (mỉa mai/châm biếm, phần kết luận bị cắt mất, hoặc người dùng chấm sao mâu thuẫn với nội dung chữ).

---

## CHƯƠNG 5: CẢI TIẾN `RoBERTa-v2` VÀ SẢN PHẨM DEMO *(~25% dung lượng)*

### 5.1. Thiết kế phiên bản `RoBERTa-v2` từ chẩn đoán lỗi
Trình bày đủ **5 thay đổi** được áp dụng đồng thời cùng giả thuyết tương ứng:
1. Tăng `max_length`: $256 \rightarrow 512$ token (giảm tỷ lệ review dài bị mất ngữ cảnh).
2. Đổi chiến lược cắt chuỗi: `tail` $\rightarrow$ `head_tail` (giữ đồng thời mở đầu và kết luận).
3. Đổi hàm mất mát: `MSE` $\rightarrow$ `HuberLoss` ($\delta = 1.0$, giảm tác động của nhóm nhỏ mẫu ngoại lai/nhiễu nhãn).
4. Tăng số epoch: $3 \rightarrow 5$ epoch (kiểm tra thêm dư địa hội tụ).
5. Tăng batch hiệu dụng: $16 \rightarrow 32$ (`batch_size = 16`, `gradient_accumulation_steps = 2`).
- *Ghi nhận phương pháp:* Đây là **cấu hình kết hợp nhiều thay đổi cùng lúc, chưa có thí nghiệm ablation tách từng yếu tố**.

### 5.2. Kết quả thực nghiệm và đánh đổi chi phí
- **Bảng so sánh `TF-IDF + Ridge` / `RoBERTa-MSE` / `RoBERTa-v2` trên cả Val và Test:**
  - Số liệu đã có của `RoBERTa-v2`: **Val RMSE $= 0.5072$** (epoch 4); **Test RMSE $= 0.5101$** (Raw: $0.5129$), **Test MAE $= 0.3146$**, **Test Macro-MAE $= 0.3993$**, tổng thời gian suy luận Test $= 47.26\text{s}$ trên GPU.
  - **`[CHỜ SỐ LIỆU]`:** Bổ sung tỷ lệ $\pm 0.5\star$, $\pm 1.0\star$, Pearson, Spearman, RMSE theo từng mức sao & độ dài của `v2`, và kiểm định **Paired Bootstrap** giữa `RoBERTa-v2` với `RoBERTa-MSE`.
- **Đánh đổi chi phí:** Để giảm $0.0139$ Test RMSE ($2.7\%$), thời gian huấn luyện tăng từ $31.46$ lên $57.25$ phút và độ trễ suy luận tăng khoảng $39\%$ (từ $3.77$ lên $5.25\text{ ms/review}$).
- **Phân tích đường học 5 epoch:** Val RMSE qua 5 epoch lần lượt là $0.5438 \rightarrow 0.5097 \rightarrow 0.5153 \rightarrow \mathbf{0.5072} \rightarrow 0.5108$ (epoch 2 đã gần sát epoch 4, chênh $0.0025$), trong khi train loss giảm sâu ($0.215 \rightarrow 0.064$), cho thấy dấu hiệu quá khớp tăng dần và lợi ích từ việc kéo dài lên 5 epoch là nhỏ.

### 5.3. Thảo luận về nguyên nhân cải thiện
- Giải thích thẳng thắn rằng do 5 yếu tố thay đổi đồng thời nên chưa thể quy công trạng chính xác cho độ dài $512$, `head_tail`, `HuberLoss`, số epoch hay batch size.
- Đề xuất thí nghiệm cô lập nếu có thêm quỹ GPU: chạy preset `roberta` (`Huber`, $256$ token, $3$ epoch) để tách riêng tác động của hàm mất mát.

### 5.4. Sản phẩm Demo: Ứng dụng Streamlit (`app/app.py`)
- **Kiến trúc triển khai:** Đọc trực tiếp gói artifact tại `roberta_v2_results_for_app` (gồm `best_model.pt`, `roberta_v2_app_summary.json`, `split_stats.json`, `run_meta.json`, các tệp dự đoán/meta `val` và `test`), sử dụng `@st.cache_resource` để nạp trọng số một lần.
- **Minh họa 2 cửa sổ chức năng (kèm ảnh chụp màn hình thật):**
  - *Tab 1 — Đánh giá Output v2 hiện tại:* Hiển thị 5 KPI chính, biểu đồ lịch sử huấn luyện, trình xem JSON metadata và bảng lọc dự đoán `Test`/`Val` có xuất `.CSV`.
  - *Tab 2 — Dự đoán mới & Xuất kết quả:* Cho phép nhập tay 1 hoặc nhiều review (hoặc nạp `.txt`/`.csv`), chấm điểm trực tiếp bằng `best_model.pt` và xuất kết quả ra `.CSV`/`.JSON`. Chèn 1–3 ví dụ chạy thật kèm ảnh chụp màn hình (ví dụ review tích cực đạt $4.92/5.0$).
- *Lưu ý kỹ thuật:* Ứng dụng cần áp dụng đúng bước chuẩn hóa chữ thường giống lúc huấn luyện.

### 5.5. Hướng dẫn cài đặt và chạy nhanh
- Tóm tắt ngắn gọn các bước tạo môi trường ảo `.venv`, cài đặt `requirements.txt` (kèm `streamlit`, `pyarrow`), lệnh huấn luyện (`src.train`), đánh giá (`src.evaluate`) và khởi chạy ứng dụng (`streamlit run app/app.py`) — dẫn chiếu chi tiết sang Phụ lục B.

---

## CHƯƠNG 6: KẾT LUẬN, GIỚI HẠN VÀ HƯỚNG PHÁT TRIỂN *(~10% dung lượng)*

### 6.1. Kết luận
- Đối chiếu trực tiếp từng mục tiêu ở mục 1.2 (kèm số liệu đạt/chưa đạt).
- Tổng kết những đóng góp chính của đồ án (pipeline tái lập được với `split_id`, đối chiếu đa mô hình có kiểm định thống kê, chẩn đoán lỗi định lượng, nâng cấp `RoBERTa-v2` và ứng dụng Streamlit) với mức độ khẳng định trung thực theo bằng chứng thực nghiệm.

### 6.2. Giới hạn của đề tài
- **Ngữ cảnh & quy mô dữ liệu:** Giới hạn $512$ token; mới lấy mẫu $60,000$ trên gần $7$ triệu review; chỉ xử lý tiếng Anh; chưa sử dụng metadata của người dùng/cửa hàng.
- **Cấu trúc chia dữ liệu:** Chia ngẫu nhiên theo review dẫn tới trùng lặp `user_id` và `business_id` giữa các tập (đã định lượng ở mục 3.2).
- **Thiết kế thực nghiệm:** Huấn luyện trên 1 `seed` duy nhất, chưa có thí nghiệm ablation cho `v2` và Mean Pooling, và tập Test đã được dùng cho cả chẩn đoán lỗi vòng 1 lẫn đánh giá `v2`.
- **Trần sai số tự nhiên:** Các mức sao trung gian ($2\text{--}4\star$) vẫn khó dự đoán và khoảng $0.3\%$ mẫu nhiễu nhãn tạo ra sàn sai số.
- **Triển khai thực tế:** Độ trễ suy luận trên CPU còn cao với checkpoint nặng ~$473\text{ MB}$.

### 6.3. Hướng phát triển
- Chạy ablation từng thành phần của `v2` và lặp lại trên nhiều `seed`.
- Thử nghiệm đầu phân loại phụ (*auxiliary classification head*) cho các lớp giữa $2\text{--}4\star$ hoặc hiệu chuẩn sau huấn luyện (*post-hoc calibration*).
- Mở rộng sang kiến trúc ngữ cảnh dài/mạnh hơn (`DeBERTa-v3`, `Longformer`) và mô hình kết hợp Văn bản + Metadata (Tabular + Text).
- Tối ưu triển khai bằng lượng tử hóa (**ONNX Runtime / INT8**) hoặc tách dịch vụ suy luận qua **FastAPI**.

---

## TÀI LIỆU THAM KHẢO

Trích dẫn chuẩn IEEE hoặc APA, bao gồm:
1. Vaswani et al. (2017) — *Attention Is All You Need*.
2. Devlin et al. (2019) — *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*.
3. Liu et al. (2019) — *RoBERTa: A Robustly Optimized BERT Pretraining Approach*.
4. Sanh et al. (2019) — *DistilBERT, a distilled version of BERT*.
5. Kingma & Ba (2015) — *Adam: A Method for Stochastic Optimization*; Loshchilov & Hutter (2019) — *Decoupled Weight Decay Regularization (AdamW)*.
6. Huber (1964) — *Robust Estimation of a Location Parameter*.
7. Salton & Buckley (1988) — *Term-weighting approaches in automatic text retrieval* (TF-IDF); Hoerl & Kennard (1970) — *Ridge Regression*.
8. Efron & Tibshirani (1993) — *An Introduction to the Bootstrap*.
9. Micikevicius et al. (2018) — *Mixed Precision Training* (AMP FP16).
10. Yelp Open Dataset (Yelp Inc.).

---

## PHỤ LỤC

- **Phụ lục A:** Bảng siêu tham số đầy đủ của tất cả các preset trong `src/config.py`.
- **Phụ lục B:** Cây thư mục dự án, danh sách thư viện (`requirements.txt`) và hướng dẫn tái lập toàn bộ kết quả.
- **Phụ lục C:** Nhật ký làm việc với AI (`docs/ai_log.md`) và kết quả chạy kiểm thử tự động (`tests/test_smoke.py`).
- **Phụ lục D:** Danh sách các mẫu review dự đoán sai điển hình kèm phân loại nguyên nhân.
- **Phụ lục E:** Bảng phân công chi tiết (Leader & thành viên A–D) và mốc hoàn thành thực tế.

---

## DANH SÁCH HÌNH ẢNH, BẢNG BIỂU & KIỂM TRA TRƯỚC KHI NỘP

### Hình và bảng dự kiến
- **Hình:** Sơ đồ pipeline; phân bố sao; phân bố độ dài theo sao; 4 biểu đồ vòng 1 (`01_learning_curves.png`, `02_pareto_efficiency.png`, `03_rating_bias_and_cm.png`, `04_length_stratified_error.png`); đường học 5 epoch của `v2`; ảnh chụp 2 tab ứng dụng Streamlit.
- **Bảng:** Phân bố 3 tập dữ liệu; ví dụ trước/sau tiền xử lý; bảng vai trò 7 module `src/`; bảng siêu tham số; so sánh 5 mô hình vòng 1; kiểm định Paired Bootstrap; so sánh đa tiêu chí; sai số theo mức sao; đối chiếu trước và sau `RoBERTa-v2`.

### Checklist 11 mục cần đối chiếu trước khi hoàn thiện bản nộp
1. Đối chiếu `batch_size` vòng 1 (`16` hay `32`) trong `run_meta.json` và notebook `03`.
2. Xác nhận hàm loss thực tế của `DistilBERT` và `BERT` (`MSE` hay `Huber`) để đặt nhãn thống nhất.
3. Thống nhất 1 con số và đơn vị cho kích thước `best_model.pt` (`473.3 MiB` hay `~485 MB`).
4. Thống nhất tên file ứng dụng là `app/app.py` (không ghi `streamlit_app.py`).
5. Đếm lại chính xác số tệp trong thư mục `roberta_v2_results_for_app`.
6. Tính bổ sung các chỉ số còn thiếu của `RoBERTa-v2` từ `roberta_v2_test.csv` ($\pm 0.5\star$, $\pm 1.0\star$, Pearson, Spearman, RMSE theo sao & theo độ dài).
7. Chạy `paired_bootstrap_diff` giữa `RoBERTa-v2` và `RoBERTa-MSE` trên tập Test.
8. Chụp ảnh màn hình thật của `app/app.py` (kèm ví dụ suy luận thật `4.92/5.0` và các mức sao khác).
9. Rà soát và thay thế các cụm từ khẳng định quá đà ("vượt trội", "khai thác triệt để", "xác nhận hiệu quả").
10. Cập nhật lại trạng thái trong `docs/plans/phase_4.md` và sửa tệp `phase_5.md`.
11. Hoàn thiện `tests/test_smoke.py` và `docs/ai_log.md` trước khi đưa vào Phụ lục C.