# Datasheet for Datasets — M5 Forecasting Accuracy (Walmart Retail Sales)

> Tài liệu này tuân thủ khung chuẩn **Datasheets for Datasets** (Gebru et al., 2021 — [arXiv:1803.09010](https://arxiv.org/abs/1803.09010)) kết hợp **Bảng Kiểm Toán 8 Loại Data Leakage** (Kapoor & Narayanan, 2023 — *Patterns*).
>
> **Trạng thái hiện tại:** Đã hoàn thiện khung đặc tả trước Giai đoạn 2 (`Gate 0–1`). Các trường thống kê định lượng phụ thuộc vào việc đọc `data_raw/*.csv` sẽ được điền chính thức bởi **TV1** trong Giai đoạn 2 (`notebooks/01-eda.ipynb`) khi được phép thực thi.

---

## 1. Mục Đích Tạo Dữ Liệu (Motivation)

- **Mục đích gốc:** Bộ dữ liệu được tạo cho cuộc thi **M5 Forecasting — Accuracy** (thuộc chuỗi M-Competitions do Spyros Makridakis & Đại học Nicosia chủ trì, hợp tác với Walmart), nhằm đánh giá phương pháp dự báo chính xác doanh số đơn vị hàng ngày theo cấu trúc phân cấp đa tầng.
- **Tác giả / Nguồn cung cấp:** Walmart (dữ liệu giao dịch bán lẻ thực tế đã ẩn danh/chuẩn hóa mã SKU) và Makridakis Open Forecasting Center (MOFC).
- **Bài toán áp dụng trong đồ án:** Dự báo doanh số đơn vị cho chân trời $h = 28$ ngày (`d_1914..d_1941`) trên 30.490 chuỗi đáy (`item_id × store_id`) và 12 cấp độ tổng hợp (42.840 chuỗi), tối ưu chỉ số **Hierarchical WRMSSE** và 4 ngưỡng **Satisficing**.

---

## 2. Thành Phần Cấu Tạo (Composition)

Dữ liệu thô bất biến lưu tại `data_raw/` (chỉ đọc, không chỉnh sửa, được kiểm tra tồn tại đường dẫn qua `validate_raw_data_layout()`):

| Tên tệp trong `data_raw/` | Vai trò | Khóa chính / Khóa nối | Ghi chú cấu trúc |
| :--- | :--- | :--- | :--- |
| `calendar.csv` | Thông tin lịch ngày (`d_1..d_1969`), tuần `wm_yr_wk`, ngày trong tuần `wday`, tháng/năm, tối đa 2 sự kiện/ngày (`event_name_1/2`, `event_type_1/2`) và cờ trợ cấp bang (`snap_CA`, `snap_TX`, `snap_WI`). | `d`, `wm_yr_wk`, `date` | Biến đã biết trước tại thời điểm dự báo (deterministic future covariates). |
| `sell_prices.csv` | Giá bán lẻ hàng tuần (`sell_price`) của từng mặt hàng tại từng cửa hàng. | `(store_id, item_id, wm_yr_wk)` | Chỉ chứa các tuần mà mặt hàng **đang được mở bán**; thiếu cặp khóa đồng nghĩa SKU chưa mở bán (số 0 cấu trúc). |
| `sales_train_validation.csv` | Doanh số đơn vị hàng ngày dạng rộng cho 30.490 chuỗi từ `d_1` đến `d_1913` (1.913 ngày). | `id` (`item_id_store_id_validation`) | Nguồn dữ liệu duy nhất dùng cho EDA, xây `folds.csv` và huấn luyện/kiểm thử chéo Giai đoạn 2–4. |
| `sales_train_evaluation.csv` | Doanh số đơn vị hàng ngày từ `d_1` đến `d_1941` (1.941 ngày), bao gồm 28 ngày đánh giá cuối `d_1914..d_1941`. | `id` (`item_id_store_id_evaluation`) | **KHÓA NIÊM PHONG:** 28 ngày cuối `d_1914..d_1941` chỉ được mở **đúng 1 lần** ở Giai đoạn 5. |
| `sample_submission.csv` | Định dạng nộp bài chuẩn cho 30.490 chuỗi validation + 30.490 chuỗi evaluation × 28 cột `F1..F28`. | `id` | Dùng để kiểm chứng hợp đồng đầu ra. |

- **Quy mô phân cấp (12 cấp — 42.840 chuỗi):**
  - 3 bang (`CA`, `TX`, `WI`), 10 cửa hàng (`CA_1..4`, `TX_1..3`, `WI_1..3`), 3 ngành hàng lớn (`FOODS`, `HOBBIES`, `HOUSEHOLD`), 7 nhóm ngành hàng (`dept_id`), 3.049 mã sản phẩm (`item_id`), 30.490 chuỗi cấp đáy (`item_id × store_id`).
- **Thông tin cá nhân / Nhạy cảm (PII):** Bộ dữ liệu **không** chứa thông tin định danh khách hàng cá nhân, số thẻ hay dữ liệu nhân khẩu học cá nhân; mã cửa hàng và mã sản phẩm đều đã được mã hóa.
- **Thống kê EDA chi tiết (Điền tại Giai đoạn 2):**
  - Tỷ lệ ngày `sales == 0` toàn tập / theo ngành hàng: *TBD (Stage 2)*.
  - Tỷ lệ chuỗi theo phân loại Syntetos–Boylan (`Smooth`, `Intermittent`, `Erratic`, `Lumpy`): *TBD (Stage 2)*.
  - Tỷ lệ số 0 cấu trúc (trước tuần `wm_yr_wk` mở bán đầu tiên): *TBD (Stage 2)*.

---

## 3. Quy Trình Thu Thập Dữ Liệu (Collection Process)

- **Nguồn gốc & Khoảng thời gian:** Dữ liệu điểm bán hàng (POS — Point-of-Sale) hàng ngày của Walmart tại 3 bang Hoa Kỳ (`California`, `Texas`, `Wisconsin`) trong khoảng hơn 5 năm (từ cuối tháng 01/2011 đến tháng 06/2016, 1.941 ngày cho tập đánh giá).
- **Cơ chế lấy mẫu:** Chọn lọc 3.049 sản phẩm thuộc 3 danh mục đại diện trên 10 cửa hàng để phản ánh đầy đủ các dạng nhu cầu đều đặn, mùa vụ và gián đoạn (intermittent).
- **Giới hạn thu thập:** Không bao gồm thông tin tồn kho thực tế (*inventory/stock-on-hand*), không ghi nhận lý do một ngày bằng `0` là do *không có nhu cầu* hay do *hết hàng trên kệ (stockout)*.

---

## 4. Tiền Xử Lý, Làm Sạch & Lưu Ý Nhãn (Preprocessing, Cleaning & Labeling Caveats)

- **Rủi ro #1 — Số 0 cấu trúc (*Structural Zeros / Unreleased SKUs*):** Trong bảng rộng `sales_train_validation.csv`, mọi ngày trước thời điểm mặt hàng có giá bán đầu tiên trong `sell_prices.csv` đều điền giá trị `0`. Nếu không lọc/đánh dấu trước khi huấn luyện hoặc tính sai số, mô hình sẽ hiểu nhầm sản phẩm đang "bán 0 cái" dù chưa tồn tại tại cửa hàng đó.
- **Rủi ro #2 — Censoring do Hết hàng (*Stockouts*):** Giá trị `sales = 0` trong giai đoạn đã mở bán có thể là *nhu cầu bị cắt cụt* (khách muốn mua nhưng hết hàng). Đây là nhiễu nhãn hệ thống (Feedback Loop tiềm ẩn khi dùng lại dự báo để nhập hàng).
- **Rủi ro #3 — Khuyết giá tuần (`sell_price` NaN):** Xảy ra khi ghép bảng `sales` với `sell_prices` ở các tuần sản phẩm chưa/ngừng bán; cần kiểm chứng qua Pandera schema (`get_prices_schema()` yêu cầu `sell_price > 0` sau khi lọc vùng mở bán hợp lệ).
- **Rủi ro #4 — Dung lượng RAM khi chuyển dạng dài (*Wide-to-Long Melt*):** 30.490 × 1.913 $\approx 58.3$ triệu dòng. Bắt buộc áp dụng `downcast_dtypes()` (`float64 -> float32`, `int64 -> int8/int16/int32`) và `category` để bảo đảm ngưỡng **Peak RAM < 12 GB**.

---

## 5. Mục Đích Sử Dụng & Giới Hạn (Uses)

- **Sử dụng hợp lệ:** Nghiên cứu học thuật và thực nghiệm bài toán dự báo nhu cầu bán lẻ phân cấp, phát triển và kiểm định các phương pháp chống rò rỉ chuỗi thời gian và XAI (SHAP/CheckList).
- **Không khuyến nghị sử dụng cho:** Quyết định nhập hàng/định giá tự động ngoài thực tế mà chưa hiệu chỉnh yếu tố tồn kho bị cắt cụt (*stockout*), lạm phát/bối cảnh hậu-2016 hoặc khu vực địa lý ngoài 3 bang (`CA`, `TX`, `WI`).

---

## 6. Phân Phối & Bảo Trì (Distribution & Maintenance)

- **Bản quyền & Truy cập:** Dữ liệu gốc M5 được phát hành công khai cho mục đích nghiên cứu/giáo dục thông qua Kaggle / MOFC; tệp CSV thô trong `data_raw/` được giữ bất biến cục bộ và loại trừ khỏi lịch sử Git (`.gitignore` bỏ qua `data_raw/*.csv`).
- **Người phụ trách bảo trì trong nhóm:** **TV1** (*Data Engineering, EDA & Anti-Leakage Lead*) chịu trách nhiệm cập nhật tài liệu này sau Cổng kiểm soát 2.

---

## 7. Tóm Tắt Kiểm Toán 8 Loại Data Leakage (Kapoor & Narayanan, 2023) — Bảng Điền Giai Đoạn 2

| Mã | Loại Data Leakage | Kiểm soát thiết kế trong `m5_forecasting` | Trạng thái kiểm toán thực tế (Điền ở Stage 2) | Bằng chứng / Ghi chú |
| :---: | :--- | :--- | :---: | :--- |
| **`L1.1`** | Không có tập Test độc lập | Khóa `d_1914..d_1941` khỏi pipeline Stage 2–4; chỉ mở 1 lần tại Stage 5. | *Pending Stage 2* | `folds.csv` chỉ chứa `d_1..d_1913` |
| **`L1.2`** | Tiền xử lý / TE trước khi chia | Mọi encoder/scaler đóng gói trong `Pipeline`; `InFoldTargetEncoder` dùng LOO trong `fit_transform`. | *Pending Stage 2* | Kiểm định bởi `tests/test_pipeline.py` |
| **`L1.3`** | Feature Selection trên toàn tập | Không chọn đặc trưng ngoài vòng lặp CV. | *Pending Stage 2* | Chạy trong từng fold CV |
| **`L1.4`** | Dữ liệu trùng lặp lọt Train & Val | Kiểm tra duy nhất `(id, d_num)` và phân tách theo thời gian thuần túy. | *Pending Stage 2* | Kiểm tra duplicate `item_id × store_id` trong `01-eda.ipynb` |
| **`L2`** | Đặc trưng bất hợp pháp / Target Proxy | Trọng số WRMSSE (`compute_m5_hierarchy_weights`) chỉ tính trên 28 ngày cuối của **Train fold**; không dùng biến tương lai. | *Pending Stage 2* | Đối chiếu từng cột ở Inference-time audit |
| **`L3.1`** | Rò rỉ thời gian (Temporal Leakage) | `build_temporal_folds()` (Expanding Origin, `max(train_d) + embargo < min(val_d)`); `CausalLagRollingTransformer` cấm `lag < 28`. | *Pending Stage 2* | Cưỡng chế trong `dataset.py` & `features.py` |
| **`L3.2`** | Rò rỉ theo nhóm / chéo chuỗi | `groupby("id")` bắt buộc trước mọi `shift`/`rolling`; 5 khối validation 28 ngày rời nhau (*disjoint*). | *Pending Stage 2* | Kiểm tra thứ tự sắp xếp `(id, d_num)` |
| **`L3.3`** | Thiên lệch lấy mẫu tập Test | Adversarial Validation (`d_1886..d_1913` vs các cửa sổ trước) & so sánh phân bố lịch/sự kiện. | *Pending Stage 2* | Ghi nhận `ROC-AUC` Adversarial Val tại đây |
