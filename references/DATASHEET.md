# Datasheet for Datasets — M5 Forecasting Accuracy (Walmart Retail Sales)

> Tài liệu này tuân thủ khung chuẩn **Datasheets for Datasets** (Gebru et al., 2021 — [arXiv:1803.09010](https://arxiv.org/abs/1803.09010)) kết hợp **Bảng Kiểm Toán 8 Loại Data Leakage** (Kapoor & Narayanan, 2023 — *Patterns*).
>
> **Trạng thái hiện tại:** **Hoàn tất Giai đoạn 2 / Cổng kiểm soát 2 (`Gate 2 PASS` — phạm vi `d_1..d_1913`; tập kiểm thử `d_1914..d_1941` niêm phong nghiêm ngặt).** Toàn bộ thống kê định lượng từ `calendar.csv`, `sell_prices.csv`, `sales_train_validation.csv`, 4 biểu đồ 300 DPI (`reports/figures/eda_*.png`), kiểm toán 8 loại Data Leakage (`L1.1–L3.3`), cùng sản phẩm sẵn sàng Giai đoạn 3 của **TV1** (`data/processed/folds.csv`, `StructuralZeroTransformer`) đã được hoàn thiện và đối chiếu thực nghiệm qua `notebooks/01-eda.ipynb` và `m5_forecasting.dataset`.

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
- **Kiểm tra mẫu thô trực tiếp ($\ge 50$ dòng/bảng, chỉ đọc tập đến `d_1913`):**
  - `calendar.csv` (`1.969 × 14`, kiểm tra `50` dòng đầu): Phủ `d_1..d_1969` (`2011-01-29` đến `2016-06-19`); `event_name_1` có `162` giá trị khác null (`1.807` null), `event_name_2` có `5` giá trị khác null (`1.964` null), các cột lịch còn lại `0` null; ghi nhận ký tự đặc biệt/khoảng trắng trong tên sự kiện (`Father's day`, `Mother's day`, `Eid al-Fitr`, `Cinco De Mayo`, `Chanukah End`, `Pesach End`, `Purim End`, `Ramadan starts`).
  - `sell_prices.csv` (`6.597.201 × 4` khi lọc đến tuần `wm_yr_wk` của `d_1913`, kiểm tra `50` dòng đầu): `0` null, `min = $0.01`, `median = $3.47`, `max = $107.32`, phủ đúng `30.490` cặp `(store_id, item_id)` duy nhất.
  - `sales_train_validation.csv` (`30.490 × 1.919`, kiểm tra `50` dòng đầu): Gồm `6` cột định danh + `1.913` cột ngày (`d_1..d_1913`), `0` null trên toàn bảng, `min = 0`, `max = 763` (`3.049` SKU, `10` cửa hàng, `3` ngành hàng, `7` nhóm hàng, `3` bang).
  - Kiểm tra trùng khóa: `dup_id_count = 0`, `dup_item_store_count = 0`, `dup_price_key_count = 0`.
- **Thống kê EDA định lượng (Giai đoạn 2 — `d_1..d_1913`, tổng `58.327.370` ô):**
  - **Tỷ lệ ngày `sales == 0` toàn tập / theo ngành hàng & bang:**
    - Toàn tập (`d_1..d_1913`): **`68.20%`** (`39.777.094` ô bằng `0`; `18.550.276` ô `> 0`). Trong vùng đã mở bán (`46.027.957` ô *active*), tỷ lệ số 0 nhu cầu thực là **`59.70%`** (`27.477.681` ô).
    - Theo ngành hàng (`cat_id` toàn tập / vùng *active*): `FOODS` **`62.02%`** (`51.20%` *active*), `HOBBIES` **`77.28%`** (`71.59%` *active*), `HOUSEHOLD` **`71.77%`** (`64.64%` *active*).
    - Theo bang (`state_id` toàn tập / vùng *active*): `CA` **`66.21%`** (`56.72%` *active*), `TX` **`69.07%`** (`61.58%` *active*), `WI` **`69.97%`** (`61.71%` *active*).
    - Phân vị & phân phối `sales`: `p50 = 0`, `p75 = 1`, `p90 = 3`, `p95 = 5`, `p99 = 15`, `max = 763`, `mean = 1.1263`, `std = 3.8731`, `skewness = 17.2123`.
  - **Phân loại chuỗi Syntetos–Boylan (`SBC` với ngưỡng $ADI = 1.32$, $CV^2 = 0.49$ trên 30.490 chuỗi):**
    - *Toàn kỳ (`d_1..d_1913` — Overall):* `Smooth` **`980` (`3.21%`)**, `Erratic` **`497` (`1.63%`)**, `Intermittent` **`23.102` (`75.77%`)**, `Lumpy` **`5.911` (`19.39%`)** $\rightarrow$ **`95.16%`** thuộc nhóm gián đoạn/bất thường (`Intermittent + Lumpy`).
    - *Vùng đã mở bán (Active Window):* `Smooth` **`1.875` (`6.15%`)**, `Erratic` **`844` (`2.77%`)**, `Intermittent` **`22.207` (`72.83%`)**, `Lumpy` **`5.564` (`18.25%`)** $\rightarrow$ **`91.08%`** thuộc `Intermittent + Lumpy`.
    - *Phân rã vùng Active theo ngành hàng (`cat_id`):* `FOODS` (`Smooth 1.169`, `Erratic 632`, `Intermittent 8.736`, `Lumpy 3.833`); `HOBBIES` (`Smooth 48`, `Erratic 54`, `Intermittent 4.515`, `Lumpy 1.033`); `HOUSEHOLD` (`Smooth 658`, `Erratic 158`, `Intermittent 8.956`, `Lumpy 698`). Mức độ gián đoạn áp đảo (`> 91%`) cùng `skewness = 17.2123` xác nhận trực tiếp cơ sở toán học để chọn hàm mất mát **Tweedie / Poisson** thay cho MSE.
  - **Tách bạch số 0 cấu trúc (trước tuần `wm_yr_wk` mở bán đầu tiên):**
    - Tổng số 0 cấu trúc (`structural_zero_cells`): **`12.299.413` ô**, chiếm **`21.09%`** toàn bộ ma trận `58.327.370` ô và **`30.92%`** tổng số ô bằng `0`.
    - Số ô `sales > 0` trước tuần mở bán (`unreleased_nonzero_cells`): **`0`** ô — xác nhận tách biệt nhân quả hoàn toàn giữa chưa lên kệ và nhu cầu thực (`demand_zero_cells = 27.477.681`, `nonzero_cells = 18.550.276`, `active_cells = 46.027.957`).
  - **Cấu trúc phân cấp 12 tầng, mùa vụ lịch/SNAP & hiệu năng bộ nhớ (`Peak RAM < 12 GB`):**
    - Kiểm chứng cộng tính 12 cấp trên toàn bộ **`42.840`** chuỗi `(1, 3, 10, 3, 7, 9, 21, 30, 70, 3.049, 9.147, 30.490)` cho sai số tổng hợp **`max_level_sum_abs_diff = 0.0 <= 1e-3`**.
    - Doanh số cuối tuần tăng rõ (`Thứ Bảy = 41.546,9`, `Chủ Nhật = 41.130,0` đv/ngày so với `Thứ Ba–Thứ Năm ~ 30.010–30.369`); ngày phát trợ cấp **SNAP** tạo mức tăng doanh số tại cả 3 bang (**`CA +7.98%`**, **`TX +11.49%`**, **`WI +21.78%`**); theo nhóm sự kiện, `Sporting` tăng **`+3.79%`** trong khi `National` giảm **`-14.59%`**. Tần suất đổi giá tuần (`wow_change_rate`) đạt `1.65%` (`FOODS`), `0.75%` (`HOBBIES`), `0.77%` (`HOUSEHOLD`).
    - Thực thi EDA trên ma trận ép kiểu gọn đạt **Peak RSS = `6.667,8 MB` (`~6.51 GB < 12 GB`)**, `tracemalloc` peak **`2.682,5 MB`**, tổng thời gian **`801,9 s`**.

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
- **Rủi ro #4 — Dung lượng RAM khi chuyển dạng dài (*Wide-to-Long Melt*):** 30.490 × 1.913 $\approx 58.3$ triệu dòng. Bắt buộc áp dụng `downcast_dtypes()` (`float64 -> float32`, `int64 -> int8/int16/int32`) và `category`, kết hợp tính toán vector hóa trên ma trận nén để bảo đảm ngưỡng **Peak RAM < 12 GB** (đo thực tế tại Giai đoạn 2: Peak RSS `6.667,8 MB` $\approx 6.51$ GB, `tracemalloc` peak `2.682,5 MB`).

---

## 5. Mục Đích Sử Dụng & Giới Hạn (Uses)

- **Sử dụng hợp lệ:** Nghiên cứu học thuật và thực nghiệm bài toán dự báo nhu cầu bán lẻ phân cấp, phát triển và kiểm định các phương pháp chống rò rỉ chuỗi thời gian và XAI (SHAP/CheckList).
- **Không khuyến nghị sử dụng cho:** Quyết định nhập hàng/định giá tự động ngoài thực tế mà chưa hiệu chỉnh yếu tố tồn kho bị cắt cụt (*stockout*), lạm phát/bối cảnh hậu-2016 hoặc khu vực địa lý ngoài 3 bang (`CA`, `TX`, `WI`).

---

## 6. Phân Phối & Bảo Trì (Distribution & Maintenance)

- **Bản quyền & Truy cập:** Dữ liệu gốc M5 được phát hành công khai cho mục đích nghiên cứu/giáo dục thông qua Kaggle / MOFC; tệp CSV thô trong `data_raw/` được giữ bất biến cục bộ và loại trừ khỏi lịch sử Git (`.gitignore` bỏ qua `data_raw/*.csv`).
- **Người phụ trách bảo trì trong nhóm:** **TV1** (*Data Engineering, EDA & Anti-Leakage Lead*) đã hoàn tất cập nhật tài liệu này tại Cổng kiểm soát 2 (`Gate 2 PASS`).

---

## 7. Tóm Tắt Kiểm Toán 8 Loại Data Leakage (Kapoor & Narayanan, 2023) — Nghiệm Thu Giai Đoạn 2

| Mã | Loại Data Leakage | Kiểm soát thiết kế trong `m5_forecasting` | Trạng thái kiểm toán thực tế (Giai đoạn 2) | Bằng chứng / Ghi chú thực nghiệm |
| :---: | :--- | :--- | :---: | :--- |
| **`L1.1`** | Không có tập Test độc lập | Khóa `d_1914..d_1941` khỏi pipeline Stage 2–4; chỉ mở 1 lần tại Stage 5. | **PASS — Đã xác minh** | `sales_train_evaluation.csv` và `d_1914..d_1941` hoàn toàn chưa mở (`data_raw/` bất biến); `load_stage2_raw_tables()` khóa `valid_end_day <= 1913`; `data/processed/folds.csv` chỉ chứa `9.285` dòng trong `d_1..d_1913`. |
| **`L1.2`** | Tiền xử lý / TE trước khi chia | Mọi encoder/scaler đóng gói trong `Pipeline`; `InFoldTargetEncoder` dùng LOO trong `fit_transform`. | **PASS — Đã xác minh** | `CausalLagRollingTransformer`, `InFoldTargetEncoder`, `PriceCalendarTransformer` và `StructuralZeroTransformer` đóng gói trọn vẹn trong `build_feature_pipeline()` (`features.py`), kiểm định qua `tests/test_pipeline.py` & `tests/test_data.py`. |
| **`L1.3`** | Feature Selection trên toàn tập | Không chọn đặc trưng ngoài vòng lặp CV. | **PASS — Đã xác minh** | Không chạy chọn đặc trưng ngoài CV ở Giai đoạn 2; mọi thí nghiệm sàng lọc/ablation đặc trưng (`E02–E05`) được cấu hình chạy độc lập bên trong 5-fold CV ở Giai đoạn 4. |
| **`L1.4`** | Dữ liệu trùng lặp lọt Train & Val | Kiểm tra duy nhất `(id, d_num)` và phân tách theo thời gian thuần túy. | **PASS — Đã xác minh** | `compute_structural_zero_mask()` xác minh `dup_id_count = 0`, `dup_item_store_count = 0`, `dup_price_key_count = 0`; tách Train/Val thuần túy theo `d_num` trên `folds.csv`. |
| **`L2`** | Đặc trưng bất hợp pháp / Target Proxy | Trọng số WRMSSE (`compute_m5_hierarchy_weights`) chỉ tính trên 28 ngày cuối của **Train fold**; không dùng biến tương lai. | **PASS — Đã xác minh** | `StructuralZeroTransformer` tách biến phục vụ nhân quả `is_released` (`int8`) khỏi cột chẩn đoán/lọc dòng huấn luyện `is_structural_zero` (chỉ tạo khi bật `include_diagnostic_col=True` & có `sales`, không đưa vào đầu vào mô hình); `unreleased_nonzero_cells = 0`; `compute_m5_hierarchy_weights()` chỉ nhận 28 ngày cuối Train fold. |
| **`L3.1`** | Rò rỉ thời gian (Temporal Leakage) | `build_temporal_folds()` (Expanding Origin, `max(train_d) + embargo < min(val_d)`); `CausalLagRollingTransformer` cấm `lag < 28`. | **PASS — Đã xác minh** | `data/processed/folds.csv` (`9.285` dòng, 5 folds `d_1..d_1913`, thỏa `max(train_d) < min(val_d)`); `CausalLagRollingTransformer` cưỡng chế `min(lags) >= 28`; `prices_df` trong EDA lọc theo `wm_yr_wk <= d_1913`. |
| **`L3.2`** | Rò rỉ theo nhóm / chéo chuỗi | `groupby("id")` bắt buộc trước mọi `shift`/`rolling`; 5 khối validation 28 ngày rời nhau (*disjoint*). | **PASS — Đã xác minh** | Sắp xếp tất định theo `(id, d_num)` (`kind="mergesort"`) + `groupby("id")` trước mọi phép dịch/trượt; 5 khối Val `d_1774..d_1913` (`28` ngày/khối) hoàn toàn rời nhau (*disjoint*). |
| **`L3.3`** | Thiên lệch lấy mẫu tập Test | Adversarial Validation (`d_1886..d_1913` vs các cửa sổ trước) & so sánh phân bố lịch/sự kiện. | **PASS — Đã xác minh** | Adversarial Val (`d_1886..d_1913` vs `d_1830..d_1885`, `2.561.160` dòng): **`ROC-AUC = 0.9962`** (có `month`, do chuyển tháng `Feb–Mar` vs `Mar–Apr`) và **`0.8570`** (không `month`), top biến dịch chuyển: `item_id`, `price_rel_to_hist`, `wday`, `sell_price`, `snap_TX`, `price_momentum`. Phân tích lịch (`calendar.csv`) ghi nhận kỳ Test `d_1914..d_1941` có **`22/28` ngày (`78.57%`)** rơi vào tháng 5 (chưa xuất hiện trong Val `d_1774..d_1913` tháng 12–4), cần theo dõi sát ở Giai đoạn 3–5. |
