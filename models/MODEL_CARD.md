# Model Card — M5 Hierarchical Retail Demand Forecasting System

> Tài liệu này tuân thủ khung chuẩn **Model Cards for Model Reporting** (Mitchell et al., 2019 — [arXiv:1810.03993](https://arxiv.org/abs/1810.03993)).
>
> **Trạng thái hiện tại:** Khung báo cáo chuẩn bị sẵn ở Giai đoạn 1 (`Gate 0–1`). Mọi chỉ số định lượng sẽ được cập nhật chính thức bởi **TV3** sau khi hoàn tất Giai đoạn 4–5 (và mở tập Test `d_1914..d_1941` đúng 1 lần duy nhất).

---

## 1. Chi Tiết Mô Hình (Model Details)

- **Tên hệ thống:** M5 Hierarchical Retail Demand Forecaster (`m5-forecasting`, v0.1.0).
- **Nhóm phát triển:** Nhóm 3 thành viên (`TV1` Data/Anti-Leakage, `TV2` Modeling/Tuning, `TV3` Evaluation/XAI/Serving).
- **Kiến trúc mô hình:**
  - *Baseline Tầng 1 (Proxy):* `SeasonalNaiveBaseline(seasonality=7)` (và `28`).
  - *Baseline Tầng 2:* `LightGBM Regressor` toàn cục với hàm mất mát `Tweedie` (`tweedie_variance_power=1.1`).
  - *Hệ thống cuối dự kiến (Stage 4):* OOF Ensemble kết hợp đa họ mô hình (`LightGBM Tweedie/Poisson`, `CatBoost`, `XGBoost`) kèm bộ biến đổi nhân quả `sklearn.pipeline.Pipeline` (`CausalLagRollingTransformer(min_lag=28)`, `InFoldTargetEncoder` LOO, `PriceCalendarTransformer`) và cắt cận không âm $\hat{y} \ge 0.0$.
- **Phiên bản & Giấy phép:** v0.1.0 (phục vụ mục đích nghiên cứu/học thuật).

---

## 2. Mục Đích Sử Dụng (Intended Use)

- **Mục đích chính:** Dự báo nhu cầu bán lẻ đơn vị theo ngày cho chân trời $h = 28$ ngày trên 30.490 chuỗi đáy (`item_id × store_id`) và tổng hợp cộng tính lên 12 cấp phân cấp (42.840 chuỗi) phục vụ lập kế hoạch tồn kho và báo cáo khoa học.
- **Người dùng mục tiêu:** Giảng viên chấm đồ án, kỹ sư khoa học dữ liệu và bộ phận phân tích chuỗi cung ứng bán lẻ (mô phỏng).
- **Ngoài phạm vi sử dụng (Out-of-Scope):** Không dùng để tự động đặt hàng thực tế khi chưa tích hợp dữ liệu tồn kho/stockout thời gian thực, không áp dụng trực tiếp cho cửa hàng ngoài 3 bang (`CA`, `TX`, `WI`) hoặc giai đoạn kinh tế hậu-2016 có sốc vĩ mô (dịch bệnh, đứt gãy chuỗi cung ứng).

---

## 3. Các Yếu Tố Phân Tách Nhóm (Disaggregated Factors)

Để đánh giá công bằng và tránh chỉ nhìn một con số WRMSSE trung bình (Mitchell et al., 2019), mô hình bắt buộc phải báo cáo kết quả rã nhóm theo 4 trục sau ở Giai đoạn 5:
1. **Theo 12 cấp độ phân cấp (`level_id` 1..12):** Tổng công ty (`Total`), Bang, Cửa hàng, Ngành hàng, Nhóm hàng, tổ hợp Bang/Cửa hàng × Ngành/Nhóm hàng, Mặt hàng, và Cấp đáy `item_id × store_id`.
2. **Theo 3 bang (`state_id`):** `CA`, `TX`, `WI` (khác biệt lịch phát trợ cấp SNAP và sức mua).
3. **Theo 3 ngành hàng (`cat_id`):** `FOODS` (xoay vòng nhanh, nhạy SNAP), `HOBBIES` (bán thưa), `HOUSEHOLD`.
4. **Theo lớp độ thưa Syntetos–Boylan (SBC):** `Smooth`, `Intermittent`, `Erratic`, `Lumpy` và nhóm **Cold-Start** (SKU mới mở bán `< 56` ngày).

---

## 4. Hệ Chỉ Số Đánh Giá (Metrics)

- **1 Chỉ số Tối ưu hóa (Optimizing Metric):** **Hierarchical WRMSSE (12 levels)** — trọng số đô-la tính nghiêm ngặt trên 28 ngày cuối của tập **Train** thuộc từng fold (`L2` anti-leakage), mỗi cấp chiếm đúng $1/12$ tổng trọng số.
- **4 Chỉ số Ngưỡng Thỏa Mãn (Satisficing Metrics):**
  1. Thời gian huấn luyện 5-fold CV: `< 45 phút` (`<= 2700 s`).
  2. Bộ nhớ đỉnh (`Peak RAM`): `< 12 GB` (`<= 12288 MB`).
  3. Độ trễ API suy luận đơn chuỗi (`p95 latency`): `< 100 ms`.
  4. Ràng buộc vật lý & Cold-start: $\min(\hat{y}) \ge 0.0$, sai số cold-start $\le 1.25\times$ Seasonal Naive.

---

## 5. Dữ Liệu Huấn Luyện & Kiểm Thử (Training & Evaluation Data)

- **Dữ liệu huấn luyện & CV:** `sales_train_validation.csv` (`d_1..d_1913`), chia theo `data/processed/folds.csv` gồm **5 folds Expanding Origin** (mỗi fold kiểm định trên 28 ngày không chồng lấn từ `d_1774` đến `d_1913`).
- **Dữ liệu kiểm thử cuối cùng (Final Holdout Test):** `sales_train_evaluation.csv` phân đoạn `d_1914..d_1941` (28 ngày) — khóa tuyệt đối trong Giai đoạn 2–4, mở **duy nhất 1 lần** ở Giai đoạn 5.

---

## 6. Kết Quả Định Lượng & Phân Tích Lỗi (Điền ở Giai đoạn 5)

### 6.1 Bảng Tổng Hợp Chính (5-Fold CV & Final Test)

| Mô hình | Val WRMSSE (mean ± std) | Final Test WRMSSE (`d_1914..d_1941`) | Bootstrap 95% CI (so với Naive) | p-value (Wilcoxon / DM) | Train Time (s) | Peak RAM (MB) | API p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SeasonalNaiveBaseline(7)` (`E00`) | *TBD* | *TBD* | — | — | *TBD* | *TBD* | *TBD* |
| `LightGBM Tweedie Baseline` (`E01`) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `Full System Ensemble` (`En`) | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

### 6.2 Hiệu Năng Rã Nhóm (Disaggregated Evaluation — Stage 5)
- `State` (`CA` / `TX` / `WI`): *TBD (Stage 5)*
- `Category` (`FOODS` / `HOBBIES` / `HOUSEHOLD`): *TBD (Stage 5)*
- `Hierarchy Levels` (Level 1 Total vs Level 12 Bottom): *TBD (Stage 5)*
- `SBC Classes` (`Smooth` / `Intermittent` / `Erratic` / `Lumpy` / `Cold-start`): *TBD (Stage 5)*

### 6.3 Tóm Tắt Error Analysis (100 mẫu) & Ablation Study (Stage 5)
- **Phân bổ 5 nguyên nhân gốc (100 mẫu Validation):** `stockout_zero_inflation` (*TBD%*), `promo_price_spike` (*TBD%*), `holiday_event_shift` (*TBD%*), `cold_start_new_item` (*TBD%*), `outlier_bulk_order` (*TBD%*).
- **Ablation Study:** Ghi nhận $\Delta \text{WRMSSE}$ khi lần lượt tắt từng khối tại `notebooks/02-error-analysis.ipynb`.
- **Kiểm định XAI (SHAP) & CheckList (MFT/INV/DIR):** Xác nhận không có đặc trưng rò rỉ `L2` chi phối bất thường; pass 100% kiểm thử hành vi.

---

## 7. Hạn Chế Đạo Đức & Vận Hành (Ethical & Operational Caveats)

- **Thiên lệch trọng số doanh thu:** Vì WRMSSE đánh trọng số theo doanh thu đô-la, mô hình ưu tiên độ chính xác trên nhóm mặt hàng doanh thu cao (ví dụ `FOODS` và bang `CA`) và có thể có RMSSE cao hơn trên các SKU `HOBBIES` bán thưa giá trị thấp — cần theo dõi qua báo cáo rã nhóm ở Mục 3.
- **Rủi ro vòng lặp phản hồi (*Feedback Loop*):** Nếu triển khai thực tế mà không tách biệt ngày `0` do hết hàng (*stockout*) khỏi ngày `0` do không có nhu cầu, mô hình có nguy cơ khuếch đại tình trạng thiếu hàng.
- **Giám sát hậu triển khai:** Áp dụng kế hoạch 2 tầng (Operational p95/4xx/5xx + Statistical PSI/KS-test & Realized WRMSSE) với cơ chế rollback về `SeasonalNaiveBaseline(7)` khi vượt ngưỡng cảnh báo.
