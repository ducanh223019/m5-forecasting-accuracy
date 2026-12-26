# Model Card — M5 Hierarchical Retail Demand Forecasting System

> Tài liệu này tuân thủ khung chuẩn **Model Cards for Model Reporting** (Mitchell et al., 2019 — [arXiv:1810.03993](https://arxiv.org/abs/1810.03993)).
>
> **Trạng thái hiện tại:** Đã chốt mô hình cuối `E08` (XGBoost Tweedie). Tập Test `d_1914..d_1941` đã mở **duy nhất một lần** ngày 25/12/2026 cho `E08`: WRMSSE 0,6741 (Mục 6.4). Các thử nghiệm cải tiến sau đánh giá (`E11`, `E11-DIR`, `E12`, `E13` và các bản phối trộn ở Mục 6.5) **chỉ đánh giá trên 5-fold CV (OOF)**, tuyệt đối không mở lại tập Test.

---

## 1. Chi Tiết Mô Hình (Model Details)

- **Tên hệ thống:** M5 Hierarchical Retail Demand Forecaster (`m5-forecasting`, v0.1.0).
- **Nhóm phát triển:** Nhóm 3 thành viên (`TV1` Data/Anti-Leakage, `TV2` Modeling/Tuning, `TV3` Evaluation/XAI/Demo).
- **Kiến trúc mô hình:**
  - *Baseline Tầng 1 (Proxy):* `SeasonalNaiveBaseline(seasonality=7)` (và `28`).
  - *Baseline Tầng 2:* `LightGBM Regressor` toàn cục với hàm mất mát `Tweedie` (`tweedie_variance_power=1.1`).
  - *Mô hình cuối:* `E08`, XGBoost Tweedie, 212 cây, huấn luyện trên `d_1..d_1913`.
  - *Phương án đã thử (Stage 4):* OOF Ensemble kết hợp đa họ mô hình (`LightGBM Tweedie/Poisson`, `CatBoost`, `XGBoost`) kèm bộ biến đổi nhân quả `sklearn.pipeline.Pipeline` (`CausalLagRollingTransformer(min_lag=28)`, `InFoldTargetEncoder` LOO, `PriceCalendarTransformer`) và cắt cận không âm $\hat{y} \ge 0.0$.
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
- **3 Chỉ số Ngưỡng Thỏa Mãn (Satisficing Metrics):**
  1. Thời gian huấn luyện 5-fold CV: `< 45 phút` (`<= 2.700 s`).
  2. Bộ nhớ đỉnh (`Peak RAM`): theo cấu hình môi trường — chuẩn Google Colab High-RAM `<= 51.200 MB` (`> 50 GB`, `configs/base.yaml`), máy cục bộ 32 GB RAM `<= 24.576 MB` (`configs/local.yaml`).
  3. Ràng buộc vật lý & Cold-start: $\min(\hat{y}) \ge 0.0$, không `NaN/Inf`, sai số cold-start $\le 1.25\times$ Seasonal Naive.

---

## 5. Dữ Liệu Huấn Luyện & Kiểm Thử (Training & Evaluation Data)

- **Dữ liệu huấn luyện & CV:** `sales_train_validation.csv` (`d_1..d_1913`), chia theo `data/processed/folds.csv` gồm **5 folds Expanding Origin** (mỗi fold kiểm định trên 28 ngày không chồng lấn từ `d_1774` đến `d_1913`).
- **Dữ liệu kiểm thử cuối cùng (Final Holdout Test):** `sales_train_evaluation.csv` phân đoạn `d_1914..d_1941` (28 ngày) — khóa tuyệt đối trong Giai đoạn 2–4, mở **duy nhất 1 lần** ở Giai đoạn 5.

---

## 6. Kết Quả Định Lượng & Phân Tích Lỗi

Số liệu tính trên OOF của 5 fold (`d_1774..d_1913`), tạo bằng `python -m m5_forecasting.stage5`; bảng gốc ở `reports/stage5_*.csv`. Kết quả Test ở Mục 6.4.

### 6.1 Bảng tổng hợp chính

| Mô hình | Val WRMSSE (mean ± std) | Final Test | Hiệu so với Naive, CI 95% theo fold | p (Diebold–Mariano) | Train time (s) | Peak RAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Seasonal Naive (`E00`) | 1,1235 ± 0,1916 | 0,9128 | — | — | 9,8 | 1.537 |
| LightGBM Tweedie baseline (`E01`) | 0,8496 ± 0,0657 | Không chạy | −0,274 [−0,501; −0,047] | 0,035 | 2.000,5 | 6.329 |
| XGBoost Tweedie (`E08`) | 0,6683 ± 0,0619 | 0,6741 | −0,455 [−0,718; −0,192] | 0,001 | 595,6 | 13.579 |
| Ensemble + hệ số ngành hàng (`E10`) | 0,6650 ± 0,0395 | Không chạy | −0,459 [−0,699; −0,218] | < 0,001 | 2.966,4 | 13.579 |

- **Chưa chứng minh được `E10` tốt hơn `E08`:** hiệu −0,0033, CI 95% [−0,052; +0,046], thắng 3/5 fold, p = 0,51. `E10` thua ở fold 4 (0,592 so với 0,550), fold gần Test nhất.
- **Wilcoxon trên 5 fold** có p nhỏ nhất là 0,0625 nên không dùng để kết luận ở mức 0,05.
- **Ngưỡng RAM và thời gian:** `E08` đạt **cả hai** ngưỡng RAM (`<= 51.200 MB` Colab High-RAM và `<= 24.576 MB` máy cục bộ; ghi chú ngưỡng cũ `12.288 MB` được thay bằng cấu hình theo môi trường trong `configs/base.yaml` và `configs/local.yaml`). Trên phép đo gốc, `E10` đầu-cuối (`E08` + `E09` + bước blend) tốn 2.966,4 s, vượt ngưỡng 2.700 s.
- **Benchmark đồng bộ trên một máy (chỉ dùng CPU):** đo lại ngày 25/12/2026 trên `AMD Ryzen 7 7840H  w/ Radeon 780M Graphics` (16 luồng, 31,3 GB RAM; `reports/benchmark_local/`). Toàn bộ 5 cấu hình đạt cả hai ngưỡng RAM (`<= 24.576 MB` và `<= 51.200 MB`). Với ngưỡng thời gian `<= 2.700 s` khi train hoàn toàn trên CPU: `E00` (7,1 s), `E01` (1.243,1 s) và `E09` (1.645,6 s) **đạt**; `E08` (3.058,6 s) và `E10` đầu-cuối (4.815,9 s) **vượt ngưỡng** trên CPU thuần (trong khi `E08` trên GPU gốc chỉ mất 595,6 s ≈ 10 phút).

  | Mô hình | Train CPU 5 fold (s) | RAM đỉnh (MB) | `wrmsse_retrained` / `wrmsse_logged` | 1 SKU × 28 ngày p50/p95 (ms) | 30.490 SKU p50/p95 (ms) |
  | :--- | :---: | :---: | :---: | :---: | :---: |
  | `E00` | 7,1 | 3.321,0 | 1,123518 / 1,123518 | 0,0052 / 0,0057 | 1,5 / 1,6 |
  | `E01` | 1.243,1 | 6.590,0 | 0,849603 / 0,849603 | 0,4994 / 0,8746 | 1.672,8 / 1.733,8 |
  | `E08` | 3.058,6 | 24.057,0 | 0,670704 / 0,668277 | 0,3743 / 0,5824 | 510,0 / 573,8 |
  | `E09` | 1.645,6 | 16.157,0 | 0,680824 / 0,680717 | 0,4640 / 0,7625 | 2.239,6 / 2.276,8 |
  | `E10` (đầu-cuối) | 4.815,9 | 24.057,0 | 0,664970 / 0,664970 | 0,9949 / 1,1971 | 2.797,2 / 2.827,2 |

  Độ lệch tuyệt đối lớn nhất khi suy luận fold 4 so với OOF đã lưu: `E01` `3,81e-6`, `E08` `7,63e-6`, `E09` `6,60e-6`. Thời gian chuẩn bị một lần (trung vị 3 lượt): nạp dữ liệu `7,712 s`, dựng đặc trưng `16,813 s`, nạp mô hình `E08` `0,012 s`.
- **Điểm OOF hơi lạc quan** vì `E08` dừng sớm trên chính fold kiểm định.
- OOF của `E08` được lưu trước khi có bước đặt 0 cho SKU chưa mở bán; áp bước này làm trung bình đổi +0,00005.
- **Cold-start (ngưỡng `<= 1,25x` Seasonal Naive), hai cách đo:**

  | OOF | RMSSE có trọng số, `< 56` ngày | `evaluate_cold_start_bound()`: SKU chưa có giá trong Train, fold 0 / 1 / 2 | Kết quả |
  | :--- | :---: | :---: | :---: |
  | `E08`, bản đã lưu | 0,73x | **1,7239x / 1,5851x** / 0,9315x | **Chưa đạt** |
  | `E08`, sau khi đặt 0 | 0,73x | 0,9157x / 0,8630x / 0,8164x | **Đạt** |
  | `E13(E08+MLP)` | 0,73x | 0,9175x / 0,8651x / 0,8139x | **Đạt** |

  Cách đầu gán trọng số 0 cho SKU chưa từng bán nên không thấy lỗi này. Mô hình cuối và demo đã áp bước đặt 0. Vì cả hai mô hình đều đạt sau bước này, lý do ưu tiên `E13` là WRMSSE chứ không phải cold-start. Chi tiết: `reports/bao_cao_tv3/BAO_CAO_TV3.md` mục 11.5.

### 6.2 Hiệu năng rã nhóm
RMSSE cấp 12 có trọng số doanh thu của `E08`:

| Trục | Kết quả |
| :--- | :--- |
| Bang | `CA` 1,035 · `TX` 1,006 · `WI` 1,092 |
| Cửa hàng kém nhất | `WI_2` 1,210 · `CA_2` 1,197 |
| Ngành hàng | `FOODS` 1,059 · `HOBBIES` 1,048 · `HOUSEHOLD` 1,011 |
| SBC | Smooth 0,942 · Erratic 0,939 · Lumpy 1,076 · Intermittent 1,085 |
| Dưới 56 ngày bán | 6,147 (Naive 8,435), dự báo cao 25%, 134 cửa sổ, gần như không có doanh thu |
| Cấp phân cấp (WRMSSE) | Cấp 1: 0,412 · Cấp 12: 1,043 |

### 6.3 Phân tích lỗi, ablation, SHAP và CheckList
- **100 mẫu lỗi lớn nhất** (`reports/stage5_error_sample_100.csv`, **100/100 đã được rà soát thủ công**, `reviewed=True`; một mẫu có thể mang nhiều nhãn: 27 đơn nhãn, 5 đa nhãn, 68 không thuộc 5 nhãn):
  - **Tổng theo 5 nhóm chuẩn hóa:** hết hàng / chuỗi số 0 (`stockout_zero_inflation`) **23**, lễ/SNAP xác nhận SSE (`holiday_event_shift`) **10**, đơn mua sỉ / đỉnh đột biến (`outlier_bulk_order`) **3**, cold-start (`cold_start_new_item`) **1**, giảm giá (`promo_price_spike`) **0**, không thuộc 5 nhãn **68**.
  - **Phát hiện đứt bán ngắn:** trong 23 mẫu `stockout_zero_inflation` có **9 mẫu đứt bán ngắn (3–6 ngày 0 liên tiếp trên SKU bán nhanh)**, 8 mẫu đứt bán dài, 1 mẫu sụt cung 6/28 ngày (`FOODS_3_499`, `CA_3`) và 5 mẫu chuỗi 0 ngắn/đứt đợt bán khác (gồm 1 mẫu trùng 7 ngày giảm giá).
  - **Phân rã 68 mẫu không thuộc 5 nhãn (ghi chú chính):** dao động tự nhiên ở SKU doanh thu rất lớn **29**, lệch mức dự báo thấp **18**, xu hướng đổi mạnh / phản ứng trễ **10**, lệch mức dự báo cao **7**, dao động/sai số ngẫu nhiên ngày đỉnh **4**.
  - **Kiểm định giả dược (placebo) lễ/SNAP** (`reports/stage5_holiday_placebo.csv`): độ dời 0 ngày gắn nhãn **9,48%** cửa sổ / **7,03%** doanh thu, cao hơn rõ về tỷ trọng doanh thu so với các độ dời giả 7 ngày (**8,49%** / **4,99%**), 14 ngày (**7,84%** / **4,52%**) và 21 ngày (**7,98%** / **4,67%**).
  - **Cận trên cải thiện WRMSSE nếu dự báo đúng tuyệt đối** (`reports/stage5_cause_ceilings.csv`): `holiday_event_shift` **0,0477** (14.447 cửa sổ, 9,48%), `outlier_bulk_order` **0,0300** (2.040, 1,34%), `promo_price_spike` **0,0041** (354, 0,23%), `stockout_zero_inflation` **0,0026** (2.889, 1,90%), `cold_start_new_item` **0,0004** (134, 0,09%), không nhãn nào **0,4738** (133.380, 87,49%).
- **Thành phần sai số cấp 12:** khoảng 53% ngang mức nhiễu ngẫu nhiên tối thiểu (Poisson), 15% do lệch mức bán, 32% còn lại.
- **Ablation** (hiệu WRMSSE "có − không có", âm là có ích). Bốn dòng đầu huấn luyện lại bản thu nhỏ của `E08` (1/5 số ngày thường, mọi ngày sự kiện, 250 cây, một seed); bản đủ đặc trưng đạt 0,701.

  | Thành phần | Hiệu | CI 95% | Fold có ích |
  | :--- | :---: | :---: | :---: |
  | Lag/rolling | −0,191 | [−0,295; −0,088] | 5/5 |
  | Giá và SNAP | −0,029 | [−0,127; +0,069] | 3/5 |
  | Lọc số 0 cấu trúc | −0,012 | [−0,043; +0,019] | 4/5 |
  | Target encoding (đã loại) | +0,150 | [+0,033; +0,267] | 0/5 |
  | Hệ số ngành hàng (OOF) | −0,005 | [−0,051; +0,042] | 3/5 |
  | Blend với LightGBM (OOF) | +0,001 | [−0,004; +0,007] | 4/5 |

- **SHAP:** trung bình trượt 56, 28, 14 ngày chiếm 55% tổng ảnh hưởng; top-20 không có biến lạ hay dấu hiệu rò rỉ. Các quy luật chính trong EDA đều xuất hiện cùng chiều; chi tiết ở [`docs/XAI.md`](../docs/XAI.md).
- **CheckList:** đảo dòng đạt 100%; tăng lịch sử bán thì dự báo tăng 93%; lịch sử toàn 0 cho dự báo dưới 0,5 đạt 70%; giảm giá 20% mà dự báo không giảm chỉ đạt 53%, và tổng dự báo giảm 19% (sai chiều).

### 6.4 Kết quả trên tập Test
- **WRMSSE:** `E08` 0,6741 · Seasonal Naive 0,9128 · trung bình 28 ngày (MA28) 1,1183.
- **Tổng 28 ngày:** mặt hàng × cửa hàng sai 27,5% (MA28 28,0%); toàn hệ thống sai 5,0%, **kém MA28** (3,9%), do dự báo thấp.
- **Phản ứng trễ:** hàng vừa tăng trên gấp đôi bị dự báo thấp 26,7%; hàng vừa giảm trên một nửa bị dự báo cao 29,9%.
- **Chi phí mô hình cuối (CPU):** huấn luyện 336,4 s, RAM đỉnh 17.079 MB — **đạt** cả ngưỡng Colab High-RAM (`<= 51.200 MB`) lẫn ngưỡng máy cục bộ (`<= 24.576 MB`).
- **Tính toàn vẹn tập Test:** chỉ mở duy nhất một lần cho `E08`; các thử nghiệm ở Mục 6.5 không mở lại `d_1914..d_1941`.
- Chi tiết: [`reports/bao_cao_E08/BAO_CAO.md`](../reports/bao_cao_E08/BAO_CAO.md) mục 4.6; bảng gốc ở `reports/final_E08/`.

### 6.5 Thử nghiệm cải tiến sau đánh giá & nhánh Deep Learning (chỉ 5-fold CV, KHÔNG mở lại Test)

Toàn bộ kết quả dưới đây trích từ `reports/tv3_improvements/*.csv`, `models/e12_l9_reconciled_meta.json` và `models/e13_mlp_l9_meta.json`, đánh giá nghiêm ngặt trên OOF 5 fold (`d_1774..d_1913`).

| Mô hình | WRMSSE ± std | Fold 4 | L1–L9 | L9 | Δ vs `E08` | CI 95% | Thắng | DM p | FOODS < 0 | WI_2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E08` (tham chiếu) | 0,6683 ± 0,0619 | 0,5502 | 0,5436 | 0,6912 | 0,0000 | — | — | — | 10/10 | 1,2096 |
| `E11` | 0,6745 ± 0,0700 | 0,5470 | 0,5528 | 0,6941 | +0,0062 | [−0,0225; +0,0350] | 3/5 | 0,4509 | 10/10 | 1,2070 |
| `E11-DIR` | 0,6750 ± 0,0693 | 0,5491 | 0,5523 | 0,6928 | +0,0067 | [−0,0253; +0,0388] | 4/5 | 0,0972 | 10/10 | 1,2082 |
| `E12(E08+L9)` | 0,6594 ± 0,0628 | 0,5369 | 0,5323 | 0,6675 | −0,0089 | [−0,0283; +0,0106] | 3/5 | 0,0436 | 10/10 | 1,2063 |
| `E12(E11+L9)` | 0,6630 ± 0,0667 | 0,5365 | 0,5381 | 0,6688 | −0,0052 | [−0,0362; +0,0257] | 3/5 | 0,7355 | 10/10 | 1,2038 |
| **`E13(E08+MLP)`** | **0,6381 ± 0,0575** | **0,5285** | **0,5049** | **0,6441** | **−0,0302** | **[−0,0375; −0,0228]** | **5/5** | **0,00338** | 10/10 | 1,2017 |
| `E08+Blend(E12,E13)` | 0,6394 ± 0,0580 | 0,5285 | 0,5065 | 0,6450 | −0,0289 | [−0,0347; −0,0231] | 5/5 | 0,00339 | 10/10 | 1,2018 |
| `E11+MLP(L9)` | 0,6437 ± 0,0604 | 0,5294 | 0,5132 | 0,6484 | −0,0246 | [−0,0369; −0,0123] | 5/5 | 0,8694 | 10/10 | 1,1992 |
| `E11+Blend(E12,E13)` | 0,6435 ± 0,0602 | 0,5294 | 0,5130 | 0,6481 | −0,0248 | [−0,0367; −0,0129] | 5/5 | 0,8623 | 10/10 | 1,1992 |

- **Phân rã giá & quyết định ràng buộc đơn điệu (`E11-DIR`, giảm giá 20% trên `E08` fold 4):** tổng 5 cột giá đạt tỷ lệ qua 49,05% / tổng dự báo đổi **−22,89%** (tỷ số 0,7711); nguyên nhân chính nằm ở `price_rel_to_hist` (40,62% / **−13,93%**) và `price_momentum_7d` (59,40% / **−11,29%**), còn `price_rel_to_max` (44,72% / −2,59%), `price_rel_to_dept` (63,75% / −1,95%) và `sell_price` (64,32% / −0,67%) tác động nhỏ. Ràng buộc đơn điệu chọn lọc (`E11-DIR`, train 640,4 s) nâng tỷ lệ qua lên **96,17%** (tỷ số 5 cột **1,1403**, 3 cột chọn lọc **1,1607**) nhưng WRMSSE tăng lên **0,6750** (kém `E08` +0,0067 và `E11` +0,0005), nên quyết định **`keep_monotone=False`**.
- **Mô hình cấp `L9` & nhánh Deep Learning (`E12` vs `E13`):** cùng bộ đặc trưng neo gốc `origin -> h=1..28`, `E12` (LightGBM `L9`, 95,62 s, RAM 2.410,1 MB theo mẫu RSS rời rạc) đạt L9 thô **0,6828**, còn `E13` (PyTorch MLP + Entity Embeddings, 84.367 tham số, RTX 4060 Laptop GPU, 356,51 s, VRAM đỉnh 504,51 MB) đạt L9 thô **0,6685** (thắng 4/5 fold trước `E12`, chỉ thua fold 2: 0,7503 vs 0,7103). Khi điều hòa `L9 → L12` bằng Nested LOFO lên `E08`, `E13(E08+MLP)` giảm **−0,0302 WRMSSE** (5/5 fold, DM p = 0,00338); cold-start ở `E12` chọn `α = 1,0` ở cả 5 fold nên không cần thu hẹp thêm. Trong `E08+Blend(E12,E13)`, Nested LOFO gán trọng số `w_dl = 1,0` ở 4/5 fold (`0,8` ở fold 1).
- **Thiên lệch `FOODS` theo 10 cửa hàng (chưa giải quyết triệt để):** cả **10/10 cửa hàng** vẫn có độ lệch âm trên mọi ứng viên (`E08`: tổng −3,51%, TB −3,23%, `WI_2` −7,60%; `E13(E08+MLP)`: tổng −2,86%, TB −2,66%, `WI_2` −6,86%; `E11`: tổng −4,25%; `E11-DIR`: tổng −4,33%; `E12(E08+L9)`: tổng −3,84%).
- **Phản ứng trễ & WAPE tổng 28 ngày so với `MA28`:** `E13(E08+MLP)` hạ WAPE 28 ngày cấp L1 xuống **2,05%** (so với `E08` 2,48%, `E12(E08+L9)` 2,72%, `E11` 2,98%, `E11-DIR` 3,06%, `MA28` 3,53%) và cấp L12 đạt **30,74%** (`E08` 30,81%, `MA28` 30,77%), nhưng phản ứng trễ vẫn rõ (`E13(E08+MLP)`: +29,49% khi giảm >50% và −24,85% khi tăng >100%, so với `E08` +29,10% / −25,41% và `MA28` −44,19% / −2,04%).

---

## 7. Hạn Chế Đạo Đức & Vận Hành (Ethical & Operational Caveats)

- **Thiên lệch trọng số doanh thu:** Vì WRMSSE đánh trọng số theo doanh thu đô-la, mô hình ưu tiên độ chính xác trên nhóm mặt hàng doanh thu cao (ví dụ `FOODS` và bang `CA`) và có thể có RMSSE cao hơn trên các SKU `HOBBIES` bán thưa giá trị thấp — cần theo dõi qua báo cáo rã nhóm ở Mục 3.
- **Không dùng để mô phỏng khuyến mãi:** giảm giá 20% làm tổng dự báo `E08` giảm 22,89% khi đổi đồng thời 5 cột giá (tỷ lệ qua 49,05%, chủ yếu do `price_rel_to_hist` −13,93% và `price_momentum_7d` −11,29%). Đã thử ràng buộc đơn điệu chọn lọc trên 5-fold CV đầy đủ (`E11-DIR`): đúng chiều mạnh (tỷ lệ qua 96,17%, tỷ số 5 cột 1,1403 / 3 cột chọn lọc 1,1607) nhưng WRMSSE tăng lên 0,6750 (xấu hơn `E08` +0,0067 và `E11` +0,0005), nên giữ `keep_monotone=False` và chưa dùng cho mô phỏng khuyến mãi.
- **Phản ứng chậm khi nhu cầu đổi đột ngột:** dự báo bám theo mức bán trung bình gần đây, thể hiện ở cả 5 ca waterfall.
- **Rủi ro vòng lặp phản hồi (*Feedback Loop*):** Nếu triển khai thực tế mà không tách biệt ngày `0` do hết hàng (*stockout*) khỏi ngày `0` do không có nhu cầu, mô hình có nguy cơ khuếch đại tình trạng thiếu hàng.
- **Hướng mở rộng nếu triển khai thực tế:** Nếu đưa mô hình ra hệ thống bán lẻ thực tế, cần theo dõi trôi phân bố (`PSI`/`KS-test`), đánh giá `Realized WRMSSE` sau mỗi chu kỳ 28 ngày và lọc các đợt đứt hàng (*stockout*) trước khi tái huấn luyện.
