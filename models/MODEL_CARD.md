# Model Card — M5 Hierarchical Retail Demand Forecasting System

> Tài liệu này tuân thủ khung chuẩn **Model Cards for Model Reporting** (Mitchell et al., 2019 — [arXiv:1810.03993](https://arxiv.org/abs/1810.03993)).
>
> **Trạng thái hiện tại:** Đã chốt mô hình cuối `E08` (XGBoost Tweedie). Tập Test `d_1914..d_1941` đã mở một lần ngày 25/12/2026: WRMSSE 0,6741 (Mục 6.4).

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
  1. Thời gian huấn luyện 5-fold CV: `< 45 phút` (`<= 2700 s`).
  2. Bộ nhớ đỉnh (`Peak RAM`): chuẩn Google Colab `<= 12.288 MB` (`12 GB`, `configs/base.yaml`); chuẩn máy cục bộ `<= 24.576 MB` (`24 GB`, `configs/local.yaml`).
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
- **Chi phí của `E10`** tính đầu-cuối (`E08` + `E09` + bước blend), vượt ngưỡng 2.700 s. RAM đỉnh của `E08` vượt ngưỡng 12.288 MB trong `configs/base.yaml`, nhưng đạt mức 24.576 MB cho máy cục bộ (`configs/local.yaml`).
- **Đo lại đồng bộ trên CPU (`Intel Core i9-14900K`, `30,6 GB` RAM):** `E08` mất `2.297,8 s`, RAM đỉnh `19.621 MB` (bị dừng 2 lần do gần hết RAM rồi chạy tiếp từ fold đã lưu nên thời gian có thể hơi cao; bảng giữ nguyên trên cùng phần cứng để so công bằng với `E00/E01/E09/E10` — chi tiết ở `reports/benchmark_local/README.md`).
- **Điểm OOF hơi lạc quan** vì `E08` dừng sớm trên chính fold kiểm định.
- OOF của `E08` được lưu trước khi có bước đặt 0 cho SKU chưa mở bán; áp bước này làm trung bình đổi +0,00005.
- **Cold-start (ngưỡng `<= 1,25x` Seasonal Naive):** đo bằng `evaluate_cold_start_bound()`, OOF `E08` đã lưu **không đạt** (SKU chưa có giá trong Train: 1,72x ở fold 0, 1,59x ở fold 1); sau bước đặt 0 thì **đạt** (cao nhất 0,92x). `E11–E14` đã áp sẵn bước này và đều đạt. Con số 0,73x ở nhóm dưới 56 ngày là RMSSE có trọng số doanh thu nên không thấy lỗi này. Mô hình cuối và demo đã áp bước đặt 0.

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
- **100 mẫu lỗi lớn nhất (đã hoàn tất rà soát 100/100 mẫu, `reviewed = True`; một mẫu có thể mang nhiều nhãn):**
  - *Sau rà soát thủ công (so với luật gợi ý ban đầu):* **hết hàng 21** (luật: 8; xác nhận 8/11 ca đứt bán ngắn 3–6 ngày, thêm `#70` 13 ngày 0, `#10/#43` 2 ngày 0 và `#22/#96` di chứng hết hàng kỳ trước), **lễ/SNAP 12** (luật: 31; loại 20/31 nhãn trùng hợp, khớp kết quả giả dược 18,6–20,9% vs 22,3%), **đơn mua sỉ 4** (luật: 3; thêm `#11`), **SKU mới 1** (luật: 1), **giảm giá 0** (luật: 0), **không thuộc 5 nhóm chuẩn 64** (gồm 34 dao động từng ngày, 12 dự báo thấp hệ thống, 10 thuần phản ứng trễ — tổng 19 nếu tính cả kèm nhóm chuẩn — và 8 đổi mức nhu cầu đột ngột). Bảng gốc đồng bộ ở `reports/stage5_error_sample_100.csv`, `reports/bao_cao_E08/bang/ra_soat_100_mau.csv` và `reports/bao_cao_E08/bang/tong_hop_ra_soat_100_mau.csv`.
- **Thành phần sai số cấp 12:** khoảng 53% ngang mức nhiễu ngẫu nhiên tối thiểu (Poisson), 15% do lệch mức bán, 32% còn lại.
- **Ablation** (hiệu WRMSSE "có − không có", âm là có ích). Năm dòng đầu huấn luyện lại bản thu nhỏ của `E08` (1/5 số ngày thường, mọi ngày sự kiện, 250 cây, một seed); bản đủ đặc trưng đạt 0,701.

  | Thành phần | Hiệu | CI 95% | Fold có ích |
  | :--- | :---: | :---: | :---: |
  | Lag/rolling | −0,191 | [−0,295; −0,088] | 5/5 |
  | Giá và SNAP | −0,029 | [−0,127; +0,069] | 3/5 |
  | Lọc số 0 cấu trúc | −0,012 | [−0,043; +0,019] | 4/5 |
  | Target encoding (đã loại) | +0,150 | [+0,033; +0,267] | 0/5 |
  | Ràng buộc đơn điệu theo giá (5 biến, đã loại) | +0,026 | [−0,049; +0,100] | 1/5 |
  | Hệ số ngành hàng (OOF) | −0,005 | [−0,051; +0,042] | 3/5 |
  | Blend với LightGBM (OOF) | +0,001 | [−0,004; +0,007] | 4/5 |

- **SHAP:** trung bình trượt 56, 28, 14 ngày chiếm 55% tổng ảnh hưởng; top-20 không có biến lạ hay dấu hiệu rò rỉ. Các quy luật chính trong EDA đều xuất hiện cùng chiều; chi tiết ở [`docs/XAI.md`](../docs/XAI.md).
- **CheckList:** đảo dòng đạt 100%; tăng lịch sử bán thì dự báo tăng 93%; lịch sử toàn 0 cho dự báo dưới 0,5 đạt 70%; giảm giá 20% mà dự báo không giảm chỉ đạt 53%, và tổng dự báo giảm 19% (sai chiều).

### 6.4 Kết quả trên tập Test (mở duy nhất 1 lần cho `E08`)
- **WRMSSE:** `E08` 0,6741 · Seasonal Naive 0,9128 · trung bình 28 ngày (MA28) 1,1183.
- **Tổng 28 ngày:** mặt hàng × cửa hàng sai 27,5% (MA28 28,0%); toàn hệ thống sai 5,0%, **kém MA28** (3,9%), do dự báo thấp.
- **Phản ứng trễ:** hàng vừa tăng trên gấp đôi bị dự báo thấp 26,7%; hàng vừa giảm trên một nửa bị dự báo cao 29,9%.
- **Chi phí mô hình cuối (CPU):** huấn luyện 336,4 s, RAM đỉnh 17.079 MB (vượt ngưỡng 12.288 MB, đạt 24.576 MB).
- Chi tiết: [`reports/bao_cao_E08/BAO_CAO.md`](../reports/bao_cao_E08/BAO_CAO.md) mục 4.6; bảng gốc khóa toàn vẹn ở `reports/final_E08/`.

### 6.5 Thử nghiệm cải tiến 1 biến trên 5-fold CV (`E11–E14`) và tối ưu RAM đỉnh (Giai đoạn C)
Mọi thí nghiệm dưới đây chỉ chạy trên **5-fold CV cố định `d_1..d_1913`** (`folds.csv`, `seed = 42`, `lag >= 28`, RTX 4060 CUDA streaming); **tuyệt đối không mở lại tập Test `d_1914..d_1941`** và giữ nguyên `E00–E10` trong `reports/experiments.csv`.

| Mã | Giả thuyết (1 biến trên nền `E08`) | Val WRMSSE (mean ± std) | Hiệu vs `E08` (CI 95% fold) | Fold thắng | p (DM) | Hiệu cấp 12 (CI 95%) | Quyết định |
| :-: | :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| `E11` | +3 tỷ số xu hướng `lag >= 28` (40 ĐT) | 0,6753 ± 0,0547 | +0,0070 [−0,0110; +0,0250] | 2/5 | 0,348 | −0,0016 [−0,0027; −0,0004] | Loại |
| `E12` | +5 cờ nghi hết hàng nhân quả (42 ĐT) | 0,6740 ± 0,0665 | +0,0058 [−0,0093; +0,0208] | 2/5 | 0,431 | −0,0025 [−0,0037; −0,0012] | Loại |
| `E13` | +5 tương tác `sự kiện × ngành` (42 ĐT) | 0,6704 ± 0,0678 | +0,0021 [−0,0239; +0,0281] | 4/5 | 0,782 | −0,0014 [−0,0025; −0,0004] | Loại |
| `E14` | Đơn điệu `−1` chỉ trên 3 biến giảm giá tương đối (37 ĐT) | 0,6761 ± 0,0695 | +0,0078 [−0,0105; +0,0261] | 2/5 | 0,171 | +0,0017 [+0,0006; +0,0028] | Loại |

- **Kết quả chẩn đoán chính:** `E11` không giảm phản ứng trễ (gốc rễ là khoảng trống 27 ngày gần nhất khi `lag >= 28`); `E12` cải thiện cấp 12 tốt nhất (`−0,0025`) nhưng `FOODS` vẫn âm `10/10` cửa hàng (`−3,23% → −3,71%`); `E13` thắng `4/5` fold và giảm MAE 13 sự kiện (`0,0491 → 0,0444`) nhưng fold 1 tăng `+0,0394`; `E14` chứng minh 3 biến giảm giá tương đối gây gần như 100% lỗi ngược chiều (`×0,808` vs `sell_price` `×0,992`) và nâng CheckList `DIR` lên `94,4%` (5 biến) / `100,0%` (3 biến promo), nhưng vẫn làm tăng WRMSSE `+0,0078` (nhỏ hơn 3,3× so với ép cả 5 biến ở ablation thu nhỏ `+0,0256`). Vì `0/4` đạt `keep`, không ghép `E15`; **`E08` tiếp tục là mô hình đơn được chọn.**
- **Tối ưu RAM đỉnh (`reports/stage_c_ram_benchmark.json`):** Ép kiểu `float32` theo khối chuỗi (`series_chunk = 4096`) kết hợp `xgb.QuantileDMatrix` streaming (`chunk_days = 96`) giảm đỉnh bộ nhớ HĐH ở Fold 0 từ **`22.665,6 MB` xuống `16.959,5 MB` (`−5.706,1 MB` / `−25,2%`)** và RSS lấy mẫu đối xứng từ **`18.938,3 MB` xuống `13.348,0 MB` (`−5.590,3 MB` / `−29,5%`)**, giữ khớp tuyệt đối WRMSSE Fold 0 (`0,669130`). Chạy đủ 5 fold streaming đạt đỉnh HĐH `18.011,7 MB` (RSS `14.120,1 MB`, WRMSSE `0,668324`), nằm gọn dưới ngưỡng cục bộ `24.576 MB` nhưng vẫn vượt ngưỡng Colab `12.288 MB`.
- Bảng gốc: `reports/stage_c_*.csv`, `reports/stage_c_*.json` và `reports/experiments.csv` (`E00–E14`).

---

## 7. Hạn Chế Đạo Đức & Vận Hành (Ethical & Operational Caveats)

- **Thiên lệch trọng số doanh thu:** Vì WRMSSE đánh trọng số theo doanh thu đô-la, mô hình ưu tiên độ chính xác trên nhóm mặt hàng doanh thu cao (ví dụ `FOODS` và bang `CA`) và có thể có RMSSE cao hơn trên các SKU `HOBBIES` bán thưa giá trị thấp — cần theo dõi qua báo cáo rã nhóm ở Mục 3.
- **Không dùng để mô phỏng khuyến mãi:** giảm giá 20% trên `E08` làm tổng dự báo giảm 19,0% (`×0,810`, tỷ lệ đạt `52,8%`), chủ yếu do 3 biến giảm giá tương đối phản ánh đợt xả kho cuối vòng đời (`×0,808` khi chỉ giảm 3 biến này, trong khi `sell_price` tuyệt đối gần trung tính `×0,992`). Đã thử ép ràng buộc đơn điệu chỉ trên 3 biến giảm giá tương đối (`E14`): tỷ lệ đạt `DIR` tăng lên `94,4%` (`100,0%` trên 3 biến promo) và mức phạt WRMSSE giảm 3,3 lần so với ép cả 5 biến ở ablation thu nhỏ (`+0,0078` vs `+0,0256`), nhưng vẫn làm xấu WRMSSE (`0,6683 → 0,6761`) nên bị loại và giữ nguyên cảnh báo vận hành này.
- **Phản ứng chậm khi nhu cầu đổi đột ngột:** dự báo bám theo mức bán trung bình gần đây, thể hiện ở cả 5 ca waterfall.
- **Rủi ro vòng lặp phản hồi (*Feedback Loop*):** Nếu triển khai thực tế mà không tách biệt ngày `0` do hết hàng (*stockout*) khỏi ngày `0` do không có nhu cầu, mô hình có nguy cơ khuếch đại tình trạng thiếu hàng.
- **Hướng mở rộng nếu triển khai thực tế:** Nếu đưa mô hình ra hệ thống bán lẻ thực tế, cần theo dõi trôi phân bố (`PSI`/`KS-test`), đánh giá `Realized WRMSSE` sau mỗi chu kỳ 28 ngày và lọc các đợt đứt hàng (*stockout*) trước khi tái huấn luyện.
