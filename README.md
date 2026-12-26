# M5 Forecasting Accuracy — Thiết Kế Lại Theo Chuẩn CCDS v2 & Quy Trình Khoa Học 8 Giai Đoạn

Dự án dự báo nhu cầu bán lẻ phân cấp đa cấp độ (**M5 Walmart Hierarchical Retail Demand Forecasting**) được tái thiết kế hoàn toàn từ nguyên lý gốc (*first-principles*) theo cấu trúc **Cookiecutter Data Science v2 (CCDS v2)** và **Quy trình ML End-to-End 8 Giai đoạn (Cổng kiểm soát 0–5)**, bảo đảm chống rò rỉ dữ liệu 8 lớp (Kapoor & Narayanan, 2023), tái lập tất định và bám sát thang chấm đồ án ML.

> **Tài liệu liên quan:**
> - Kế hoạch kỹ thuật 8 giai đoạn & Cổng chất lượng 0–5: [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md)
> - Bảng quy đổi Phiếu chấm điểm, phân công 3 thành viên & chuẩn bị Vấn đáp: [`docs/RUBRIC_AND_TEAM_PLAN.md`](docs/RUBRIC_AND_TEAM_PLAN.md)
> - Hồ sơ dữ liệu (Gebru et al., 2021): [`references/DATASHEET.md`](references/DATASHEET.md)
> - Thẻ mô hình (Mitchell et al., 2019): [`models/MODEL_CARD.md`](models/MODEL_CARD.md)

---

## 1. Stage 0 — Project Charter (Tuyên Ngôn Bài Toán)

### 1.1 Mục tiêu & Tính cần thiết của Machine Learning
- **Mục tiêu:** Dự báo chính xác doanh số đơn vị hàng ngày trong chân trời **28 ngày tiếp theo** ($h = 28$, tương ứng `d_1914..d_1941`) cho **30.490 chuỗi thời gian cấp đáy** (`item_id × store_id`) và tổng cộng **42.840 chuỗi** trên toàn bộ **12 cấp độ phân cấp** của Walmart tại 3 bang (`CA`, `TX`, `WI`) và 10 cửa hàng.
- **Vì sao cần Machine Learning (Quality Gate 0):** Các chuỗi bán lẻ M5 có độ thưa cao (*zero-inflation / intermittent demand*), chịu tác động phi tuyến của lịch sự kiện (SuperBowl, Tết/lễ), chương trình trợ cấp **SNAP** theo từng bang, co giãn giá bán (`sell_price`) và hiệu ứng chéo giữa `cat_id`/`dept_id`/`store_id`. Các quy tắc `if-else` thủ công không thể mô hình hóa đồng thời tương tác đa chiều trên 30.490 SKU và liên kết phân cấp 12 tầng.

### 1.2 Đặc tả Toán học (`Input → Output`) & Ràng buộc Suy luận (`Inference-Time Constraints`)
- **Đầu vào ($X_{i,t}$):**
  - Định danh phân cấp: `id`, `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`.
  - Lịch đã biết trước tại thời điểm dự báo: `wday`, `month`, `year`, sự kiện (`event_name_*`, `event_type_*`), cờ trợ cấp `snap_CA`, `snap_TX`, `snap_WI`.
  - Giá bán niêm yết hợp lệ theo tuần (`sell_price` theo `(store_id, item_id, wm_yr_wk)`) và biến động giá nhân quả so với quá khứ.
  - Đặc trưng trễ nhân quả của chuỗi bán hàng lịch sử: $\text{lag} \ge 28$ (`28, 35, 42, 56`) và thống kê trượt dịch chuyển tối thiểu $28$ ngày (`roll_mean_{7,28}`, `roll_std_{7,28}`).
- **Đầu ra ($\hat{y}_{i, t+1:t+28}$):** Doanh số dự báo không âm ($\hat{y} \ge 0$) cho 28 ngày liên tiếp.
- **Ràng buộc tại thời điểm suy luận (*Anti-Leakage L2 & L3.1*):**
  - Tuyệt đối **không** sử dụng giá trị `sales` trong khoảng $[t-27, t+28]$ khi dự báo trực tiếp chân trời 28 ngày.
  - Trọng số đô-la doanh thu của WRMSSE **chỉ** được tính trên cửa sổ 28 ngày cuối của **tập huấn luyện** thuộc từng fold CV (`L2`).
  - Tập kiểm thử cuối cùng `d_1914..d_1941` bị khóa hoàn toàn trong suốt Giai đoạn 2–4 (`L1.1`), chỉ mở đúng **1 lần** ở Giai đoạn 5.

### 1.3 Hệ chỉ số Đánh giá (`1 Optimizing + 3 Satisficing` — Andrew Ng)

| Vai trò | Chỉ số | Công thức / Ngưỡng yêu cầu |
| :--- | :--- | :--- |
| **Optimizing (1)** | **Hierarchical WRMSSE (12 levels)** | Trung bình có trọng số doanh thu (chuẩn hóa mỗi cấp tổng $= 1/12$, tổng 12 cấp $= 1.0$) của $\text{RMSSE} = \sqrt{\frac{\frac{1}{h}\sum_{t=1}^{h}(y_t - \hat{y}_t)^2}{\frac{1}{n-1}\sum_{t=2}^{n}(y_{\text{train},t} - y_{\text{train},t-1})^2}}$ |
| **Satisficing #1** | Thời gian huấn luyện CV (5 folds) | `< 45 phút` (`<= 2700s`) trên cấu hình chuẩn |
| **Satisficing #2** | Bộ nhớ RAM đỉnh (`Peak RAM`) | Chuẩn Google Colab: `< 12 GB` (`<= 12288 MB`, `configs/base.yaml`); chạy **local** tùy chỉnh linh hoạt qua `configs/local.yaml` (vd: `<= 24 GB` / `24576 MB` cho máy 32 GB RAM), vẫn ép kiểu gọn `float32`/`int8..int32` |
| **Satisficing #3** | Ràng buộc vật lý & Cold-start | Dự đoán không âm ($\hat{y} \ge 0$), không `NaN/Inf` và sai số ổn định trên SKU mới phát hành |

### 1.4 Benchmark Proxy (HLP / Heuristic Floor)
- **Tier-1 Non-ML Proxy:** `SeasonalNaiveBaseline` chu kỳ 7 ngày ($\hat{y}_{i, t+h} = y_{i, t+h-7}$ lặp theo tuần gần nhất, hoặc 28 ngày). Mọi mô hình ML (Tier-2 LightGBM Tweedie trở lên) bắt buộc phải vượt qua mốc này có ý nghĩa thống kê trên 5-fold CV.

---

## 2. Cấu Trúc Dự Án Chuẩn CCDS v2

```text
m5-forecasting-accuracy/
├── README.md                 # Tổng quan bài toán, kết quả chính & lệnh chạy tái lập
├── pyproject.toml            # Khai báo gói `m5_forecasting` & thư viện (uv / pip)
├── requirements.txt          # Danh sách thư viện chuẩn (`pip install -r requirements.txt`)
├── configs/                  # Cấu hình YAML (base, cv_temporal, baseline, local, stage4)
├── data_raw/                 # Dữ liệu gốc M5 bất biến (chỉ đọc, cấm chỉnh sửa thủ công)
├── data/
│   ├── interim/              # Dữ liệu trung gian sau làm sạch & ép kiểu
│   └── processed/            # Tập đặc trưng & file `folds.csv` cố định
├── docs/                     # Kế hoạch 8 giai đoạn, đối chiếu Phiếu chấm điểm & phân công 3 SV
├── notebooks/                # `01-eda.ipynb` (khám phá) & `02-error-analysis.ipynb` (phân tích lỗi)
├── models/                   # Trọng số mô hình, dự đoán OOF & `MODEL_CARD.md`
├── references/               # `DATASHEET.md` (hồ sơ dữ liệu & kiểm toán 8 loại Leakage)
├── reports/figures/          # Biểu đồ sắc nét phục vụ báo cáo & slide thuyết trình
├── tests/                    # Kiểm thử dữ liệu, chống rò rỉ pipeline & hành vi mô hình (`pytest`)
└── m5_forecasting/           # Package Python chính (notebook & CLI cùng gọi lại)
    ├── __main__.py           # Chạy trọn chuỗi DAG 1 lệnh (`python -m m5_forecasting`)
    ├── config.py             # Đường dẫn, nạp YAML & `seed_everything(42)`
    ├── dataset.py            # Đọc dữ liệu, ép kiểu & sinh `folds.csv` theo thời gian
    ├── features.py           # Tạo đặc trưng nhân quả (lag >= 28, LOO target encoding)
    ├── train.py              # Baseline, huấn luyện mô hình & ghi log thí nghiệm (E00–E14)
    ├── stage5.py             # Chấm lại OOF, so sánh thống kê, phân tích lỗi, ablation, SHAP, CheckList
    ├── stage_c.py            # Tối ưu RAM streaming & 4 thí nghiệm 1-biến CV (E11–E14)
    ├── report_e08.py         # Sinh bảng/hình báo cáo E08 & tổng hợp rà soát 100/100 mẫu lỗi
    ├── final_test.py         # Khóa cấu hình & mở tập Test d_1914..d_1941 đúng 1 lần
    ├── evaluate.py           # Tính WRMSSE 12 cấp, kiểm định thống kê & Error Analysis
    └── demo.py               # Demo sản phẩm trực tiếp cục bộ (Gradio / Notebook)
```

---

## 3. Cài Đặt & Tái Lập (Setup & Reproducibility)

### Cách 1: Dùng `pip` & `requirements.txt` (Khuyến nghị — Chuẩn Rubric đồ án)
```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps --no-build-isolation
ruff check m5_forecasting tests
pytest -q
```

### Cách 2: Dùng `uv` (Tùy chọn — cài nhanh qua `pyproject.toml`)
```bash
uv sync
uv run ruff check m5_forecasting tests
uv run pytest -q
```

### Chạy trọn chuỗi DAG bằng 1 lệnh (Clean-Slate Reproducibility)
```bash
python -m m5_forecasting                   # Chạy trọn DAG: data -> train -> evaluate
python -m m5_forecasting --stage data      # Xác thực dữ liệu thô & khóa folds.csv (d_1..d_1913)
python -m m5_forecasting --stage train --config configs/local.yaml        # Chạy GĐ 3 (E00–E01) trên máy local
python -m m5_forecasting.train --mode stage4 --config configs/stage4.yaml # Chạy chuỗi vòng lặp 1-biến GĐ 4 (E02–E10)
```
> *Lưu ý trạng thái hiện tại (**Đã hoàn tất GĐ 0–6, mở Test 1 lần & hoàn tất kiểm chứng GĐ C `E11–E14` — `T01–T07`**):* Toàn bộ GĐ 3–4 (`E00–E10` trong `m5_forecasting/train.py`, lưu đủ OOF + model trong `models/` và `reports/experiments.csv`), GĐ 5–6 (`stage5.py`, `report_e08.py`, `final_test.py`, `demo.py`, `tests/test_behavior.py`) và vòng kiểm chứng 1-biến GĐ C (`stage_c.py`, `E11–E14` + tối ưu Peak RAM streaming chỉ trên 5-fold CV `d_1..d_1913`) đã được tích hợp sạch. Mô hình cuối được chốt là **`E08` (XGBoost Tweedie)**; tập Test `d_1914..d_1941` đã mở **duy nhất 1 lần** ngày 25/12/2026 (`WRMSSE = 0.6741`, khóa tại `reports/final_E08/`) và đã hoàn tất rà soát **100/100** mẫu lỗi. Entrypoint `evaluate.run_evaluation()` giữ nguyên trạng thái khóa tương thích ngược cho luồng `--stage evaluate` cũ (GĐ 5 chạy trực tiếp qua `python -m m5_forecasting.stage5`).

**4 chốt kỹ thuật bảo đảm tái lập sạch từ đầu (DAG):**
1. **1 lệnh điều phối DAG:** `m5_forecasting/__main__.py` gọi tuần tự `seed_everything(42)` → `dataset` → `train` → `evaluate` (tự động xuất biểu đồ vào `reports/figures/`).
2. **Khóa phiên bản (`==`):** `requirements.txt` pin chính xác 15 thư viện lõi (bao gồm `lightgbm==4.7.0`, `catboost==1.2.10`, `xgboost==3.5.0`, `optuna==5.1.0` trên Python `3.12`); `mlflow` và `gradio` tùy chọn sẽ khóa thêm ở GĐ 6.
3. **Tính tất định thuật toán:** `configs/baseline.yaml` khóa đủ 4 seed LightGBM + `deterministic: true` + `force_col_wise: true`; sắp xếp dữ liệu dùng `kind="mergesort"`; Optuna dùng `TPESampler(seed=42)`.
4. **Dấu vết môi trường & ngưỡng đối chiếu:** `get_reproducibility_metadata()` ghi nhận phiên bản Python/OS/CPU/thư viện; cùng CPU+OS khớp **bit-for-bit** (`0.0`), khác máy cho phép sai số dấu phẩy động `<= 1e-4` trên WRMSSE.

### Chạy Demo Sản Phẩm Trực Tiếp cục bộ (Stage 6 — Offline)
```bash
python -c "from m5_forecasting.demo import launch_demo; launch_demo()"
# Mở trình duyệt tại http://127.0.0.1:7860 (hoặc gọi trực tiếp predict_single_series() trong Notebook Demo)
```

---

## 4. Tiến Độ Hiện Tại & Bảng Tổng Kết Thí Nghiệm

> **Trạng thái hiện tại:** **Đã hoàn tất Giai đoạn 0–6 (`T01–T07`), mở tập Test 1 lần và hoàn tất vòng kiểm chứng cải tiến Giai đoạn C (`E11–E14`) trên 5-fold CV** — chuỗi thực nghiệm 1-biến **`E00..E10`** trên `folds.csv` cố định (`seed=42`, `configs/stage4.yaml`) giảm Val WRMSSE từ **`1.1235 ± 0.1916`** (`E00`) → **`0.8496 ± 0.0657`** (`E01`) → **`0.6968 ± 0.0689`** (`E05`) → **`0.6807 ± 0.0639`** (`E09`) → **`0.6683 ± 0.0619`** (**`E08` XGBoost CUDA**) → **`0.6650 ± 0.0395`** (`E10` OOF Blend + Category-Scale, vượt ngưỡng thời gian `2.966 s` đầu-cuối và chưa chứng minh vượt `E08`: `p = 0.51`, thua ở fold 4 `0.592` vs `0.550`). Dựa trên đánh giá GĐ 5 (`stage5.py`, `report_e08.py`), nhóm chốt **`E08`** làm mô hình cuối và mở tập Test `d_1914..d_1941` **duy nhất 1 lần** ngày 25/12/2026: **`E08 WRMSSE = 0.6741`** (Seasonal Naive `0.9128`, MA28 `1.1183`, khóa toàn vẹn tại `reports/final_E08/`). Đã hoàn tất rà soát **100/100** mẫu lỗi, tối ưu Peak RAM bằng `QuantileDMatrix` streaming (`−5.706,1 MB` / `−25,2%` OS peak ở Fold 0), và thử nghiệm 4 giả thuyết 1-biến **`E11–E14`** chỉ trên **5-fold CV `d_1..d_1913`** (cả 4 đều `discard` trên WRMSSE 12 cấp; tập Test tuyệt đối không mở lại; `E08` tiếp tục là mô hình đơn tốt nhất).

### Tóm tắt Phát hiện Chính Giai đoạn 2 (EDA & Leakage Audit — `d_1..d_1913`)
- **Thừa số 0 & Gián đoạn (SBC):** `68,20%` ô bằng `0` toàn tập (`59,70%` vùng đang bán), `skewness = 17,21`, **`91,08%`** chuỗi đang bán thuộc nhóm `Intermittent` (`72,83%`) + `Lumpy` (`18,25%`) $\rightarrow$ cơ sở trực tiếp chọn hàm mất mát **Tweedie/Poisson** và **WRMSSE 12 cấp**.
- **Số 0 cấu trúc:** `12.299.413` ô (`21,09%` toàn tập, `30,92%` tổng số ô `0`) nằm trước tuần `wm_yr_wk` có giá bán đầu tiên với **`0` giao dịch dương** $\rightarrow$ tách nhân quả bằng `StructuralZeroTransformer`.
- **Phân cấp, Lịch & SNAP:** Cộng tính 12 cấp (`42.840` chuỗi) có sai số `0.0`; cuối tuần tăng ~36–38%; ngày SNAP tăng mạnh theo bang (**`WI +21,78%`**, **`TX +11,49%`**, **`CA +7,98%`**); `FOODS` đổi giá tuần `1,65%` (gấp đôi `HOBBIES`/`HOUSEHOLD`).
- **Dịch chuyển phân bố & Lệch mùa vụ (`L3.3`):** Adversarial Validation (`d_1886..d_1913` vs `d_1830..d_1885`) đạt `ROC-AUC = 0,9962` (có `month`) và `0,8570` (bỏ `month`); **`22/28` ngày (`78,57%`)** của tập Test `d_1914..d_1941` rơi vào tháng 5 (ngoài cửa sổ Val tháng 12–4).

### Bảng Tổng Kết Thí Nghiệm (Experiment Results Summary — `reports/experiments.csv`)

| Exp ID | Giả thuyết & Thay đổi (chỉ 1 biến) | Mô hình | Val WRMSSE (mean ± std) | Train Time (s) | Peak RAM (MB) | Quyết định | Ghi chú |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `E00` | Sàn tối thiểu: lặp chu kỳ 7 ngày gần nhất | `SeasonalNaiveBaseline(7)` | `1.1235 ± 0.1916` | `9.8` | `1,537.1` | `baseline` | Tier-1 Non-ML Proxy (ref `s=28`: `1.0825 ± 0.2169`) |
| `E01` | Baseline ML đầu tiên (Tweedie `p=1.1`, 17 đặc trưng tĩnh + lịch + giá) | `LightGBM Tweedie (1.1)` | `0.8496 ± 0.0657` | `2,000.5` | `6,329.4` | `keep` | Tier-2 End-to-End (`-24.38%` vs `E00`, thắng `5/5` folds, PASS 3/3 Sanity Checks) |
| `E02` | Lọc số 0 cấu trúc (~12,3M dòng chưa mở bán/fold) | `LightGBM Tweedie (1.1)` | **`0.8435 ± 0.0620`** | `1,330.7` | `4,500.2` | **`keep`** | Data-Centric: `-0.0061` WRMSSE, nhanh hơn `33.5%`, giảm `28.9%` RAM |
| `E03` | Bổ sung 13 đặc trưng `CausalLagRolling` ($\text{lag} \ge 28$) | `LightGBM Tweedie (1.1)` | **`0.7014 ± 0.0671`** | `2,184.9` | `9,675.9` | **`keep`** | Đòn bẩy #1 lớn nhất: `-0.1421` (`-16.8%` vs `E02`), 30 đặc trưng |
| `E04` | Bổ sung 4 đặc trưng `InFoldTargetEncoder` (LOO nội fold) | `LightGBM Tweedie (1.1)` | `0.7855 ± 0.0581` | `1,635.1` | `10,120.2` | **`discard`** | `+0.0841`: trung bình tĩnh 5 năm gây nhìn trước nội fold & dừng sớm → loại |
| `E05` | Bổ sung 7 đặc trưng giá nhân quả, `SNAP × FOODS` & `days_to_next_event` | `LightGBM Tweedie (1.1)` | **`0.6968 ± 0.0689`** | `1,488.6` | `11,351.7` | **`keep`** | `-0.0046` vs `E03`, 37 đặc trưng (bỏ `E04`), đạt cả chuẩn Colab `< 12 GB` |
| `E06a` | Đổi hàm mất mát sang `Tweedie p=1.2` (cùng 37 đặc trưng) | `LightGBM Tweedie (1.2)` | `0.6981 ± 0.0714` | `1,484.6` | `11,761.4` | **`discard`** | `+0.0013` vs `E05` (`p=1.1`), lưu OOF cho `E10` |
| `E06b` | Đổi hàm mất mát sang `Poisson` (cùng 37 đặc trưng) | `LightGBM Poisson` | `0.7418 ± 0.0684` | `1,657.7` | `11,361.0` | **`discard`** | `+0.0450` vs `E05` (thiếu phân tán trên M5) → giữ `Tweedie p=1.1` |
| `E07` | Đổi họ mô hình sang `CatBoost` GPU (Oblivious Trees, `RMSE`, `depth=6`) | `CatBoost GPU` | `0.7736 ± 0.0840` | `845.7` | `11,918.6` | **`discard`** | `+0.0768` vs `E05` (dùng `RMSE` tránh bão hòa số học CUDA `Tweedie` trên 45M dòng; lưu OOF cho `E10`) |
| `E08` | Đổi họ mô hình sang `XGBoost` CUDA (`QuantileDMatrix`, `reg:tweedie p=1.1`, `depth=8`) | `XGBoost CUDA` | **`0.6683 ± 0.0619`** | `595.6` | `13,579.0` | **`keep`** | Đơn mô hình tốt nhất: `-0.0285` vs `E05`, `9.9 phút`, Fold 4 = `0.5502` |
| `E09` | Tinh chỉnh LightGBM bằng `Optuna TPESampler(seed=42)` (10 trials, `n_est=250`) | `LightGBM Tuned` | **`0.6807 ± 0.0639`** | `2,263.9` | `11,092.3` | **`keep`** | `-0.0161` vs `E05` (Trial 7: `lr=0.0771, leaves=90, mcs=58`), `< 12 GB` RAM |
| `E10` | OOF Blending (`Nested LOFO` sạch rò rỉ) + Category-Scale Reconciliation + Cold-Start Check | `OOF Ensemble` | **`0.6650 ± 0.0395`** | `106.9` | `1,675.0` | **`keep`** | `0.856 E08 + 0.144 E09` + Rec (`FOODS×1.035, HOBBIES×0.992, HOUSEHOLD×1.008`): `-0.0033` vs `E08`, `-21.7%` vs `E01`, Cold-Start `<= 0.91×` Naive (PASS `<= 1.25×`) |
| `E11` | GĐ C.1 — +3 tỷ số xu hướng nhân quả `lag>=28` (`trend_ratio_{7,14,28}_56`) trên nền `E08` | `XGBoost CUDA` | `0.6753 ± 0.0547` | `893.8` | `15,658.6` | **`discard`** | `+0.0070` vs `E08` (CI `[-0.0110, +0.0250]`, thắng `2/5`, cấp 12 `-0.0016`, OS peak `19,569.9 MB`); chỉ chạy CV `d_1..d_1913` |
| `E12` | GĐ C.2 — +5 cờ nghi hết hàng nhân quả `lag>=28` (`>=3` ngày 0) trên nền `E08` | `XGBoost CUDA` | `0.6740 ± 0.0665` | `961.9` | `16,576.0` | **`discard`** | `+0.0058` vs `E08` (CI `[-0.0093, +0.0208]`, thắng `2/5`, cấp 12 `-0.0025`, `FOODS` vẫn âm `10/10` cửa hàng, OS peak `20,681.1 MB`) |
| `E13` | GĐ C.3 — +5 tương tác `sự kiện × ngành hàng` nhân quả (`<=t-28`) trên nền `E08` | `XGBoost CUDA` | `0.6704 ± 0.0678` | `962.9` | `15,477.5` | **`discard`** | `+0.0021` vs `E08` (CI `[-0.0239, +0.0281]`, thắng `4/5` fold, MAE 13 sự kiện `0.0491->0.0444`, cấp 12 `-0.0014`, hurt Fold 1 `+0.0394`) |
| `E14` | GĐ C.4 — Ràng buộc đơn điệu `-1` chỉ trên 3 biến giảm giá tương đối (không ép `sell_price`) | `XGBoost CUDA` | `0.6761 ± 0.0695` | `814.4` | `14,282.0` | **`discard`** | `+0.0078` vs `E08` (CI `[-0.0105, +0.0261]`, `3.3×` nhỏ hơn ép 5 biến `+0.0256`; CheckList DIR `52.8%->94.4%` / `50.7%->100.0%`; giữ cảnh báo khuyến mãi) |

---

## 5. Phân Công Vai Trò 3 Thành Viên (`TV1`, `TV2`, `TV3`)

Chi tiết ánh xạ theo Phiếu chấm điểm (`8.0` điểm nhóm + `2.0` điểm vấn đáp cá nhân, tổng quỹ nhóm tối đa `24.0`), nhật ký Task Log và ngân hàng câu hỏi bảo vệ xem tại [`docs/RUBRIC_AND_TEAM_PLAN.md`](docs/RUBRIC_AND_TEAM_PLAN.md).

| Thành viên | Vai trò chính | Module & Tài liệu phụ trách | Giai đoạn chủ trì |
| :--- | :--- | :--- | :--- |
| **TV1** — **Lê Nguyễn Đức Anh** (`2451060001`) | **Data Engineering, EDA & Anti-Leakage Lead** | `dataset.py`, `features.py`, `tests/test_data.py`, `notebooks/01-eda.ipynb`, `references/DATASHEET.md` | Stages 0, 2, 3 (`folds.csv`, kiểm toán 8 loại Leakage, Adversarial Validation) — **Hoàn tất `T02–T03` (Gate 2 PASS)** |
| **TV2** — **Phạm Minh Thiện** (`2451062037`) | **Modeling, Experimentation & Tuning Lead** | `train.py`, `configs/`, `tests/test_pipeline.py` | Stages 3, 4 (Baselines 2 tầng, LightGBM/CatBoost/XGBoost, Optuna, OOF Blending, Experiment Log) — **Hoàn tất `T04–T05` (Gate 3–4 PASS)** |
| **TV3** — **Đinh Huy Hoàng** (`2451062018`) | **Evaluation, XAI & Demo Lead** | `evaluate.py`, `demo.py`, `tests/test_behavior.py`, `notebooks/02-error-analysis.ipynb`, `models/MODEL_CARD.md` | Stages 5, 6, 7 (WRMSSE 12 cấp, Error Analysis 100 mẫu, Ablation, kiểm định thống kê, SHAP, Demo trực tiếp Gradio/Notebook) |
