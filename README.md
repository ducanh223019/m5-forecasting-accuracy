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

### 1.3 Hệ chỉ số Đánh giá (`1 Optimizing + 4 Satisficing` — Andrew Ng)

| Vai trò | Chỉ số | Công thức / Ngưỡng yêu cầu |
| :--- | :--- | :--- |
| **Optimizing (1)** | **Hierarchical WRMSSE (12 levels)** | Trung bình có trọng số doanh thu (chuẩn hóa mỗi cấp tổng $= 1/12$, tổng 12 cấp $= 1.0$) của $\text{RMSSE} = \sqrt{\frac{\frac{1}{h}\sum_{t=1}^{h}(y_t - \hat{y}_t)^2}{\frac{1}{n-1}\sum_{t=2}^{n}(y_{\text{train},t} - y_{\text{train},t-1})^2}}$ |
| **Satisficing #1** | Thời gian huấn luyện CV (5 folds) | `< 45 phút` (`<= 2700s`) trên cấu hình chuẩn |
| **Satisficing #2** | Bộ nhớ RAM đỉnh (`Peak RAM`) | Chuẩn Google Colab: `< 12 GB` (`<= 12288 MB`, `configs/base.yaml`); chạy **local** tùy chỉnh linh hoạt qua `configs/local.yaml` (vd: `<= 24 GB` / `24576 MB` cho máy 32 GB RAM), vẫn ép kiểu gọn `float32`/`int8..int32` |
| **Satisficing #3** | Độ trễ API suy luận (`p95 latency`) | `< 100 ms` cho mỗi yêu cầu `/predict` đơn chuỗi |
| **Satisficing #4** | Ràng buộc vật lý & Cold-start | Dự đoán không âm ($\hat{y} \ge 0$) và sai số ổn định trên SKU mới phát hành |

### 1.4 Benchmark Proxy (HLP / Heuristic Floor)
- **Tier-1 Non-ML Proxy:** `SeasonalNaiveBaseline` chu kỳ 7 ngày ($\hat{y}_{i, t+h} = y_{i, t+h-7}$ lặp theo tuần gần nhất, hoặc 28 ngày). Mọi mô hình ML (Tier-2 LightGBM Tweedie trở lên) bắt buộc phải vượt qua mốc này có ý nghĩa thống kê trên 5-fold CV.

---

## 2. Cấu Trúc Dự Án Chuẩn CCDS v2

```text
m5-forecasting-accuracy/
├── README.md                 # Tổng quan bài toán, kết quả chính & lệnh chạy tái lập
├── pyproject.toml            # Khai báo gói `m5_forecasting` & thư viện (uv / pip)
├── requirements.txt          # Danh sách thư viện chuẩn (`pip install -r requirements.txt`)
├── configs/                  # Cấu hình YAML (tham số chung, chia CV 5-fold, baseline)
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
    ├── train.py              # Baseline, huấn luyện mô hình & ghi log thí nghiệm
    ├── evaluate.py           # Tính WRMSSE 12 cấp, kiểm định thống kê & Error Analysis
    └── serve.py              # Demo sản phẩm (FastAPI / Gradio)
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
python -m m5_forecasting --stage train --config configs/local.yaml  # Chạy GĐ 3 trên máy local 32 GB RAM
```
> *Lưu ý điểm dừng hiện tại (**Hoàn tất GĐ 3 / Gate 3 PASS — `T04` của TV2**):* Hai entrypoint `prepare_dataset()` (`--stage data`) và `run_training()` (`--stage train`) đã được mở khóa hoàn toàn, chạy trọn `E00`, `E01` (5-fold CV) và 3 Sanity Checks (`reports/stage3_sanity_checks.json`, `reports/experiments.csv`). Entrypoint `run_evaluation()` (`--stage evaluate`) vẫn được khóa an toàn bằng `NotImplementedError` chờ GĐ 5 của TV3; tập kiểm thử `d_1914..d_1941` vẫn niêm phong tuyệt đối.

**4 chốt kỹ thuật bảo đảm tái lập sạch từ đầu (DAG):**
1. **1 lệnh điều phối DAG:** `m5_forecasting/__main__.py` gọi tuần tự `seed_everything(42)` → `dataset` → `train` → `evaluate` (tự động xuất biểu đồ vào `reports/figures/`).
2. **Khóa phiên bản (`==`):** `requirements.txt` pin chính xác 12 thư viện lõi (đã kiểm chứng trên Python `3.12.2`); `mlflow` và `gradio` tùy chọn sẽ khóa thêm khi cài ở GĐ 4/6.
3. **Tính tất định thuật toán:** `configs/baseline.yaml` khóa đủ 4 seed LightGBM + `deterministic: true` + `force_col_wise: true`; sắp xếp dữ liệu dùng `kind="mergesort"`; Optuna dùng `TPESampler(seed=42)`.
4. **Dấu vết môi trường & ngưỡng đối chiếu:** `get_reproducibility_metadata()` ghi nhận phiên bản Python/OS/CPU/thư viện; cùng CPU+OS khớp **bit-for-bit** (`0.0`), khác máy cho phép sai số dấu phẩy động `<= 1e-4` trên WRMSSE.

### Chạy dịch vụ API dự báo (Stage 6 Skeleton)
```bash
uvicorn m5_forecasting.serve:app --host 0.0.0.0 --port 8000
# Kiểm tra: GET http://127.0.0.1:8000/health | Swagger UI: http://127.0.0.1:8000/docs
```

---

## 4. Tiến Độ Hiện Tại & Bảng Tổng Kết Thí Nghiệm

> **Trạng thái hiện tại:** **Hoàn tất Giai đoạn 0–3 (`Gate 0–3 PASS` — `T01–T04`) & sẵn sàng Giai đoạn 4 (`T05`)** — đã hoàn tất Baseline Tầng 1 `E00` (`SeasonalNaive(7)`: Val WRMSSE **`1.1235 ± 0.1916`**, ref `s=28`: `1.0825 ± 0.2169`), Baseline Tầng 2 `E01` (`LightGBM Tweedie p=1.1`, 17 đặc trưng tĩnh + lịch + giá cơ bản, `n_estimators=200` qua `configs/local.yaml` để đạt ngưỡng `< 45 phút` trên toàn bộ 54,1–57,5 triệu dòng/fold: Val WRMSSE **`0.8496 ± 0.0657`**, thắng `E00` trên `5/5` folds, thời gian **`2.000,5 s` (`33,3 phút < 45 phút`)**, Peak RAM **`6.329,4 MB` (`~6,18 GB`)** với profile `configs/local.yaml` `<= 24 GB` và đồng thời đạt chuẩn Colab `< 12 GB`), **PASS 3/3 Sanity Checks** (`reports/stage3_sanity_checks.json`), lưu OOF + model từng fold trong `models/`, ghi `reports/experiments.csv`, và vượt qua toàn bộ kiểm thử tự động `ruff` + `pytest`. Tập `d_1914..d_1941` vẫn niêm phong tuyệt đối và `run_evaluation()` vẫn khóa chờ GĐ 5.

### Tóm tắt Phát hiện Chính Giai đoạn 2 (EDA & Leakage Audit — `d_1..d_1913`)
- **Thừa số 0 & Gián đoạn (SBC):** `68,20%` ô bằng `0` toàn tập (`59,70%` vùng đang bán), `skewness = 17,21`, **`91,08%`** chuỗi đang bán thuộc nhóm `Intermittent` (`72,83%`) + `Lumpy` (`18,25%`) $\rightarrow$ cơ sở trực tiếp chọn hàm mất mát **Tweedie/Poisson** và **WRMSSE 12 cấp**.
- **Số 0 cấu trúc:** `12.299.413` ô (`21,09%` toàn tập, `30,92%` tổng số ô `0`) nằm trước tuần `wm_yr_wk` có giá bán đầu tiên với **`0` giao dịch dương** $\rightarrow$ tách nhân quả bằng `StructuralZeroTransformer`.
- **Phân cấp, Lịch & SNAP:** Cộng tính 12 cấp (`42.840` chuỗi) có sai số `0.0`; cuối tuần tăng ~36–38%; ngày SNAP tăng mạnh theo bang (**`WI +21,78%`**, **`TX +11,49%`**, **`CA +7,98%`**); `FOODS` đổi giá tuần `1,65%` (gấp đôi `HOBBIES`/`HOUSEHOLD`).
- **Dịch chuyển phân bố & Lệch mùa vụ (`L3.3`):** Adversarial Validation (`d_1886..d_1913` vs `d_1830..d_1885`) đạt `ROC-AUC = 0,9962` (có `month`) và `0,8570` (bỏ `month`); **`22/28` ngày (`78,57%`)** của tập Test `d_1914..d_1941` rơi vào tháng 5 (ngoài cửa sổ Val tháng 12–4).

### Bảng Tổng Kết Thí Nghiệm (Experiment Results Summary Template)

| Exp ID | Giả thuyết & Thay đổi (chỉ 1 biến) | Mô hình | Val WRMSSE (mean ± std) | Train Time (s) | Peak RAM (MB) | Quyết định | Ghi chú |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `E00` | Sàn tối thiểu: lặp chu kỳ 7 ngày gần nhất | `SeasonalNaiveBaseline(7)` | **`1.1235 ± 0.1916`** | `9.8` | `1,537.1` | `baseline` | Tier-1 Non-ML Proxy (ref `s=28`: `1.0825 ± 0.2169`) |
| `E01` | Baseline ML đầu tiên (Tweedie p=1.1, lịch + giá cơ bản) | `LightGBM Tweedie (v1.1)` | **`0.8496 ± 0.0657`** | `2,000.5` | `6,329.4` | `keep` | Tier-2 End-to-End (`n_est=200` qua `configs/local.yaml`, `-24.38%` vs `E00`, thắng `5/5` folds, PASS 3/3 Sanity Checks) |
| `E02` | Lọc số 0 cấu trúc (SKU chưa mở bán) | `LightGBM Tweedie` | *TBD (Stage 4)* | *TBD* | *TBD* | *TBD* | Data-Centric |
| `E03` | Bổ sung `CausalLagRollingTransformer` ($\text{lag} \ge 28$) | `LightGBM Tweedie` | *TBD (Stage 4)* | *TBD* | *TBD* | *TBD* | Đòn bẩy #1 Tabular FE |
| `E04` | Bổ sung `InFoldTargetEncoder` (LOO in-fold) | `LightGBM Tweedie` | *TBD (Stage 4)* | *TBD* | *TBD* | *TBD* | Kiểm định chống `L1.2` |
| `E05..E10` | Tương tác giá/SNAP, đa dạng mô hình (CatBoost/XGBoost) & OOF Blend | `Ensemble` | *TBD (Stage 4)* | *TBD* | *TBD* | *TBD* | Chỉ chọn trên OOF CV |

---

## 5. Phân Công Vai Trò 3 Thành Viên (`TV1`, `TV2`, `TV3`)

Chi tiết ánh xạ theo Phiếu chấm điểm (`8.0` điểm nhóm + `2.0` điểm vấn đáp cá nhân, tổng quỹ nhóm tối đa `24.0`), nhật ký Task Log và ngân hàng câu hỏi bảo vệ xem tại [`docs/RUBRIC_AND_TEAM_PLAN.md`](docs/RUBRIC_AND_TEAM_PLAN.md).

| Thành viên | Vai trò chính | Module & Tài liệu phụ trách | Giai đoạn chủ trì |
| :--- | :--- | :--- | :--- |
| **TV1** — **Lê Nguyễn Đức Anh** (`2451060001`) | **Data Engineering, EDA & Anti-Leakage Lead** | `dataset.py`, `features.py`, `tests/test_data.py`, `notebooks/01-eda.ipynb`, `references/DATASHEET.md` | Stages 0, 2, 3 (`folds.csv`, kiểm toán 8 loại Leakage, Adversarial Validation) — **Hoàn tất `T02–T03` (Gate 2 PASS)** |
| **TV2** | **Modeling, Experimentation & Tuning Lead** | `train.py`, `configs/`, `tests/test_pipeline.py` | Stages 3, 4 (Baselines 2 tầng, LightGBM/CatBoost/XGBoost, Optuna, OOF Blending, Experiment Log) — **Hoàn tất `T04` (Gate 3 PASS)** |
| **TV3** | **Evaluation, XAI, Serving & Deployment Lead** | `evaluate.py`, `serve.py`, `tests/test_behavior.py`, `notebooks/02-error-analysis.ipynb`, `models/MODEL_CARD.md` | Stages 5, 6, 7 (WRMSSE 12 cấp, Error Analysis 100 mẫu, Ablation, kiểm định thống kê, SHAP, FastAPI/Gradio Demo) |
