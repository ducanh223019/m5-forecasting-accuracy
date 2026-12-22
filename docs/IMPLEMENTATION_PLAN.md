# Kế Hoạch Triển Khai Khoa Học 8 Giai Đoạn — M5 Forecasting (Accuracy)

> **Tài liệu thiết kế chuẩn mực (Master Scientific Plan)** được xây dựng từ nguyên lý gốc (*first-principles*) cho bài toán **M5 Walmart Hierarchical Retail Demand Forecasting (Accuracy)** trên nền tảng kiến trúc **Cookiecutter Data Science v2 (CCDS v2)**, quy trình **8 Giai đoạn End-to-End (Giai đoạn 0–7)** kèm **6 Cổng Kiểm Soát Chất Lượng (Quality Gates 0–5)** nhằm bảo đảm tính khoa học, chống rò rỉ dữ liệu 8 lớp (Kapoor & Narayanan, 2023) và khả năng tái lập hoàn toàn.

---

## Tổng Quan Kiến Trúc Quy Trình (8 Giai Đoạn & Cổng Chất Lượng 0–5)

```mermaid
flowchart TD
    S0["Giai đoạn 0: Định hình bài toán M5 & Thiết kế WRMSSE + 4 Satisficing"] --> G0{"Cổng 0: Cần ML? Metric & Inference Constraints rõ?"}
    G0 -->|Chưa đạt| S0
    G0 -->|Đạt| S1["Giai đoạn 1: Khung CCDS v2, requirements.txt, YAML configs, seed=42"]
    S1 --> G1{"Cổng 1: 2-lệnh tái lập & ruff/pytest pass?"}
    G1 -->|Chưa đạt| S1
    G1 -->|Đạt| S2["Giai đoạn 2: EDA 5 câu hỏi & Kiểm toán 8 loại Leakage (L1.1–L3.3)"]
    S2 --> G2{"Cổng 2: Đọc >=50 dòng thô, Adversarial Val & DATASHEET.md?"}
    G2 -->|Chưa đạt| S2
    G2 -->|Đạt| S3["Giai đoạn 3: Khóa folds.csv (5-fold Expanding) & Baselines 2 tầng"]
    S3 --> G3{"Cổng 3: Pipeline sạch leakage & Pass 3 Sanity Checks?"}
    G3 -->|Chưa đạt| S2
    G3 -->|Đạt| S4["Giai đoạn 4: Vòng lặp Giả thuyết 1-biến (FE, Models, OOF Blend)"]
    S4 --> G4{"Cổng 4: Experiment Log minh bạch & OOF CV tăng ổn định?"}
    G4 -->|Chưa đạt| S4
    G4 -->|Đạt| S5["Giai đoạn 5: Error Analysis 100 mẫu, Ablation, CI/Stat Tests, SHAP & Test 1 lần"]
    S5 --> G5{"Cổng 5: Sạch L2/Shortcut & Test (d_1914..d_1941) khớp CV?"}
    G5 -->|Lỗi dữ liệu| S2
    G5 -->|Lỗi đặc trưng/mô hình| S4
    G5 -->|Đạt| S6["Giai đoạn 6: Kiểm thử 3 lớp, FastAPI + Gradio Demo & Monitoring"]
    S6 --> S7["Giai đoạn 7: Báo cáo 10 phần, REFORMS/Pineau, MODEL_CARD & Bảo vệ"]
    S6 -.->|"Phát hiện Data/Concept Drift"| S2
```

> **Trạng thái cổng giai đoạn hiện hành:** Đã hoàn tất nghiệm thu **Cổng 0–4 (`Gate 0–4 PASS`)** — bao gồm toàn bộ GĐ 2 của TV1 (`01-eda.ipynb`, `DATASHEET.md`, kiểm toán `L1.1–L3.3`, `data/processed/folds.csv`, `StructuralZeroTransformer`), GĐ 3 của **TV2** (`T04`: `E00` = `1.1235 ± 0.1916`, `E01` = `0.8496 ± 0.0657`, **PASS 3/3 Sanity Checks** tại `reports/stage3_sanity_checks.json`), và **GĐ 4 của TV2 (`T05`)**: chuỗi vòng lặp khoa học 1-biến **`E02..E10`** trên `folds.csv` cố định (`m5_forecasting/stage4.py`, `configs/stage4.yaml`), đạt đơn mô hình tốt nhất **`E08` XGBoost CUDA** (`0.6683 ± 0.0619`, `595.6 s`), **`E09` LightGBM Optuna** (`0.6807 ± 0.0639`, `2,263.9 s`, `< 12 GB` RAM), và ứng viên cuối **`E10` Nested LOFO OOF Blend (`0.856 XGB + 0.144 LGBM Tuned`) + Category-Scale Reconciliation** = **`0.6650 ± 0.0395`** (`-21.7%` so với `E01`, `-40.8%` so với `E00`, giảm `36.2%` độ lệch chuẩn giữa các fold, **PASS 100% Satisficing**). Tập kiểm thử cuối `d_1914..d_1941` vẫn niêm phong tuyệt đối và `run_evaluation()` tiếp tục khóa an toàn bằng `NotImplementedError` cho GĐ 5 của TV3.

---

## Giai đoạn 0: Định Hình Bài Toán & Thiết Kế Chỉ Số Đánh Giá (Problem Framing & Metric Design)

> **Tham chiếu:** *Google Rules of ML* (Rule #1, #2), Chip Huyen (*Designing ML Systems*, Ch. 1), Andrew Ng (`1 Optimizing + N-1 Satisficing`), Microsoft TDSP (*Project Charter*).

### 0.1 Kiểm tra tính cần thiết của Machine Learning (ML Necessity Check)
Bài toán M5 yêu cầu dự báo doanh số đơn vị theo ngày cho chân trời $h = 28$ ngày (`d_1914..d_1941`) trên **30.490 chuỗi thời gian cấp đáy** (`item_id × store_id`, tổng cộng **42.840 chuỗi** khi tổng hợp qua 12 cấp phân cấp thuộc 3 bang `CA`, `TX`, `WI` và 10 cửa hàng Walmart). Không thể dùng vài dòng luật `if-else` hay trung bình trượt đơn giản vì 4 nguyên nhân bản chất:
1. **Tính gián đoạn và thừa số 0 (*Intermittent Demand / Zero-Inflation*):** Phần lớn SKU cấp đáy có nhiều ngày bán bằng `0` (do nhu cầu thấp hoặc hết hàng — *stockout*), phân bố lệch phải mạnh không tuân theo chuẩn Gauss.
2. **Tương tác phi tuyến đa biến:** Doanh số phụ thuộc đồng thời vào giá bán tuần (`sell_price`, hiệu ứng co giãn giá và khuyến mãi tương đối), lịch sự kiện (`SuperBowl`, `Thanksgiving`, `Christmas`, `Ramadan`, ...), ngày trong tuần (`wday`) và chu kỳ trợ cấp thực phẩm **SNAP** riêng cho từng bang (`snap_CA`, `snap_TX`, `snap_WI`).
3. **Liên kết phân cấp 12 tầng (*Hierarchical Cross-Series Coupling*):** Xu hướng vĩ mô ở cấp cửa hàng/ngành hàng (`store_id`, `dept_id`, `cat_id`) giúp ổn định dự báo cho các SKU mới hoặc bán thưa (chia sẻ sức mạnh thống kê qua *Global Models*).
4. **Quy mô tổ hợp:** 30.490 chuỗi $\times$ 1.941 ngày $\approx 59$ triệu điểm dữ liệu chuỗi ngày — vượt xa khả năng bảo trì của luật thủ công.

### 0.2 Đặc tả Toán học (`Input → Output`) & Ràng buộc tại Thời điểm Suy luận (`Inference-Time Constraints`)
- **Đầu vào hợp lệ tại thời điểm dự báo $t_0$ ($X_{i, t}$):**
  - *Siêu dữ liệu tĩnh & phân cấp:* `id`, `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`.
  - *Lịch đã biết trước (Deterministic Future Known Covariates):* `date`, `wm_yr_wk`, `wday`, `month`, `year`, `event_name_1/2`, `event_type_1/2`, `snap_CA`, `snap_TX`, `snap_WI`.
  - *Giá niêm yết tuần (`sell_price`):* Ghép theo `(store_id, item_id, wm_yr_wk)` — chỉ dùng giá đã công bố và biến động giá so với lịch sử quá khứ (`price_momentum`, `price_rel_to_hist`), không dùng biến tương lai chưa niêm yết.
  - *Lịch sử bán hàng nhân quả (Causal Sales History):* Với bài toán dự báo trực tiếp (*direct multi-step forecasting*) cho toàn khối 28 ngày $[t_0+1, t_0+28]$ từ mốc cắt $t_0$, mọi đặc trưng trễ và thống kê trượt chỉ được phép dùng dữ liệu tại $t \le t_0$, tức là đối với bước dự báo xa nhất $h = 28$ (hoặc toàn bảng đặc trưng thống nhất không đệ quy), độ trễ bắt buộc thỏa mãn **`lag >= 28`** (`28, 35, 42, 56`) và cửa sổ trượt dịch chuyển tối thiểu `min_lag = 28` ngày (`sales.shift(28)`).
- **Đầu ra ($\hat{y}_{i, t_0+1 : t_0+28}$):** Ma trận dự báo doanh số đơn vị thực không âm ($\hat{y} \ge 0.0$) trên 30.490 chuỗi đáy, từ đó tổng hợp cộng tính lên đầy đủ 12 cấp phân cấp (42.840 chuỗi).
- **Ràng buộc suy luận (*Inference-Time Anti-Leakage*):**
  - Không dùng `sales` trong cửa sổ $[t_0-27, t_0+28]$ khi dự báo đồng loạt 28 ngày (loại bỏ rò rỉ `L3.1` & `L2`).
  - Không dùng giá trị `sales` hoặc `sell_price` thuộc kỳ Validation/Test để tính trọng số doanh thu WRMSSE (`L2`).

### 0.3 Hệ Chỉ Số Đánh Giá (`1 Optimizing + 4 Satisficing` — Andrew Ng)

| Vai trò | Tên chỉ số | Công thức / Định nghĩa chính xác | Ngưỡng chấp nhận |
| :--- | :--- | :--- | :--- |
| **Optimizing (1)** | **Hierarchical WRMSSE (12 levels)** | Tổng có trọng số doanh thu trên 12 cấp phân cấp (mỗi cấp chuẩn hóa tổng trọng số $= 1/12$, tổng toàn hệ thống $= 1.0$) của $\text{RMSSE}_j$ | **Càng nhỏ càng tốt** (so sánh mọi Exp `E00..En`) |
| **Satisficing #1** | **CV Runtime (5 folds)** | Tổng thời gian chạy huấn luyện + suy luận 5-fold CV chuẩn | **`< 45 phút` (`<= 2700 s`)** |
| **Satisficing #2** | **Peak RAM** | Mức tiêu thụ RAM đỉnh trong quá trình tạo đặc trưng & huấn luyện | **Chuẩn Google Colab: `< 12 GB` (`<= 12288 MB`, `configs/base.yaml`); chạy local ghi đè linh hoạt theo phần cứng máy qua `configs/local.yaml` (vd: `<= 24 GB` / `24576 MB` cho máy 32 GB RAM)** |
| **Satisficing #3** | **API p95 Latency** | Độ trễ phân vị thứ 95 cho endpoint `POST /predict` đơn chuỗi (28 ngày) | **`< 100 ms`** |
| **Satisficing #4** | **Physical & Cold-Start Bound** | $\min(\hat{y}) \ge 0.0$, không có `NaN/Inf`, sai số trên nhóm SKU mới phát hành không vượt quá 1.25× Seasonal Naive | **Pass 100% kiểm thử** |

Công thức **RMSSE** cho từng chuỗi $j$ (với $n$ ngày lịch sử huấn luyện và chân trời $h = 28$):
$$\text{RMSSE}_j = \sqrt{\frac{\frac{1}{h}\sum_{t=n+1}^{n+h}(y_{j,t} - \hat{y}_{j,t})^2}{\frac{1}{n-1}\sum_{t=2}^{n}(y_{j,t} - y_{j,t-1})^2}}, \qquad \text{WRMSSE} = \sum_{l=1}^{12} \sum_{j \in \mathcal{S}_l} w_{l,j} \cdot \text{RMSSE}_{l,j}, \quad \sum_{j \in \mathcal{S}_l} w_{l,j} = \frac{1}{12}$$
Trong đó trọng số $w_{l,j}$ được tính từ tổng doanh thu đô-la (`sales * sell_price`) trong **28 ngày cuối cùng của tập huấn luyện** thuộc fold đó (`compute_m5_hierarchy_weights`).

### 0.4 Benchmark Proxy (HLP / Heuristic Floor) & Project Charter
- **Proxy sàn tối thiểu (Tier-1 Non-ML):** `SeasonalNaiveBaseline(seasonality=7)` (lặp lại doanh số 7 ngày gần nhất) và biến thể `seasonality=28`. Mọi mô hình ML phức tạp hơn phải đánh bại sàn này trên cả 5 folds với bằng chứng thống kê rõ ràng.
- **Project Charter:** Được tóm tắt đầy đủ ngay tại `README.md` (Mục 1), liên kết trực tiếp tới cấu hình `configs/base.yaml`.

### 0.5 Cổng Kiểm Soát 0 (Quality Gate 0)
- [x] Đã chứng minh rõ lý do bài toán M5 đòi hỏi ML thay vì heuristic.
- [x] Đã khóa đặc tả `Input → Output`, ràng buộc `lag >= 28` và `Inference-Time Audit`.
- [x] Đã cài đặt toán học chính xác `1 Optimizing (WRMSSE 12 levels)` + `4 Satisficing Metrics` trong `configs/base.yaml` và `m5_forecasting/evaluate.py`.
- [x] Đã định nghĩa Proxy sàn (`SeasonalNaiveBaseline`) và Project Charter trong `README.md`.

---

## Giai đoạn 1: Kiến Trúc Dự Án CCDS v2 & Môi Trường Tái Lập (Scaffolding & Reproducibility)

> **Tham chiếu:** DrivenData CookieCutter Data Science v2, Astral `uv`, Pineau et al. (2021) Reproducibility Checklist.

### 1.1 Cấu trúc Gói & Nguyên tắc Tổ chức Mã nguồn
Dự án áp dụng **CCDS v2 dạng phẳng (`m5_forecasting/`)** cài đặt ở chế độ editable (`pip install -e .` / `uv sync`), tách bạch hoàn toàn:
- **Dữ liệu thô bất biến:** `data_raw/` (chỉ đọc, tuyệt đối không chỉnh sửa thủ công hay ghi đè; phân giải đường dẫn qua `resolve_raw_data_dir()`).
- **Dữ liệu trung gian & xử lý:** `data/interim/` (bảng ép kiểu `downcast_dtypes`), `data/processed/` (tập đặc trưng & `folds.csv` cố định).
- **Mã nguồn module hóa (`m5_forecasting/`):** `config.py`, `dataset.py`, `features.py`, `train.py`, `evaluate.py`, `serve.py`. Notebook (`notebooks/01-eda.ipynb`, `notebooks/02-error-analysis.ipynb`) chỉ gọi lại các hàm/lớp từ `m5_forecasting`, không viết lặp logic xử lý dữ liệu trong cell rời rạc.

### 1.2 Quản lý Môi trường, Cấu hình YAML & Tính Tất định
- **Quản lý thư viện (`requirements.txt` + `pyproject.toml`):** Sử dụng `requirements.txt` và `pyproject.toml` (Python `>=3.11`), hỗ trợ cài đặt chuẩn bằng `pip install -r requirements.txt` (đáp ứng tiêu chí chấm điểm Rubric) và tùy chọn `uv sync` cho cài đặt nhanh.
- **Cấu hình YAML tách biệt (`configs/`):**
  - `configs/base.yaml`: đường dẫn, `seed=42`, `horizon=28`, `num_hierarchy_levels=12`, ngưỡng 4 chỉ số Satisficing.
  - `configs/cv_temporal.yaml`: `n_splits=5`, `horizon=28`, `embargo_days=0`, `mode="expanding"`.
  - `configs/baseline.yaml`: cấu hình Tier-1 Seasonal Naive và Tier-2 LightGBM Tweedie (`objective="tweedie"`, `tweedie_variance_power=1.1`).
- **Tính tất định (`seed_everything(42)`):** Khóa `PYTHONHASHSEED`, `random`, `numpy`, và `torch` (nếu có) ngay đầu mọi pipeline.
- **Theo dõi thí nghiệm (`Experiment Tracking`):** Tự động ghi mỗi lần chạy vào `reports/experiments.csv` qua `ExperimentRecord` + `log_experiment()` (tùy chọn bật MLflow local SQLite `mlflow.db`, không cần server ngoài).

### 1.3 Hợp Đồng Tái Lập DAG 1 Lệnh (4 Chốt Kỹ Thuật Clean-Slate)
Để đảm bảo xóa toàn bộ đầu ra sinh tự động rồi chạy lại **đúng 1 lệnh** sẽ dựng lại y hệt kết quả báo cáo:
1. **Phân tách Tĩnh vs Sinh tự động (*Immutable vs Generated*):** Giữ nguyên `data_raw/`, mã nguồn `m5_forecasting/`, `configs/`, `docs/`, `references/DATASHEET.md`, `models/MODEL_CARD.md`. Khi kiểm chứng chạy sạch, chỉ xóa các artifacts sinh ra (`data/interim/*`, `data/processed/*`, `models/*.joblib`, `models/oof_*.npy`, `reports/experiments.csv`, `reports/figures/*.png`).
2. **1 lệnh điều phối DAG (`python -m m5_forecasting`):** Gọi `seed_everything(42)` $\rightarrow$ `dataset` $\rightarrow$ `train` $\rightarrow$ `evaluate` theo đúng thứ tự tô-pô (`--stage all|data|train|evaluate`), tự động xuất toàn bộ biểu đồ vào `reports/figures/` mà không phụ thuộc chạy tay notebook.
3. **Khóa thư viện & thuật toán:** `requirements.txt` pin phiên bản chính xác (`==`) cho 12 thư viện lõi; LightGBM bắt buộc `deterministic: true`, `force_col_wise: true` và khóa 4 seed (`random_state`, `data_random_seed`, `feature_fraction_seed`, `bagging_seed`); mọi phép sắp xếp dùng `kind="mergesort"`; Optuna dùng `TPESampler(seed=42)`.
4. **Chuẩn đối chiếu theo phần cứng & ghi dấu vết môi trường:** Trên **cùng CPU + OS**, kết quả khớp **100% bit-for-bit** (`max |diff| == 0.0`). Khi đổi OS/CPU hoặc GPU, cho phép sai số dấu phẩy động $\le 10^{-4}$ trên WRMSSE mà không đổi thứ hạng hay kết luận khoa học; mọi lần chạy ghi kèm `get_reproducibility_metadata()`.

### 1.4 Cổng Kiểm Soát 1 (Quality Gate 1 — Cổng Tái Lập 2 Lệnh)
- [x] Một thành viên/giảng viên clone repo về chạy đúng 2 bước (`uv sync` → `uv run pytest -q` hoặc `pip install -r requirements.txt && pip install -e . --no-deps && pytest -q`) đều vượt qua 100% kiểm thử tổng hợp, không lỗi đường dẫn tuyệt đối.
- [x] `ruff check m5_forecasting tests` đạt exit code `0`.

---

## Giai đoạn 2: Khám Phá Dữ Liệu (EDA) & Kiểm Toán 8 Loại Data Leakage

> **Tham chiếu:** Karpathy Step 1 (*"Become one with the data"*), Banachewicz & Massaron (*Adversarial Validation*), Kapoor & Narayanan (2023, *Patterns*, 8 loại Leakage), Gebru et al. (2021, *Datasheets for Datasets*).

### 2.1 Giao thức EDA 5 Câu Hỏi Thực Dụng (Thực thi trong `notebooks/01-eda.ipynb`)
1. **Kiểm tra mẫu thô trực tiếp ($\ge 50$ dòng):** In ít nhất 50 bản ghi từ `sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv` để kiểm tra định dạng ngày (`d_1..d_1941`), mã SKU, giá trị `NaN` ở `sell_price` (chỉ ra ngày sản phẩm chưa được mở bán) và ký tự đặc biệt trong `event_name_1/2`.
2. **Phân bố biến mục tiêu $Y$ (`sales`) & Độ thưa (Intermittency):**
   - Thống kê tỷ lệ ngày bán bằng `0` theo từng bang/ngành hàng (`FOODS`, `HOBBIES`, `HOUSEHOLD`).
   - Phân loại chuỗi theo chuẩn **Syntetos–Boylan (SBC)** dựa trên khoảng cách trung bình giữa các kỳ có nhu cầu ($ADI$) và bình phương hệ số biến thiên ($CV^2$): *Smooth, Intermittent, Erratic, Lumpy* — cơ sở chọn hàm mất mát **Tweedie / Poisson** thay vì MSE thuần túy.
3. **Cấu trúc phân cấp 12 tầng & Phụ thuộc thời gian:** Kiểm tra tính cộng tính từ 30.490 chuỗi đáy lên 42.840 chuỗi; trực quan hóa tính mùa vụ theo tuần (`wday`), tháng (`month`), đỉnh lễ hội và hiệu ứng ngày phát trợ cấp `snap_*`.
4. **Kiểm tra trùng lặp & Số 0 cấu trúc (*Structural Zeros — Unreleased SKUs*):**
   - Xác minh không có cặp `(item_id, store_id)` trùng lặp.
   - Tách bạch **số 0 cấu trúc** (các ngày trước tuần `wm_yr_wk` đầu tiên sản phẩm xuất hiện trong `sell_prices.csv`, khi sản phẩm *chưa lên kệ*) khỏi **số 0 nhu cầu thực** (đã có giá bán nhưng không có khách mua hoặc hết hàng). Không đưa giai đoạn chưa lên kệ vào tính trung bình sai lệch!
5. **Adversarial Validation (Kiểm tra Dịch chuyển Phân bố — Covariate Shift):**
   - Gán nhãn `0` cho các cửa sổ 28 ngày lịch sử gần nhất trước tập giữ chỗ (vd: `d_1830..d_1885`) và nhãn `1` cho cửa sổ validation cuối cùng của tập huấn luyện (`d_1886..d_1913`), loại bỏ `sales` và các cột định danh thô `d_num`.
   - Huấn luyện nhanh một LightGBM phân loại nhị phân để đo `ROC-AUC`:
     - Nếu `ROC-AUC ≈ 0.50`: phân bố giữa các cửa sổ thời gian ổn định.
     - Nếu `ROC-AUC > 0.70`: trích xuất `feature_importance` của mô hình đối kháng để xác định biến gây trôi phân bố (ví dụ: xu hướng tăng giá dài hạn hoặc chuỗi mới ra mắt cuối kỳ) và xử lý trước Giai đoạn 3.

### 2.2 Bảng Kiểm Toán 8 Loại Data Leakage — Kapoor & Narayanan (2023) Cho Riêng M5

| Mã | Loại Leakage | Nguy cơ cụ thể trong M5 Forecasting | Biện pháp phòng thủ bắt buộc trong Code |
| :---: | :--- | :--- | :--- |
| **`L1.1`** | Không có tập Test độc lập | Dùng `d_1914..d_1941` (hoặc `sales_train_evaluation.csv` phần cuối) để chỉnh siêu tham số, chọn đặc trưng hoặc chọn trọng số ensemble. | Khóa cứng `d_1914..d_1941` khỏi toàn bộ pipeline Giai đoạn 2–4; chỉ đánh giá trên 5 folds của `d_1..d_1913` (`folds.csv`). |
| **`L1.2`** | Tiền xử lý / Mã hóa mục tiêu trước khi chia | Tính `Target Encoding` (`item_id`, `store_id`), `StandardScaler`, hoặc điền khuyết toàn cục trên toàn bộ `d_1..d_1913` trước khi tách Train/Val từng fold. | Mọi phép biến đổi phụ thuộc dữ liệu đóng gói trong `sklearn.pipeline.Pipeline`; `InFoldTargetEncoder` dùng Leave-One-Out (LOO) trên Train fold và chỉ áp dụng thống kê đã `fit` lên Val/Test. |
| **`L1.3`** | Chọn đặc trưng trên toàn bộ tập dữ liệu | Tính tương quan, Mutual Information hoặc chọn top-K đặc trưng dựa trên `sales` của cả Train + Val rồi mới chạy CV. | Nếu áp dụng Feature Selection, bắt buộc đặt bên trong vòng lặp CV (`Pipeline`). |
| **`L1.4`** | Trùng lặp lọt cả Train & Val/Test | Tách các ngày hoặc các chuỗi trùng lặp không kiểm soát giữa Train và Val. | Kiểm tra duy nhất khóa `(id, d_num)` qua Pandera; tách strictly theo trục thời gian `d_num` trong `build_temporal_folds()`. |
| **`L2`** | Đặc trưng bất hợp pháp (Target Proxy / Future Aggregate) | **(Cực kỳ nguy hiểm ở M5):** Tính trọng số đô-la WRMSSE dựa trên `sales * sell_price` của kỳ Validation/Test; hoặc dùng `sell_price` trung bình toàn kỳ tương lai; hoặc tạo biến tổng hợp toàn cửa hàng tại cùng ngày $t$ làm đầu vào dự đoán. | `compute_m5_hierarchy_weights()` chỉ nhận dữ liệu 28 ngày cuối của **Train fold**; mọi đặc trưng chéo/giá phải hoàn toàn nhân quả tính đến thời điểm cắt $t_0$. |
| **`L3.1`** | Rò rỉ thời gian (Temporal Leakage) | Dùng `KFold(shuffle=True)` trộn lẫn các ngày; hoặc dùng `lag_1`, `lag_7`, `roll_mean_7` không dịch $\ge 28$ ngày khi dự báo đồng loạt 28 ngày tương lai. | Khóa `build_temporal_folds()` (Expanding Origin, `max(train_d) + embargo < min(val_d)`); `CausalLagRollingTransformer` ném `ValueError` nếu `min(lags) < 28`. |
| **`L3.2`** | Không độc lập theo nhóm (Group / Cross-Period Leakage) | Tạo đặc trưng cửa sổ trượt không `groupby("id")`, khiến doanh số cuối của chuỗi A tràn sang đầu chuỗi B; hoặc gộp chéo nhiều cửa sổ chồng lấn làm thổi phồng độ tin cậy CV. | Mọi phép `shift` / `rolling` bắt buộc `groupby("id")` trên bảng đã sắp xếp tăng dần theo `d_num`; 5 khối validation 28 ngày không giao nhau (*disjoint*). |
| **`L3.3`** | Thiên lệch lấy mẫu tập Test | Kỳ Test `d_1914..d_1941` rơi vào cuối tháng 4–5 (xuân/hè), nếu toàn bộ Val chỉ lấy dịp Giáng sinh/Black Friday sẽ lệch mùa vụ nghiêm trọng. | Đánh giá phân bố mùa vụ & sự kiện giữa 5 folds (`d_1774..d_1913`, gồm 140 ngày) và `d_1914..d_1941`; ghi rõ mọi giới hạn mùa vụ trong `references/DATASHEET.md`. |

### 2.3 Cổng Kiểm Soát 2 (Quality Gate 2)
- [x] Đã thực hiện EDA 5 câu hỏi trên `notebooks/01-eda.ipynb` (bao gồm kiểm tra $\ge 50$ dòng thô, phân tích zero-inflation/SBC, structural zeros, Adversarial Validation).
- [x] Đã hoàn tất điền đầy đủ minh chứng vào Bảng Kiểm toán 8 loại Leakage trong `references/DATASHEET.md`.

---

## Giai đoạn 3: Chiến Lược Validation Chuẩn & Baseline End-to-End

> **Tham chiếu:** Chris Deotte (*"Trust Your CV"*), Scikit-learn `Pipeline` & Common Pitfalls, Karpathy Recipe Step 2 (*3 Sanity Checks*).

### 3.1 Thiết kế `folds.csv` Cố Định (5-Fold Chronological Expanding Origin CV)
Toàn bộ các mô hình trong Giai đoạn 3–5 dùng chung duy nhất **1 file `data/processed/folds.csv`** do `build_temporal_folds()` sinh ra từ cấu hình `configs/cv_temporal.yaml`:
- **Phạm vi lịch sử mở:** `d_1 .. d_1913` (`sales_train_validation.csv`). Tập đánh giá cuối cùng `d_1914 .. d_1941` (`28 ngày`) bị niêm phong tuyệt đối.
- **5 khối validation 28 ngày liên tiếp, không chồng lấn (Expanding Origin):**
  - **Fold 0:** Train `d_1 .. d_1773` $\rightarrow$ Val `d_1774 .. d_1801` (28 ngày)
  - **Fold 1:** Train `d_1 .. d_1801` $\rightarrow$ Val `d_1802 .. d_1829` (28 ngày)
  - **Fold 2:** Train `d_1 .. d_1829` $\rightarrow$ Val `d_1830 .. d_1857` (28 ngày)
  - **Fold 3:** Train `d_1 .. d_1857` $\rightarrow$ Val `d_1858 .. d_1885` (28 ngày)
  - **Fold 4:** Train `d_1 .. d_1885` $\rightarrow$ Val `d_1886 .. d_1913` (28 ngày — gần sát Test nhất)
- **Ưu điểm khoa học:** Khớp 100% cấu trúc 28 ngày của tập Test; cho phép tính WRMSSE 12 cấp độc lập trên từng fold (`mean ± std` qua 5 folds) và kiểm tra tính ổn định theo mùa vụ mà không rò rỉ thời gian (`L3.1`).

### 3.2 Đóng gói Chống Rò rỉ bằng `sklearn.pipeline.Pipeline`
Mọi bước tạo đặc trưng có trạng thái đều kế thừa `BaseEstimator`, `TransformerMixin` trong `m5_forecasting/features.py` và đóng gói qua `build_feature_pipeline()`:
1. `CausalLagRollingTransformer`: Cưỡng chế `min(lags) >= 28`; chỉ dùng `sales.shift(min_lag)` theo từng `id`.
2. `InFoldTargetEncoder`: Hỗ trợ truyền `y` tách rời hoặc `target_col`; tính mã hóa **Leave-One-Out (LOO)** trong `fit_transform` trên Train fold để triệt tiêu rò rỉ tự thân, lưu thống kê toàn fold cho `.transform(Val/Serve)` (khi `target_col` không tồn tại ở lúc suy luận).
3. `PriceCalendarTransformer`: Biến đổi chu kỳ lượng giác (`wday_sin/cos`, `month_sin/cos`) và tỷ số giá nhân quả (`price_rel_to_hist`).

### 3.3 Hệ thống Baseline 2 Tầng & 3 Sanity Checks (Chuyển thể từ Karpathy Recipe)
- **Tầng 1 — Heuristic / Non-ML Proxy (`E00`):** `SeasonalNaiveBaseline(seasonality=7)` và `SeasonalNaiveBaseline(seasonality=28)` — chạy trực tiếp không cần huấn luyện tham số, thiết lập sàn WRMSSE tối thiểu.
- **Tầng 2 — Simple End-to-End ML Baseline (`E01`):** Mô hình toàn cục `LightGBM` (hàm mất mát `tweedie` với `tweedie_variance_power=1.1`, siêu tham số mặc định trong `configs/baseline.yaml`) hoặc `Ridge` chạy trọn vẹn đường ống `folds.csv` $\rightarrow$ `features.py` $\rightarrow$ `evaluate_m5_hierarchy()`.
- **3 Bài Kiểm Tra Chẩn Đoán (*Karpathy-adapted Sanity Checks*) trước khi sang Giai đoạn 4:**
  1. **Sanity Check #1 — Initial Loss & Metric Sanity:** Kiểm tra giá trị dự đoán khởi tạo trung bình khớp mức trung bình tập Train (không bị lệch bậc độ lớn do sai đơn vị/scale); WRMSSE của Baseline Tầng 1 hữu hạn, không `NaN/Inf`, và phân bố dự đoán có $\min(\hat{y}) \ge 0$.
  2. **Sanity Check #2 — Input-Independent (Zero-Input) Baseline:** Thay toàn bộ ma trận đặc trưng `X` bằng `0` (mô hình "mù đầu vào") và huấn luyện thử. Mô hình dùng đặc trưng thật bắt buộc phải đạt Val WRMSSE tốt hơn rõ rệt mô hình mù đầu vào — chứng minh tín hiệu học đến từ đặc trưng lịch/giá/trễ chứ không chỉ học trung bình hằng số.
  3. **Sanity Check #3 — Single-Subset Overfit Check:** Lấy một lát cắt nhỏ cố định (vd: 1 cửa hàng `CA_1` hoặc 100 SKU trong 90 ngày), tắt regularization (`min_child_samples=1`, `reg_alpha=0`, `reg_lambda=0`, `num_leaves=127`). Nếu mô hình không thể kéo Train RMSSE xuống sát `0` (giảm sâu lỗi huấn luyện), đường ống chắc chắn có lỗi ngầm về nhãn, căn chỉnh ngày hoặc mất thông tin đặc trưng.

### 3.4 Cổng Kiểm Soát 3 (Quality Gate 3)
- [x] File `data/processed/folds.csv` đã khóa cứng và vượt qua kiểm tra `test_data.py` + `test_pipeline.py` (không ghi đè, chống `L1.1`/`L3.1`/`L3.2`).
- [x] Đường ống End-to-End chạy thông cho cả Tầng 1 (`E00`: `1.1235 ± 0.1916`, `9.8 s`, `1,537.1 MB`) và Tầng 2 (`E01`: `0.8496 ± 0.0657`, `2,000.5 s <= 2,700 s`, `6,329.4 MB`), ghi log `reports/experiments.csv` và lưu OOF/model từng fold trong `models/`.
- [x] Pass cả 3 Sanity Checks (`reports/stage3_sanity_checks.json`: Check #1 ratio `1.0009` / `1.1108`, `min_pred >= 0`; Check #2 `E01 = 0.8496` vs Zero-Input `2.3536`, giảm `63.90%`, thắng `5/5` folds; Check #3 `CA_1` `100×90` Train RMSSE `1.2335 -> 0.0577`, giảm `95.32%`); tập Test `d_1914..d_1941` vẫn nguyên vẹn chưa đụng tới và `run_evaluation()` vẫn khóa.

---

## Giai đoạn 4: Vòng Lặp Cải Tiến Khoa Học Theo Giả Thuyết (Hypothesis-Driven Iteration)

> **Tham chiếu:** Andrew Ng (*Orthogonalization* & *Data-Centric AI*), Kaggle Tabular Playbook, quy tắc 1 biến/thí nghiệm.

### 4.1 Chẩn đoán Trực giao (Orthogonalization Diagnostics)
Sau mỗi thí nghiệm trên 5-fold CV, đối chiếu bộ 3 chỉ số **(Sàn Proxy HLP/Naive, Train WRMSSE, Val WRMSSE)** để chọn đúng hướng xử lý:

| Trạng thái chẩn đoán | Triệu chứng nhận biết | Đòn bẩy khắc phục đúng bệnh |
| :--- | :--- | :--- |
| **Avoidable Bias cao (Underfitting)** | `Train WRMSSE` còn cao, chưa bỏ xa Naive trên các SKU bán chạy | Mở rộng đặc trưng nhân quả (lags 28–365, tương tác giá × sự kiện/SNAP), tăng `num_leaves` / độ sâu cây, giảm regularization. |
| **Variance cao (Overfitting)** | `Train WRMSSE` rất thấp nhưng `Val WRMSSE >> Train WRMSSE` | Tăng `min_child_samples`, `colsample_bytree`, `subsample`, làm mịn `InFoldTargetEncoder(smoothing=...)`, loại đặc trưng nhiễu, dùng Early Stopping + Ensembling. |
| **Temporal Shift / Drift** | Tốt ở Fold 0–2, xấu đột biến ở Fold 4 (sát `d_1913`) | Kiểm tra feature importance của Adversarial Validation, chuẩn hóa giá tương đối (`price_rel_to_hist`) thay vì dùng giá tuyệt đối bị lạm phát, cân trọng số thời gian gần (*recency weighting*). |

### 4.2 Ba Đòn Bẩy Chính cho M5 Tabular / Time-Series
1. **Đòn bẩy #1 — Feature Engineering Nhân quả & Data-Centric Cleaning (Tác động lớn nhất):**
   - Loại bỏ/đánh dấu **số 0 cấu trúc** (*unreleased SKUs* trước khi có `sell_price` hợp lệ).
   - Mở rộng thống kê trượt nhân quả nhiều tỷ lệ (`roll_mean/std/max` trên các cửa sổ `7, 14, 28, 56` sau `shift(28)`), độ dài chuỗi số 0 liên tiếp gần nhất (*days since last sale* tại mốc $t_0$), tỷ lệ ngày bán được hàng.
   - Tương tác giá & lịch: độ lệch giá so với trung bình lịch sử SKU (`sell_price / roll_mean_price`), chỉ báo giảm giá (*promo proxy*), tương tác `snap_{state} × cat_id` (SNAP tác động mạnh nhất lên `FOODS`), và khoảng cách đến/từ sự kiện lớn.
   - **Out-of-Fold Target Encoding (`InFoldTargetEncoder`)** theo `(item_id, store_id)`, `(dept_id, store_id, wday)`, `(item_id, event_name_1)` bên trong từng fold.
2. **Đòn bẩy #2 — Đa dạng Họ Mô hình (*Model Diversity*):**
   - **LightGBM (`tweedie` & `poisson`)**: Tốc độ cao, khớp bản chất dữ liệu đếm lệch phải.
   - **CatBoost (`RMSE` / `Tweedie`)**: Xử lý mượt các biến phân loại tương tác cao (`item_id`, `dept_id`, `event_name_1`) với Ordered Target Statistics chống rò rỉ nội sinh.
   - **XGBoost (`count:poisson` / `reg:tweedie`)**: Đa dạng cấu trúc tách nhánh depth-wise so với leaf-wise của LightGBM.
   - **Mô hình tuyến tính/khác bản chất (`Ridge` trên biến đổi `log1p(y)` hoặc `MLP` nhẹ)**: Tạo độ lệch sai số trực giao để tăng hiệu quả blending.
   - Tinh chỉnh siêu tham số có cơ sở bằng **Optuna** trên Val WRMSSE (giữ ngân sách thử nghiệm vừa phải trong giới hạn `< 45 phút` CV).
3. **Đòn bẩy #3 — Hậu xử lý & OOF Ensembling khớp Metric WRMSSE:**
   - **OOF Blending / Hill-Climbing / Non-Negative Least Squares (NNLS):** Tìm trọng số kết hợp các họ mô hình hoàn toàn trên dự đoán Out-of-Fold (5 folds).
   - **Cắt cận không âm (`np.clip(pred, 0.0, None)`)** và cân nhắc **Bottom-Up vs MinT Hierarchical Reconciliation** (kiểm chứng trên OOF xem có cải thiện cấp tổng 1–11 của WRMSSE không).

### 4.3 Kỷ luật Nhật ký Thí nghiệm (`Experiment Log` — `E00..En`)
**Nguyên tắc tuyệt đối:** Mỗi thí nghiệm chỉ thay đổi **01 biến duy nhất** (một nhóm đặc trưng, một họ mô hình, một hàm mất mát hoặc một tập siêu tham số), giữ cố định `folds.csv` và `seed=42`, ghi nhận đủ cả thử nghiệm thất bại (*discard*).

| Exp ID | Giả thuyết & Thay đổi (01 biến duy nhất) | Mô hình | Val WRMSSE (mean ± std) | Time (s) | Peak RAM (MB) | Quyết định | Ghi chú |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `E00` | Proxy tối thiểu: lặp chu kỳ 7 ngày gần nhất | `SeasonalNaiveBaseline(7)` | `1.1235 ± 0.1916` | `9.8` | `1,537.1` | `baseline` | Sàn Non-ML (ref `s=28`: `1.0825 ± 0.2169`) |
| `E01` | Baseline ML đầu tiên (Tweedie `p=1.1`, 17 đặc trưng tĩnh + lịch + giá) | `LightGBM Tweedie` | `0.8496 ± 0.0657` | `2,000.5` | `6,329.4` | `keep` | Tier-2 End-to-End (`n_est=200`, thắng `5/5` folds, PASS 3/3 Sanity Checks) |
| `E02` | Lọc số 0 cấu trúc (~12,3M dòng chưa mở bán/fold, `L1.2`/`L2` sạch) | `LightGBM Tweedie` | **`0.8435 ± 0.0620`** | `1,330.7` | `4,500.2` | **`keep`** | Data-Centric: `-0.0061` WRMSSE, giảm `33.5%` thời gian & `28.9%` RAM |
| `E03` | Thêm 13 đặc trưng `CausalLagRolling` (`lag >= 28`, `L3.1`/`L3.2` sạch) | `LightGBM Tweedie` | **`0.7014 ± 0.0671`** | `2,184.9` | `9,675.9` | **`keep`** | Đòn bẩy #1 lớn nhất: `-0.1421` (`-16.8%` vs `E02`), 30 đặc trưng, Fold 4 = `0.5778` |
| `E04` | Thêm 4 đặc trưng `InFoldTargetEncoder` LOO nội fold (`L1.2` sạch) | `LightGBM Tweedie` | `0.7855 ± 0.0581` | `1,635.1` | `10,120.2` | **`discard`** | `+0.0841`: trung bình tĩnh 5 năm gây nhìn trước nội fold & dừng sớm `[91,67,110,91,93]` → loại bỏ |
| `E05` | Thêm 7 đặc trưng giá nhân quả, `SNAP × FOODS` & `days_to_next_event` (không gồm `E04`) | `LightGBM Tweedie` | **`0.6968 ± 0.0689`** | `1,488.6` | `11,351.7` | **`keep`** | `-0.0046` vs `E03`, 37 đặc trưng gọn nhẹ (`< 12 GB` cả chuẩn Colab) |
| `E06a` | Thử nghiệm hàm mất mát `Tweedie p=1.2` (cùng 37 đặc trưng `E05`) | `LightGBM Tweedie(1.2)` | `0.6981 ± 0.0714` | `1,484.6` | `11,761.4` | **`discard`** | `+0.0013` vs `E05` (`p=1.1`); giữ OOF phục vụ đa dạng hàm mất mát cho `E10` |
| `E06b` | Thử nghiệm hàm mất mát `Poisson` (cùng 37 đặc trưng `E05`) | `LightGBM Poisson` | `0.7418 ± 0.0684` | `1,657.7` | `11,361.0` | **`discard`** | `+0.0450` vs `E05` (giả định `Var=μ` thiếu phân tán trên M5) → giữ `Tweedie p=1.1` |
| `E07` | Đổi họ mô hình sang `CatBoost` GPU (Oblivious Trees, `RMSE`, `depth=6`) | `CatBoost` | `0.7736 ± 0.0840` | `845.7` | `11,918.6` | **`discard`** | `+0.0768` vs `E05` (ghi nhận: CatBoost 1.2.10 CUDA `Tweedie` bão hòa số học trên 45M dòng → dùng `RMSE` hội tụ ổn định, giữ OOF cho `E10`) |
| `E08` | Đổi họ mô hình sang `XGBoost` CUDA (`QuantileDMatrix`, `reg:tweedie p=1.1`, `depth=8`) | `XGBoost` | **`0.6683 ± 0.0619`** | `595.6` | `13,579.0` | **`keep`** | Đơn mô hình tốt nhất: `-0.0285` vs `E05`, nhanh gấp `2.5×`, Fold 4 = `0.5502` |
| `E09` | Tinh chỉnh siêu tham số LightGBM bằng `Optuna TPESampler(seed=42)` (10 trials, `n_est=250`) | `LightGBM Tuned` | **`0.6807 ± 0.0639`** | `2,263.9` | `11,092.3` | **`keep`** | `-0.0161` vs `E05` LGBM (Trial 7: `lr=0.0771, leaves=90, mcs=58, reg_l2=3.67`), Fold 4 = `0.5563` |
| `E10` | OOF Blending (`Nested LOFO` sạch rò rỉ) + Kiểm định Category-Scale Reconciliation | `OOF Ensemble` | **`0.6650 ± 0.0395`** | `106.9` | `1,675.0` | **`keep`** | Trọng số đồng thuận `0.856 E08 + 0.144 E09`; strict LOFO Rec (`FOODS×1.035, HOBBIES×0.992, HOUSEHOLD×1.008`) giảm `0.6696→0.6650` (`-0.0033` vs `E08`, giảm `36.2%` std), Cold-Start `<= 0.91×` Naive (PASS) |

> [!CAUTION]
> **Quy tắc sắt về tập Test (`d_1914..d_1941`):** Tuyệt đối **KHÔNG** đọc, suy luận, kiểm tra WRMSSE hay điều chỉnh bất kỳ quyết định nào dựa trên `d_1914..d_1941` trong suốt Giai đoạn 4.

### 4.4 Cổng Kiểm Soát 4 (Quality Gate 4)
- [x] Nhật ký `reports/experiments.csv` ghi nhận đầy đủ cả thí nghiệm `keep` (`E01, E02, E03, E05, E08, E09, E10`) và `discard` (`E04, E06a, E06b, E07`) kèm `E00` baseline trên cùng `folds.csv` cố định và `seed=42`.
- [x] Mọi ứng viên (`E00..E10`) đều lưu mảng dự đoán OOF sạch rò rỉ `(5, 30490, 28)` + metadata JSON + trọng số mô hình từng fold tại `models/` (và lịch sử `e09_optuna_study.json`).
- [x] Mô hình ứng viên cuối cùng (`E10` Strict Nested LOFO OOF Ensemble + Reconciliation = `0.6650 ± 0.0395`, đơn mô hình tốt nhất `E08` = `0.6683 ± 0.0619`, `E09` = `0.6807 ± 0.0639`) vượt qua toàn bộ ngưỡng Satisficing (`<= 2700 s`, `<= 24576 MB` local — riêng `E02..E07, E09, E10` đạt cả `< 12288 MB` Colab, `min_pred >= 0.0`, `all_preds_finite=True`, Cold-Start `<= 0.87×` SKU mới / `<= 0.91×` chưa thấy trong Train vs `SeasonalNaive`, PASS `<= 1.25×`), thắng `E01` trên cả `5/5` folds (`std` giảm từ `0.0657` xuống `0.0395`). *(Lưu ý cho TV3 ở GĐ 5 Ablation: Category-Scale Reconciliation cải thiện mạnh Folds 1–3 nhưng làm tăng sai số Fold 0/4 so với Pure Bottom-Up `0.5496` ở Fold 4 — cần kiểm định giữ/bỏ hệ số nhân ngành hàng trước khi mở Test tháng 5.)*

---

## Giai đoạn 5: Đánh Giá Chuyên Sâu, Phân Tích Lỗi & Kiểm Chứng Khoa Học

> **Tham chiếu:** Andrew Ng (*ML Yearning*, Ch. 14–15), Lipton & Steinhardt (2018), Raschka (2018), Ribeiro et al. (2020, CheckList), Lundberg & Lee (2017, SHAP).

### 5.1 Phân tích lỗi định lượng trên 100 mẫu (Error Analysis — `notebooks/02-error-analysis.ipynb`)
Sử dụng `generate_error_analysis_template(error_df, n_samples=100, seed=42)` lấy mẫu tất định **100 điểm/chuỗi sai số RMSSE cao nhất** trên tập Validation OOF (kết hợp lấy mẫu phân tầng theo đóng góp trọng số WRMSSE để ưu tiên các lỗi tác động mạnh đến chỉ số mục tiêu) và phân loại theo **5 nhóm nguyên nhân gốc đặc thù của M5**:

| Mã nguyên nhân gốc | Tên nhóm lỗi (Taxonomy) | Dấu hiệu nhận biết thực tế trong M5 | Hướng cải thiện kỹ thuật tương ứng |
| :--- | :--- | :--- | :--- |
| `stockout_zero_inflation` | **Đứt hàng / Thừa số 0** | Chuỗi đang bán đều bỗng về `0` dài ngày nhưng mô hình dự đoán dương kéo dài | Bổ sung đặc trưng *days since last sale*, tỷ lệ ngày 0 trong 28–56 ngày gần nhất |
| `promo_price_spike` | **Đột biến giảm giá / Khuyến mãi** | `sell_price` giảm mạnh bất thường kéo doanh số tăng vọt vượt dự báo | Đặc trưng `price_drop_pct`, tương tác giảm giá theo `dept_id` |
| `holiday_event_shift` | **Dịch chuyển ngày lễ / SNAP** | Dự báo lệch pha 1–3 ngày quanh `SuperBowl`, `Easter`, `Christmas` hoặc ngày phát `SNAP` | Đặc trưng dẫn trước/sau sự kiện (`days_to_event`, `days_after_event`) |
| `cold_start_new_item` | **SKU mới phát hành (Cold-Start)** | Chuỗi có lịch sử bán ngắn (`< 56` ngày), thiếu lag dài | Rút gọn trọng số lệ thuộc lag 56, dựa nhiều hơn vào `InFoldTargetEncoder` cấp `(dept_id, store_id)` |
| `outlier_bulk_order` | **Đơn mua sỉ / Ngoại lai đột biến** | Một vài ngày bán gấp 10–50× bình thường không kèm sự kiện/giảm giá | Kiểm tra winsorizing/clipping mục tiêu huấn luyện trên Train fold hoặc dùng Tweedie power phù hợp |

### 5.2 Thí nghiệm Loại trừ (Ablation Study — Lipton & Steinhardt, 2018)
Lấy mô hình tốt nhất (`Full System`), giữ nguyên `folds.csv` và `seed=42`, tắt lần lượt **01 thành phần** để đo đóng góp thực sự $\Delta \text{WRMSSE}$:
- `Full System` (Ensemble + Causal Lags + OOF TE + Price/SNAP + Structural Zero filter)
- `(-) Bỏ OOF Blending (chỉ giữ LightGBM tốt nhất)` $\rightarrow \Delta \text{WRMSSE}$
- `(-) Bỏ InFoldTargetEncoder (LOO)` $\rightarrow \Delta \text{WRMSSE}$
- `(-) Bỏ Price & SNAP Interaction Features` $\rightarrow \Delta \text{WRMSSE}$
- `(-) Bỏ Lọc số 0 cấu trúc (Structural Zeros)` $\rightarrow \Delta \text{WRMSSE}$
- Thành phần nào có $|\Delta \text{WRMSSE}|$ không đáng kể so với chi phí RAM/thời gian sẽ được cắt bỏ để đơn giản hóa hệ thống.

### 5.3 Kiểm định Thống kê & Độ tin cậy (Raschka, 2018)
Báo cáo không bao giờ chỉ nêu một con số điểm đơn lẻ mà bắt buộc kèm:
- **Phân tán qua 5 folds:** `WRMSSE mean ± std` và `RMSSE` phân tách theo từng cấp trong **12 cấp độ phân cấp** (`level_wrmsse`).
- **Bootstrap 95% Confidence Interval:** Dùng `bootstrap_confidence_interval(scores_a, scores_b, n_boot=1000)` tính khoảng tin cậy 95% cho hiệu số WRMSSE/RMSSE giữa Mô hình đề xuất và Baseline.
- **Kiểm định giả thuyết ghép cặp (*Paired Statistical Tests*):**
  - `paired_wilcoxon_or_ttest(scores_a, scores_b, method="wilcoxon")` trên phân bố sai số theo chuỗi/fold để kiểm tra $p\text{-value} < 0.05$.
  - Kiểm định **Diebold–Mariano** cho sai số dự báo chuỗi thời gian phụ thuộc tuần tự (khi đánh giá trên chuỗi sai số liên tiếp).
  - `alpaydin_5x2cv_f_test(diff_matrix)` khi so sánh hai thuật toán trên lát cắt con kiểm soát chặt phụ thuộc tập huấn luyện.

### 5.4 Kiểm thử Hành vi (CheckList) & Giải thích Mô hình (SHAP)
- **CheckList Behavioral Testing (Ribeiro et al., 2020):**
  - **MFT (Minimum Functionality):** Chuỗi hằng `0` lịch sử và không sự kiện cho dự báo sát `0` ($\ge 0$); chuỗi tuần hoàn 7 ngày rõ rệt đạt độ khớp cao hơn dự đoán hằng `0`.
  - **INV (Invariance):** Đảo thứ tự dòng/cửa hàng đầu vào bảo toàn chính xác từng dự báo tương ứng theo khóa `(store_id, item_id, d_num)`.
  - **DIR (Directional Expectation):** Khi tăng lịch sử doanh số đầu vào (hoặc giảm giá mạnh trong nhóm nhạy giá), dự báo kỳ vọng dịch chuyển tăng đơn điệu (không đảo chiều nghịch lý).
- **Gỡ lỗi bằng SHAP (`Summary Plot` & `Waterfall Plot`):**
  - Kiểm tra **Top-20 đặc trưng SHAP toàn cục**: xác nhận các biến đứng đầu là hợp lý về mặt nghiệp vụ (`lag_28`, `roll_mean_28`, `wday`, `sell_price`, `te_sales`) — nếu xuất hiện một biến phụ lạ chiếm tỷ trọng áp đảo bất thường, dừng ngay để điều tra rò rỉ `L2` hoặc *Shortcut Learning*.
  - Vẽ **SHAP Waterfall** cho 4–6 mẫu sai số điển hình từ bảng Error Analysis để giải thích nguyên nhân cục bộ.

### 5.5 Mở Tập Test Đúng Một Lần Duy Nhất (`d_1914..d_1941`)
Chỉ sau khi chốt toàn bộ pipeline, siêu tham số và trọng số ensemble trên OOF CV:
- Huấn luyện lại trên toàn bộ lịch sử `d_1..d_1913` (hoặc ensemble các mô hình fold với cấu hình đã khóa).
- Đánh giá **duy nhất 1 lần** trên `sales_train_evaluation.csv` (`d_1914..d_1941`), ghi nhận WRMSSE 12 cấp cuối cùng, Bootstrap 95% CI và 4 Satisficing Metrics để đưa vào báo cáo & `MODEL_CARD.md`.

### 5.6 Cổng Kiểm Soát 5 (Quality Gate 5)
- [ ] Kết quả Test (`d_1914..d_1941`) nhất quán với Val CV 5-fold (không sụp đổ hiệu năng).
- [ ] Hoàn tất bảng Error Analysis 100 mẫu, bảng Ablation Study, kiểm định thống kê ($p$-value + Bootstrap CI) và biểu đồ SHAP sạch rò rỉ `L2`.

---

## Giai đoạn 6: Đóng Gói, Kiểm Thử 3 Lớp, Triển Khai & Giám Sát

> **Tham chiếu:** Made With ML (3-layer testing), FastAPI + Pydantic, Gradio/Streamlit, CRISP-ML(Q) Phase 6 & Chip Huyen (*Monitoring & Drift*).

### 6.1 Bộ Kiểm Thử Tự Động 3 Lớp (`tests/` — chạy với `pytest`)
1. **Lớp 1 — `tests/test_data.py` (Pandera Data Contracts):** Kiểm tra schema `calendar`, `sales_long`, `sell_prices`, `folds` (`sales >= 0`, `sell_price > 0`, `wday in 1..7`, `snap_* in {0,1}`, `split in {"train", "val"}`, không có `NaN/Inf` bất hợp lệ).
2. **Lớp 2 — `tests/test_pipeline.py` (Determinism & Anti-Leakage):** Kiểm tra `seed_everything(42)` tái lập y hệt, `resolve_raw_data_dir()`, tính bất biến nhân quả của `build_temporal_folds()` (`max(train_d) + embargo < min(val_d)`), `CausalLagRollingTransformer` từ chối `lag < 28`, `InFoldTargetEncoder` chạy LOO chuẩn trong `fit_transform` và phục vụ sạch khi thiếu cột `sales`, và các entrypoint bị khóa trước Gate.
3. **Lớp 3 — `tests/test_behavior.py` (CheckList & Serving Contract):** Kiểm tra toán học `compute_rmsse`, `compute_wrmsse`, tổng hợp 12 cấp `evaluate_m5_hierarchy`, kiểm định thống kê, bộ test hành vi MFT/INV/DIR, và kiểm tra hợp đồng API `GET /health` + `POST /predict` (`latency_ms < 100 ms`, từ chối input sai qua HTTP 422).

### 6.2 Triển Khai Gọn Nhẹ (Serialization, REST API & Demo Trực Quan)
- **Lưu trữ mô hình:** Xuất LightGBM/Sklearn Pipeline bằng `joblib` (hoặc ONNX nếu cần tối ưu CPU thuần), dùng **chính xác cùng 1 `Pipeline` (`m5_forecasting/features.py`)** ở cả lúc huấn luyện và lúc phục vụ để triệt tiêu *Training-Serving Skew*.
- **Backend REST API (`m5_forecasting/serve.py`):** `FastAPI` + `Pydantic` (`ForecastRequest` kiểm tra `start_date` chuẩn ISO, `horizon` trong `[1, 28]`, `recent_sales >= 0` và hữu hạn, `sell_price > 0`; `ForecastResponse` bảo đảm `predictions >= 0.0` và trả `latency_ms`; tài liệu tự động tại `/docs`).
- **Frontend Demo trực quan (`launch_demo`):** Giao diện **Gradio / Streamlit** cho phép chọn `store_id`, `item_id`, `start_date`, xem biểu đồ chuỗi lịch sử + 28 ngày dự báo + giải thích yếu tố đóng góp và bảng so sánh WRMSSE.
- **Chạy cục bộ gọn nhẹ (Local `.venv`):** Khởi chạy trực tiếp `uvicorn m5_forecasting.serve:app --host 127.0.0.1 --port 8000` và giao diện Gradio/Streamlit ngay trong môi trường `.venv` chuẩn từ `requirements.txt`, phù hợp buổi bảo vệ đồ án mà không cần hạ tầng Docker phức tạp.

### 6.3 Kế Hoạch Giám Sát Hậu Triển Khai (2-Tier Monitoring & Drift Plan)
- **Tầng 1 — Giám sát Vận hành (*Operational Monitoring*):**
  - Theo dõi độ trễ `p50 / p95` (cảnh báo nếu `p95 >= 100 ms`), tỷ lệ mã lỗi HTTP `4xx` (input sai định dạng) và `5xx` (lỗi suy luận/hệ thống), tỷ lệ bản ghi có `sell_price` bị thiếu hoặc SKU mới (cold-start rate).
- **Tầng 2 — Giám sát Thống kê (*Statistical & Concept Drift*):**
  - **Covariate Shift $P(X)$:** Tính **PSI (Population Stability Index)** và **KS-test** hàng tuần trên phân phối `sell_price`, tỷ lệ ngày khuyến mãi và mức doanh số lịch sử 28 ngày gần nhất (cảnh báo mức vàng khi `PSI > 0.10`, mức đỏ khi `PSI > 0.25` hoặc `KS p < 0.01`).
  - **Concept Drift $P(Y|X)$:** Khi có số liệu bán thực tế 28 ngày sau quay về (*realized ground truth*), tính **Realized WRMSSE** theo cửa hàng/ngành hàng.
  - **Kiểm soát Feedback Loop:** Mô hình dự báo doanh số dùng để đặt hàng; nếu tồn kho thực tế bị thiếu do dự báo thấp gây *stockout*, doanh số thực tế ghi nhận bị ghìm về `0`, làm mô hình vòng sau càng dự báo thấp hơn (*downward spiral*). Biện pháp khắc phục: gắn cờ các chuỗi có chuỗi `0` bất thường sau đợt bán cao (`stockout flag`) và loại/hiệu chỉnh trước khi huấn luyện lại.
- **Ngưỡng Kích hoạt Huấn luyện lại & Rollback:**
  - *Retraining Trigger:* Thực hiện tái huấn luyện tự động theo chu kỳ 28 ngày (hoặc đột xuất khi `PSI > 0.25` hoặc Realized WRMSSE tăng $> 15\%$ so với Baseline CV).
  - *Rollback Trigger:* Lập tức quay về phiên bản checkpoint ổn định trước đó (hoặc fallback về `SeasonalNaiveBaseline(7)`) nếu tỷ lệ lỗi HTTP `5xx > 1%`, `p95 > 150 ms` liên tục trong 5 phút, hoặc mô hình mới không vượt qua bộ kiểm thử CheckList & Satisficing trên dữ liệu mới nhất.

---

## Giai đoạn 7: Báo Cáo Khoa Học, Model Card & Trình Bày Đồ Án

> **Tham chiếu:** REFORMS (2024, *Science Advances*, 32 câu hỏi/8 nhóm), Pineau et al. (2021, *ML Reproducibility Checklist*), Mitchell et al. (2019, *Model Cards*).

### 7.1 Dàn ý Báo cáo Khoa học 10 Phần
1. **Tiêu đề & Tóm tắt (Abstract ~200 từ):** Bối cảnh bán lẻ phân cấp M5 $\rightarrow$ Thách thức zero-inflation & rò rỉ thời gian $\rightarrow$ Hệ thống dự báo nhân quả 8 giai đoạn $\rightarrow$ Kết quả định lượng WRMSSE 12 cấp trên tập Test độc lập.
2. **Đặt vấn đề (Introduction):** Lý do chọn đề tài, đặc tả `Input → Output`, 3 đóng góp chính (Anti-Leakage 8 lớp, Khung CCDS v2 tái lập, Phân tích lỗi & XAI định lượng).
3. **Tổng quan nghiên cứu (Related Work):** So sánh phương pháp thống kê cổ điển (ETS/ARIMA/Croston cho intermittent demand), GBDT toàn cục (LightGBM/CatBoost với Tweedie loss), và phương pháp đối chiếu phân cấp (Bottom-Up, MinT).
4. **Dữ liệu & Kiểm toán rò rỉ (Dataset & Leakage Audit):** Quy mô 30.490/42.840 chuỗi, phân tích SBC/zero-inflation, Adversarial Validation, và Bảng kiểm toán 8 loại Leakage (`DATASHEET.md`).
5. **Phương pháp luận (Methodology):** Phân tách Tầng 1 Seasonal Naive, Tầng 2 LightGBM Tweedie, kiến trúc `Pipeline` đặc trưng nhân quả (`lag >= 28`), mô hình đa dạng & blending, phần cứng & thời gian chạy.
6. **Thiết lập thực nghiệm & Kết quả chính:** Hệ chỉ số `WRMSSE + 4 Satisficing`, bảng kết quả `mean ± std` trên 5-fold Expanding CV, Bootstrap 95% CI, kiểm định thống kê (Wilcoxon / Diebold-Mariano / 5×2cv F-test) và kết quả Test mở 1 lần (`d_1914..d_1941`).
7. **Nghiên cứu loại trừ (Ablation Study):** Bảng định lượng đóng góp từng khối (Structural Zero filter, Causal Lags, InFold TE, Price/SNAP, Ensemble).
8. **Phân tích lỗi & Giải thích mô hình (Error Analysis & XAI):** Thống kê 100 mẫu lỗi theo 5 nguyên nhân gốc M5, các ca điển hình định tính, SHAP Summary & Waterfall chứng minh không có Shortcut/Leakage `L2`.
9. **Hạn chế, Công bằng phân nhóm & Giám sát (`MODEL_CARD.md`):** Phân tích hiệu năng rã nhóm (*disaggregated metrics*) theo 3 bang, 3 ngành hàng, 4 lớp SBC và kế hoạch Monitoring & Drift.
10. **Kết luận, Hướng cải tiến & Minh chứng Tái lập:** 2–3 hướng nâng cấp rút từ Error Analysis, bảng lệnh tái lập từng bước (`uv` & `pip`) và liên kết Demo FastAPI/Gradio.

### 7.2 Bảng Đối Chiếu Chuẩn REFORMS (2024) & Pineau et al. (2021)

| Chuẩn kiểm định | Nhóm yêu cầu cốt lõi | Minh chứng cụ thể trong dự án M5 |
| :--- | :--- | :--- |
| **REFORMS (2024)** *(8 nhóm / 32 câu hỏi)* | Study Design, Computational Reproducibility, Data Quality, Data Preprocessing, Modeling, Data Leakage, Metrics & Uncertainty, Generalizability | Tuân thủ `configs/*.yaml`, `pyproject.toml`, `requirements.txt`, `seed_everything(42)`, `DATASHEET.md`, kiểm toán `L1.1–L3.3`, `folds.csv` bất biến, `mean ± std` + Bootstrap CI + kiểm định thống kê, `MODEL_CARD.md`. |
| **Pineau et al. (2021)** *(ML Reproducibility Checklist)* | Mô hình & Thuật toán, Dữ liệu, Mã nguồn, Thí nghiệm, Báo cáo kết quả | Công bố công thức WRMSSE & Tweedie loss, mô tả 5 file CSV thô, mã nguồn tách gói `m5_forecasting/` + `tests/`, ghi rõ siêu tham số & không gian tìm kiếm, báo cáo đủ phân tán & độ phức tạp tính toán. |

### 7.3 Bàn giao Cuối Giai đoạn 7
- Hoàn thiện `models/MODEL_CARD.md` theo chuẩn Mitchell et al. (2019).
- Hoàn thiện Slide thuyết trình, kịch bản Live Demo mượt mà (FastAPI `/docs` + Gradio/Streamlit) và luyện tập phản biện Vấn đáp cá nhân theo [`docs/RUBRIC_AND_TEAM_PLAN.md`](RUBRIC_AND_TEAM_PLAN.md).
