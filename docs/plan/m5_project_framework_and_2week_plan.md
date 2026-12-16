# Khung Dự Án & Kế Hoạch Triển Khai 2 Tuần (14 Ngày) — Kaggle M5 Forecasting – Accuracy (Nhóm 3 Thành Viên)

> **Tóm tắt điều hành (2 câu cốt lõi):** Trên môi trường **Google Colab (`~12.7 GB` RAM gói Free / `25–53 GB` Pro, Linux, `2 vCPU` Free + `GPU T4 15 GB`)**, phương án tối ưu nhất là **PA 3 (huấn luyện phân mảnh 10 cửa hàng theo vòng lặp với Polars `>=1.0` + LightGBM `4.x` `num_threads=-1` + Google Drive Per-Store Checkpoint)** kết hợp **Hybrid Ablation Cross-Store Pooling trên ngành `HOBBIES`**, giúp giữ đỉnh RAM ở mức **`1.5–2.3 GB`/vòng** (rủi ro OOM `0%` ngay cả trên Colab Free `12.7 GB`), bảo toàn **100% 30,490 chuỗi đáy / 42,840 chuỗi 12 tầng WRMSSE** và **100% lịch sử 5.4 năm (`d_1..d_1941`)** cho Fold 3 cùng mùa 52 tuần. Toàn bộ kế hoạch 14 ngày chia đều chính xác cho 3 thành viên (**TV1 `33.3%` / TV2 `33.3%` / TV3 `33.3%`** — `39.0h` mỗi người trên 3 nhánh riêng `feat/tv1-data-fe`, `feat/tv2-modeling`, `feat/tv3-eval-qa` kéo về `main`) chạy qua **3 phiên Colab song song** (mỗi người `3–4` cửa hàng, wall-clock ước lượng **`~11–14h` tổng 14 ngày**, đối chiếu tham chiếu `12C` `12.16h` / `5.22h`) và đã được kiểm định chéo qua 2 vòng (`Wave 1` + `Wave 2` + `XREF-C01..C04`).

> [!IMPORTANT]
> **Trạng thái hiện tại — CHỈ LÊN KẾ HOẠCH (Planning-Only):** Tuyệt đối chưa tạo thư mục mã nguồn (`m5-forecasting-accuracy/`), chưa tải CSV và chưa viết mã nguồn ML thực thi (chỉ khóa kiến trúc, cấu hình, ADRs, plan và Smoke CI ở Day 0). Biên bản phân bổ subagent & đối chiếu 18 điểm kiểm định chéo xem chi tiết tại [m5_subagent_cross_verification_audit.md](../audit/m5_subagent_cross_verification_audit.md).

---

## Phần 1: Cấu Hình Google Colab, 6 Quy Tắc API/Hiệu Năng Đã Chuẩn Hóa & Phán Quyết PA 2 vs PA 3

### 1.1. Kiểm kê môi trường Google Colab (Free vs Pro) & Bootstrap Đầu Phiên

| Thành phần | Thông số Google Colab (Free vs Pro) | Hệ quả kiến trúc bắt buộc |
| :--- | :--- | :--- |
| **Hệ điều hành & Lưu trữ** | Linux (Ubuntu), ổ cục bộ `/content/` (`~70–100 GB` trống nhưng **xóa sau `~90 phút` idle / tối đa `12h`**) + Google Drive mount (`/content/drive/MyDrive/m5-forecasting-accuracy/`) | Lưu raw/checkpoint/outputs bền vững trên **Google Drive**, nhưng đầu phiên phải **`cp` sang `/content/work_cache/`** để đọc ghi nhanh (tránh đọc Parquet qua Drive FUSE chậm `5–10x`). Toàn bộ script dùng `pathlib.Path`. |
| **RAM hệ thống** | **Colab Free: `~12.7 GB`** (`~10.5–11.2 GB` khả dụng thực tế — chật hơn cả laptop 16 GB!) \| **Colab Pro High-RAM: `25–53 GB`** | Mục tiêu đỉnh RSS an toàn: **`<= 6.5–7.5 GB`** (PA 3 chỉ dùng **`1.5–2.3 GB`/cửa hàng**, dư `>8 GB` RAM trên Colab Free). |
| **CPU & GPU** | **Colab Free: `2 vCPU`** (`4–8 vCPU` trên Pro High-RAM / `4 vCPU` trên Kaggle); GPU Free **`NVIDIA T4 (15–16 GB VRAM)`** *(quota Free `~3–5h/ngày`)* | LightGBM mặc định trên Colab chạy CPU (`2 vCPU` chậm hơn `12C` ~`2.5–3.5x`) $\to$ bù bằng **3 phiên Colab song song (TV1/TV2/TV3)** & `num_threads=-1`. Dùng **GPU `T4 15 GB`** cho `M4b XGBoost Hist Tweedie` (`device='cuda'`). |
| **Stack Python trên Colab (`[FACT]` + đóng tại `UNV-05`)** | Python `3.11+`; cài sẵn `pandas` (`2.x`), `lightgbm` (`4.x`), `xgboost`, `scikit-learn`, `scipy`, `statsmodels`, `pyarrow`, `matplotlib`, `seaborn`, `pytest`, `kaggle`, `psutil`; `polars` (`>=1.0`) & `shap` kiểm tra/cài đầu phiên | Chạy bootstrap `!pip install -q "polars>=1.0" shap` ở cell đầu tiên (nếu thiếu/cũ) và xuất phiên bản thực tế vào **`outputs/colab_env_snapshot.json`**. Ghim quy chuẩn tương thích vào `requirements_colab.txt`. |
| **Gói CẤM dùng trong lõi** | `catboost`, `fastparquet`, `statsforecast`, `numba`, `optuna` | Không phụ thuộc các gói ngoài stack; dùng `statsmodels` cho ETS L1–L5 macro diagnostic. |

### 1.2. 6 Phát hiện phá vỡ API & Hiệu năng — ĐÃ FIX CHO GOOGLE COLAB (`[MEASURED]` / `[FACT]`)

1. **Polars `.unpivot()` tương thích kép Colab (`>=1.0`) & Local (`2.x`) (`[FACT]`):** `polars` đã đánh dấu `.melt()` lỗi thời từ bản `1.0` và xóa hẳn ở bản `2.2.0` (`hasattr(pl.DataFrame, 'melt') == False`). Toàn bộ notebook Colab bootstrap `"polars>=1.0"` và bắt buộc dùng **`.unpivot()`** để chạy sạch trên mọi phiên bản Colab.
2. **Cấm tuyệt đối `pl.Categorical` nạp vào `lightgbm 4.x` (`[MEASURED]` / `[FACT]`):** Truyền cột `pl.Categorical` vào `lgb.Dataset` gây lỗi C++ fatal abort không thể bắt bằng `try/except`: `[LightGBM] [Fatal] Unsupported Arrow type: dictionary` (`exit code 1`, đánh sập kernel Colab ngay lập tức). **Giải pháp khóa cứng:** Mã hóa toàn bộ biến phân loại (`item_id`, `dept_id`, `cat_id`, `event_name_1`, v.v.) sang **`pl.Int16` / `pl.Int8`** cố định trong `category_maps.json` và khai báo `categorical_feature=CAT_COLS`. *(Tham chiếu `[MEASURED]` trên stack `4.x`: Arrow ingest `1.07s` / `1M x 39`, đỉnh `+131 MB` vs `+240 MB` ở Pandas).*
3. **`lightgbm 4.x` trên Colab bắt buộc `callbacks=[...]` (`[FACT]`):** Colab cài sẵn `lightgbm 4.x` đã xóa `early_stopping_rounds`, `verbose_eval`, `evals_result` khỏi `lgb.train()`. Luôn truyền qua `callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100), lgb.record_evaluation(evals_result)]`.
4. **Tự động `num_threads=-1`, đo RAM Linux (`psutil`/`VmHWM`) & Bù tốc độ `2 vCPU` bằng 3-Colab Sharding + GPU `T4 15 GB`:**
   - **Thay thế hoàn toàn** cấu hình cố định số luồng Windows và bộ đo RAM Win32: chuyển sang **`num_threads: -1`** (`os.cpu_count()` — tự nhận `2 vCPU` trên Colab Free, `4–8 vCPU` trên Pro, `4 vCPU` trên Kaggle) và theo dõi đỉnh RAM Linux bằng **`psutil.Process().memory_info().rss`** đọc kèm `VmHWM` từ `/proc/self/status`.
   - Vì `lightgbm` CPU trên Colab Free `2 vCPU` chậm hơn `12C` local (`~2.5–3.5x`, đo chính xác tại `UNV-05`), nhóm bù đắp bằng **chạy song song 3 phiên Colab của TV1/TV2/TV3** (mỗi người train `3–4` cửa hàng rồi ghi thẳng checkpoint về Google Drive chung) và tận dụng **`GPU T4 15 GB VRAM`** cho `M4b XGBoost Hist Tweedie` (`device='cuda'`). Lưu ý: Polars FE nhanh gấp `10–15x` Pandas (`0.26s` cho `41` cột vs `2.25s` cho `14` cột `[MEASURED]`), `two_round=True` vô tác dụng với DataFrame in-memory, và `item_id` (`3,049 > 255`) vẫn chiếm `uint16` (`2 B/dòng`).
5. **Giữ `boost_from_average: true` trên `lightgbm 4.x` (`[MEASURED]` / `[FACT]`):** Cơ chế tự khởi tạo `init_raw = log(mean(y))` áp dụng chung cho toàn dòng `lightgbm 4.x` trên Colab (lỗi `2.x` năm 2020 không còn). Kiểm chứng thực nghiệm trên `lightgbm 4.7.0` cho thấy `boost_from_average=True` hội tụ chỉ sau **`25` cây** vs **`57` cây (`2.28x` nhanh hơn)** trên chuỗi Intermittent (`0.5364` vs `0.5382` WRMSSE). **Khóa `boost_from_average: true`** và kiểm chứng lại trên Colab Ngày 1 qua `test_lgbm_api_compat.py`.
6. **Tương thích kép `pandas 2.x` (Colab) & `pandas 3.x` (Local) + Chống mất phiên Colab (`[FACT]`):** Dù Colab mặc định chạy `pandas 2.x` (chưa bật CoW mặc định như `3.1.1`), toàn bộ code Pandas phụ trợ (`<=100k` dòng) vẫn viết chuẩn CoW: dùng `.loc[mask, col] = ...`, cấm `.drop(..., inplace=True)` (`Pandas4Warning`), và **luôn truyền tường minh `groupby(..., observed=True)`** để chạy sạch `0` cảnh báo trên cả Colab lẫn Local. Đồng thời bắt buộc **Per-Store Drive Checkpoint + Local `/content/work_cache/`** để chống mất dữ liệu khi Colab ngắt phiên `90p`/`12h`.

### 1.3. Tính toán RAM theo byte & Ma trận quyết định PA 2 vs PA 3 vs Hybrid (Trên Colab Free `12.7 GB`)

- **Kích thước bảng dữ liệu (`[FACT]` / `[CALC]` / `[UNV-02]`):** `sales_train_evaluation.csv` (`30,490 x 1,941`) khi xoay dọc = **`59,181,090` dòng**; sau khi cắt ngày trước mở bán (`wm_yr_wk >= release`) còn **`~47,735,397` dòng** (`-19.34%`, `[UNV-02]`), tương đương **`~4.77M` dòng/cửa hàng** (`4.55M–4.95M`).
- **Độ rộng schema 40–42 cột:** `~135 B/dòng` trong Polars (`140.0 B/dòng` `[MEASURED]` trên `1.001M x 41`); trong `lgb.Dataset` đã bin (`max_bin=100`, `item_id` `2 B` + `F<=255` `1 B` + state `20 B`) $\approx$ **`60 B/dòng`**.

| Tiêu chí so sánh | **PA 2: Global Cắt Gọn (`d_1000..d_1941`)** | **PA 3: Phân Mảnh 10 Cửa Hàng (`d_1..d_1941`)** | **Hybrid Đề Xuất (PA 3 Chính + `A6 HOBBIES`)** |
| :--- | :--- | :--- | :--- |
| **Số dòng hoạt động (`N`)** | `~26.5M` (`~28.5M` gồm đệm) | **`~4.77M` / cửa hàng** $\times$ 10 (`47.74M` tổng) | `4.77M`/cửa hàng + `~8.6M` cho ablation `HOBBIES` |
| **RAM tĩnh DataFrame (`135 B/dòng`)** | `3.58 GB` | **`0.64 GB` / cửa hàng** | `0.64 GB` (chính) / `1.16 GB` (`HOBBIES`) |
| **Đỉnh RSS khi tạo `lgb.Dataset`** | Pandas: `8.5–11.5 GB` / Polars: **`6.8–8.5 GB`** | Pandas: `2.8–3.5 GB` / Polars: **`1.5–2.3 GB`** | **`1.5–2.3 GB`** (chính) / **`<= 3.8 GB`** (`A6`) |
| **Xác suất OOM trên Colab Free (`12.7 GB`)** | **60–85%** (Polars) / **95–99%** (Pandas) | **`0%`** (dư `> 8 GB` RAM trống!) | **`0%`** |
| **WRMSSE 12 tầng (42,840 chuỗi)** | Đủ 100% | **Đủ 100%** (ghép 10 dự báo $\to$ cộng dồn 12 tầng) | **Đủ 100%** |
| **Toàn vẹn Fold 3 YoY (`d_1550..1577`)** | **YẾU/GÃY** (`d_1000` chỉ còn `1.51` năm; `d_1184` `<1` năm) | **ĐẦY ĐỦ (`4.24` năm trước Fold 3; `5.4` năm toàn bộ)** | **ĐẦY ĐỦ** |
| **Thời gian train 10 cửa hàng (`lr=0.08`)** | `~70–100p` (`2 vCPU` nếu không crash; mất trắng nếu ngắt phiên) | **`~55–85p` (1 Colab Free `2 vCPU`)** \| **`~22–35p` (3 phiên Colab song song)** *(tham chiếu `12C`: `20–26p`)*; lưu Drive từng cửa hàng | **`~22–35p` / fold** (3 Colab) + `~18–25p` cho `A6` |
| **Học chéo (Pooling) vs Chuyên biệt hóa** | Học chéo 10 cửa hàng, nhưng 1 cây bị ép dùng chung SNAP 3 bang | Mất pooling liên cửa hàng, nhưng **tăng 10x sức chứa riêng** cho từng bang/cửa hàng (giống Hạng 1 `YJ_STU`) | **Định lượng thực chứng** chênh lệch Global vs Store qua `A6` trên `HOBBIES`! |

> **Phán quyết chốt (`[REC]`):** Chọn **PA 3 + Hybrid `A6 HOBBIES` Cross-Store Pooling Ablation** làm kiến trúc duy nhất trên Google Colab. **Loại PA 2** làm hướng chính (Colab Free `12.7 GB` không đủ an toàn cho PA 2) và **cấm tuyệt đối** cắt `d >= 1000` trong PA 3 (`XREF-T04`).

---

## Phần 2: Khung Kiến Trúc Dự Án (`m5-forecasting-accuracy/`) & Data Contracts

*(Lưu ý: Cây thư mục dưới đây phản ánh khung Day 0 chuẩn PEP 621 đã khởi tạo trong repo `m5-forecasting-accuracy/`; các mô-đun `src/m5_forecasting/*.py` thực thi sẽ được triển khai từ Ngày 1–14.)*

```text
m5-forecasting-accuracy/               # (GitHub + Drive; đầu phiên Colab sync vào /content/work_cache/)
├── README.md                          # Hướng dẫn tái lập seed=42 trên Colab, badge CI & bảng Attribution
├── CONTRIBUTING.md                    # Quy trình 3 nhánh (feat/tv1-data-fe, feat/tv2-modeling, feat/tv3-eval-qa -> main)
├── LICENSE                            # MIT License (chỉ áp dụng cho mã nguồn)
├── pyproject.toml                     # Chuẩn PEP 621: package src/m5_forecasting, ruff, pytest
├── .pre-commit-config.yaml            # nbstripout -> large-file/secret guards -> ruff
├── .gitignore                         # Chặn CSV/Parquet/weights/kaggle.json; giữ lại JSON/figures nhỏ
├── requirements_colab.txt             # Delta Colab ("polars>=1.0", "lightgbm>=4.3", "shap", "pyyaml", "psutil")
├── .github/                           # CI (<45s ruff + pytest zero-data) + PR/Issue templates
├── configs/                           # Tách 4 YAML rời chủ sở hữu -> 0% xung đột Git
│   ├── project.yaml                   # [TV1] Đường dẫn (/content/work_cache/ <-> Drive), 10 STORES, Fold 1-3 & Test, seed=42
│   ├── features.yaml                  # [TV1] Danh sách cột theo horizon (Direct-28 vs W1..W4), CAT_COLS
│   ├── lgbm_params.yaml               # [TV2] Cấu hình L2, Tweedie p, lr=0.08/0.05, num_threads=-1, boost_from_average=true
│   └── eval_inventory.yaml            # [TV3] N_shap=20000, lưới L={3,7} x r={3,4,5}, margin m=0.25
├── data_raw/                          # [GITIGNORED] sales_train_evaluation.csv, calendar.csv, sell_prices.csv (~325 MB)
├── data_processed/                    # [GITIGNORED trừ category_maps.json]
│   ├── category_maps.json             # [TV1 - COMMITTED] Từ điển string -> Int16/Int8 đồng bộ toàn cục 10 cửa hàng
│   ├── wrmsse_assets.npz              # [TV3] Ma trận thưa S (42,840 x 30,490), scales & weights cho 3 Fold + Test (~2.2s tạo)
│   └── base_by_store/                 # [TV1] 10 file Parquet sạch (~350 MB tổng, lưu Drive & copy sang /content/work_cache/ đầu phiên)
│       └── store=CA_1.parquet ... store=WI_3.parquet
├── src/m5_forecasting/                # Installable package (pip install --no-deps --no-build-isolation -e .)
│   ├── __init__.py                    # Day 0 package stub
│   ├── day1_probe.py                  # [TV1] Đóng UNV-01..08 + xuất outputs/colab_env_snapshot.json
│   ├── config.py                      # [TV1] Nạp YAML, pathlib.Path, cache /content/work_cache/ & psutil/VmHWM MemoryMonitor
│   ├── prep.py                        # [TV1] Polars .unpivot(), cắt wm_yr_wk < release, mã hóa Int16/Int8, ghi base_by_store/
│   ├── features.py                    # [TV1] Polars on-the-fly FE (~1.5-3s/cửa hàng): Lags>=H, causal expanding price, fold-bounded enc
│   ├── eda_plots.py                   # [TV1] 4 biểu đồ EDA chuẩn + chẩn đoán vòng đời Top-10 SKU lỗi
│   ├── splits.py                      # [TV2] Định nghĩa Fold 1/2/3 & Locked Test + assert ranh giới thời gian
│   ├── baselines.py                   # [TV2] M0a (sNaive m=7), M0b (MA-28), M1a (Croston/SBA NumPy ~9s), M1b (Ridge)
│   ├── train_lgbm.py                  # [TV2] Vòng lặp PA 3 + --isolate-stores + Drive Per-Store checkpoint/resume + A6 HOBBIES + Test refit
│   ├── train_m4_upgrade.py            # [TV2] M4a (Direct-4-Week, 40 models) + Tier 3 M4b (XGBoost Hist Tweedie trên Colab T4 15 GB / CPU)
│   ├── metrics.py                     # [TV3] WRMSSE 12 tầng + make_store_wrmsse_feval + statsmodels L1-L5 ETS
│   ├── explain_and_error.py           # [TV3] SHAP pred_contrib=True (20k) + exp(phi) lift + 4D Sliced Error + Top-10 OOS tagger
│   ├── inventory_sim.py               # [TV3] Mô phỏng tồn kho 6 kịch bản (ceil, h_daily=c_s/(7r), Fold-2/3F OOF sigma)
│   ├── verify_submission.py           # [TV3] Kiểm toán summary.json (<1e-4), kiểm tra URL HTTP 200, cấm đường dẫn cứng
│   └── run_pipeline.py                # [TV3] CLI điều phối (--stage probe|prep|smoke|cv|test|m4|eval --isolate-stores)
├── notebooks/                         # Notebook Colab mỏng gọi `from m5_forecasting import ...`
│   ├── 01_prep_and_audit.ipynb        # [TV1] Kiểm kê dữ liệu, số dòng sau cắt pre-release, category_maps
│   ├── 02_eda_4plots.ipynb            # [TV1] 4 biểu đồ EDA "ăn điểm"
│   ├── 03_fe_cv_and_smoke_gate.ipynb  # [TV1] Kiểm toán đặc trưng & nhật ký Smoke Gate CA_1 trên Colab
│   ├── 04_model_ladder_and_pa3.ipynb  # [TV2] Model Ladder + Ablation (SKIP_IF_CACHED=True khi Run-All)
│   └── 05_eval_shap_inventory.ipynb   # [TV3] Bảng 12-level WRMSSE, SHAP, Sliced Error, Inventory -> xuất summary.json
├── tests/                             # [TV3] Chạy nhanh với fixture tổng hợp (không cần CSV gốc)
│   ├── test_smoke.py                  # [Day 0] Kiểm tra package stub, 4 YAML khóa & sạch đường dẫn cá nhân
│   ├── test_wrmsse.py                 # 6 test giải tích WRMSSE (Linear Ramp = 16.5981926727, cắt 0 đầu, NaN guard...)
│   ├── test_data_contract.py          # Schema Int16/Int8/Float32, cấm float16 & pl.Categorical, kiểm định Prediction Matrix
│   ├── test_features_no_leakage.py    # test_future_sentinel (Direct-28 & W1..W4) + test_locked_test_no_early_stopping
│   └── test_lgbm_api_compat.py        # Xác minh lightgbm 4.x callbacks, polars>=1.0 .unpivot(), boost_from_average=True & seed=42
├── outputs/
│   ├── colab_env_snapshot.json        # [TV1] Phiên bản thực tế Python/Colab/Polars/LightGBM/Pandas & vCPU/RAM
│   ├── unv_probe_report.json
│   ├── summary.json                   # [COMMITTED] Single Source of Truth (CV + Locked Test + Ablation + SHAP + Inventory)
│   ├── metrics/                       # experiments.csv, frozen_test_iterations.json, wrmsse_12levels.csv, runtime_ram_log.csv
│   ├── predictions/                   # [GITIGNORED] stores/{exp}_{fold}_{store}.parquet -> stitched {exp}_{fold}.parquet
│   ├── preds_test_frozen/             # run_manifest.json (git commit hash + timestamp + valid_sets=None)
│   ├── models/                        # [GITIGNORED] {exp}_{fold}_{store}.txt
│   └── figures/                       # [COMMITTED] PNG 300 DPI
└── docs/
    ├── plan/                          # m5_project_framework_and_2week_plan.md
    ├── audit/                         # m5_subagent_cross_verification_audit.md
    ├── adr/                           # Architecture Decision Records (0001..0003)
    ├── sections/                      # tv1_data_eda_fe.md, tv2_modeling_ablation.md, tv3_eval_inventory.md
    └── final_report.md                # [TV3 ghép ở N12-13] Báo cáo tổng hợp & Slide thuyết trình
```

### Luồng dữ liệu & Hợp đồng giao diện (`Data Flow & Data Contracts v1`)

```mermaid
flowchart LR
    Raw["3 file CSV goc (~325 MB, /content/work_cache/)"] -->|"Polars .unpivot() [TV1]"| Base["base_by_store/*.parquet + category_maps.json (~350 MB, Int16/Int8)"]
    Raw -->|"Sparse CSR init [TV3]"| Assets["wrmsse_assets.npz (42,840 x 30,490) + 4-Lv Store feval"]
    Base -->|"Polars On-the-Fly FE (d <= cutoff)"| Train["PA 3 Loop 10 Cua Hang + Drive Checkpoint [TV2]"]
    Assets -->|"4-Lv feval (0.337 ms/round)"| Train
    Train -->|"Ghep 10 du bao (30,490 x 28, Float32 >= 0)"| Stitch["outputs/predictions/{exp}_{fold}.parquet"]
    Stitch -->|"12-Lv WRMSSE + SHAP (20k) + Inv (6 scen) [TV3]"| Truth["outputs/summary.json + figures/*.png"]
    Truth -->|"verify_submission.py (<1e-4 parity)"| Report["docs/final_report.md & Slide"]
```

**Vì sao tạo FE trực tiếp trên RAM (`On-the-Fly`) thay vì lưu 10 file FE Parquet ra Google Drive?**
1. Tiết kiệm `6–8 GB` trên **Google Drive Free (`15 GB` giới hạn)** và loại bỏ hoàn toàn **nút thắt đọc/ghi file lớn qua Drive FUSE**: chỉ cần lưu `data_raw/` (`~325 MB`) hoặc `base_by_store/` (`~350 MB`) trên Drive, đầu mỗi phiên Colab copy về `/content/work_cache/` trong vài giây rồi tạo FE trực tiếp trên RAM.
2. Loại bỏ vĩnh viễn lỗi **rò rỉ Target Encoding qua các Fold CV**, vì `features.py` nhận tham số `cutoff_d` cho từng fold và tính `enc_*` / `expanding price` chỉ trên `d <= cutoff_d`.

**4 Hợp đồng Dữ liệu Khóa cứng (`Data Contracts v1` — khóa tại Gate 0):**
1. **`base_by_store/store={S}.parquet` + `category_maps.json`:** Khóa `(item_id_code: Int16, d: Int16, wm_yr_wk: Int16)`, `sales: Float32`, `sell_price: Float32`, calendar/event `Int8`; **0 `float16`**, **0 `pl.Categorical`**.
2. **`FeatureContract v1` (`src/features.py`):** Chữ ký bất biến `build_store_features(base_df: pl.DataFrame, cutoff_d: int, horizon_shift: int = 28, ablation_flags: dict | None = None, feature_set: str = "full") -> tuple[pl.DataFrame, list[str], list[str]]` (trả về `(df, feature_cols, cat_cols)`). Mọi lag/rolling đều `shift >= horizon_shift`; luôn dùng **`lag_364`** (cấm `lag_365`).
3. **Prediction Matrices:** Checkpoint theo cửa hàng `stores/{exp_id}_{fold}_{store}.parquet` (`3,049 x 29`) $\to$ file ghép chuẩn `{exp_id}_{fold}.parquet` (`30,490 x 29`, đúng thứ tự `id` của `sales_train_evaluation.csv`, cột `F1..F28` kiểu `float32`, `>= 0.0`, 0 `NaN`/`Inf`).
4. **Frozen Test & Single Source of Truth:** `outputs/metrics/frozen_test_iterations.json` (khóa tại Gate 2) + `outputs/preds_test_frozen/run_manifest.json` (`valid_sets=None`, commit hash, timestamp) + `outputs/summary.json` (`seed=42`).

---

## Phần 3: Chiến Lược Tham Khảo Top Kaggle & Liêm Chính Học Thuật

### 3.1. Bảng chuẩn mực chính thức từ MOFC (`Scores and Ranks.xlsx`, `d_1942..d_1969`)

| Hạng / Chuẩn | Đội / Phương pháp | WRMSSE TB (12 tầng) | L1 (Tổng) | L3 (Cửa hàng) | L12 (Item-Store) | Ghi chú xác minh từ mã nguồn gốc |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **1st** | **`YJ_STU`** (YeonJun In) | **0.52044** | 0.19894 (#8) | 0.39969 (#1) | 0.88416 (#11) | 220 LightGBM (Recursive + Non-Recursive), chạy **CPU 16 GB RAM**, **0 Magic Multiplier**. |
| **2nd** | **`Matthias`** (Matthias Anderer) | **0.52816** | 0.18589 (#3) | 0.41638 (#5) | 0.90703 (#48) | #1 tại L2, L4, L5, L6! **Lưu ý: `Matthias` và #3 `mf` là 2 đội khác nhau.** |
| **3rd** | **`mf`** | **0.53572** | 0.23605 (#15) | 0.42133 (#11) | 0.87536 (#2) | #1 tại L10, L11; #2 tại L12. |
| **4th / 5th** | `monsaraida` / `Alan Lahoud` | **0.53583** / **0.53605** | 0.25399 / 0.21267 | 0.41776 / 0.41416 | 0.88587 / 0.89685 | Lưu trữ tại `M5-methods/Code of Winning Methods/A4` & `A5`. |
| **Benchmark** | `ES_bu` / `ES_td` / `sNaive` / `Croston` / `SBA` | **0.67098** / **0.72043** / **0.84702** / **0.95664** / **0.95716** | — | — | — | Điểm chuẩn chính thức trên **Private Eval `d_1942..d_1969`** (không so trực tiếp số tuyệt đối với `d_1914..d_1941`). |

### 3.2. Giải mã sự thật & Bắt lỗi từ mã nguồn Top Kaggle (`[FACT]`)

1. **Đính chính ngộ nhận về Hạng 2 (`Matthias` — `m5-alignandsubmit.py`):** Nhiều blog truyền miệng rằng `Matthias` nhân dự báo LightGBM với N-BEATS. **Mã nguồn thật KHÔNG làm vậy:** `Matthias` huấn luyện 5 lượt LightGBM 10 cửa hàng với hàm mất mát bất đối xứng (`LOSS_MULTIPLIER ∈ {0.90, 0.93, 0.95, 0.97, 0.99}`), chỉ dùng N-BEATS trên **24 chuỗi L1–L5** làm công cụ chẩn đoán thiên lệch vĩ mô để chọn trung bình đều 5 bộ LightGBM (`avg_pred / 5.0`). Lý do thắng lớn dù xếp #48 ở L12: **5 tầng L1–L5 chiếm tới `41.7%` (`5/12`) tổng điểm WRMSSE!**
2. **Bắt quả tang 2 lỗi Data Leakage thật trong `kyakovlev` (`m5-simple-fe`) và Hạng 1 (`A1`):**
   - *Lỗi rò rỉ giá (`A1/1. preprocessing.py` L272–299 & `A2`):* `prices_df.groupby(['store_id','item_id'])['sell_price'].transform('max'/'min'/'mean'/'std'/'nunique')` cùng `price_momentum_m/y` chạy trên toàn bộ `sell_prices.csv` tới tận tháng 6/2016 (`d_1969`) $\to$ **làm rò rỉ đợt giảm giá tương lai vào quá khứ**. **Cách sửa của nhóm:** Dùng thống kê nhân quả `.expanding().max()/min()/mean()/std()` sắp theo `wm_yr_wk` và tỷ số trượt `4 tuần` / `52 tuần`.
   - *Lỗi rò rỉ Target Encoding trên CV (`A1` L552):* Chỉ che `sales` sau `d_1913` nên các fold CV trước `d_1913` bị rò rỉ trung bình doanh số tương lai. **Cách sửa:** Tính encoding **bên trong từng fold với `d <= cutoff_d`**.

### 3.3. Bản đồ nguồn tham khảo HTTP 200 & Quy tắc 3 Vùng

| Nguồn tham khảo đã xác minh (Live HTTP 200) | Kỹ thuật học hỏi (Vùng Xanh) | Yêu cầu tự cài đặt & sửa lỗi (Vùng Vàng) | Vùng Đỏ (Cấm tuyệt đối) |
| :--- | :--- | :--- | :--- |
| [Mcompetitions/M5-methods](https://github.com/Mcompetitions/M5-methods) & [A1 (YJ_STU)](https://github.com/Mcompetitions/M5-methods/tree/master/Code%20of%20Winning%20Methods/A1) & [Kaggle #163684](https://www.kaggle.com/competitions/m5-forecasting-accuracy/discussion/163684) | Phân mảnh 10 cửa hàng PA 3, cắt `pre-release`, Tweedie `p=1.1`, `max_bin=100`, Fold 3 cùng mùa 52 tuần. *(Lưu ý: repo cá nhân `YeonJun-IN` đã 404 — chỉ trích dẫn `M5-methods/A1`.)* | Viết sạch `src/` bằng Polars, bật `boost_from_average=True`, khóa `d <= cutoff_d` cho encoding. *(Tuỳ chọn: dùng Drive chính thức MOFC `1D6EWdVSaOtrP1LEFh1REjI3vej6iUS_4` chỉ để kiểm thử độc lập hàm `WRMSSE` ở Phụ lục nếu cần.)* | Sao chép mù code 220 mô hình hoặc để lọt rò rỉ encoding ở dòng 552. |
| [matthiasanderer/m5-accuracy-competition](https://github.com/matthiasanderer/m5-accuracy-competition) & [A2](https://github.com/Mcompetitions/M5-methods/tree/master/Code%20of%20Winning%20Methods/A2) & [Kaggle #164599](https://www.kaggle.com/competitions/m5-forecasting-accuracy/discussion/164599) | Ý tưởng đối chiếu cân bằng vĩ mô L1–L5 (`41.7%` trọng số WRMSSE). | Cài đặt **ETS `statsmodels 0.15.0`** nhẹ trên CPU (`~17.4s`/split) kiểm tra bias L1–L5 thay vì cài MXNet/N-BEATS. | Dùng hệ số nhân **Magic Multiplier** (`~0.97` / `~1.03`) chỉnh mò trên Locked Test `d_1914..d_1941`. |
| [`kyakovlev` Simple FE](https://www.kaggle.com/code/kyakovlev/m5-simple-fe), [Lags](https://www.kaggle.com/code/kyakovlev/m5-lags-features), [Darker Magic](https://www.kaggle.com/code/kyakovlev/m5-three-shades-of-dark-darker-magic) | Nhóm đặc trưng giá/lịch/SNAP/lag và tư duy tiết kiệm RAM 16 GB. | Viết lại 100% thống kê giá theo cửa sổ nhân quả (`expanding` + trailing `4w/52w`), chặn rò rỉ bằng `test_future_sentinel`. | Kế thừa nguyên xi `transform('max'/'mean'/'std')` toàn bảng giá. |
| [A4 `m5a_eval.py`](https://github.com/Mcompetitions/M5-methods/blob/master/Code%20of%20Winning%20Methods/A4/kaggle-m5a-4th/m5a_eval.py), [`dhananjay3`](https://www.kaggle.com/code/dhananjay3/wrmsse-evaluator-with-extra-features), [`sibmike` 18ms](https://www.kaggle.com/code/sibmike/fast-clear-wrmsse-18ms) | Ma trận tổng hợp thưa `S` `(42840, 30490)` + trọng số doanh thu USD 28 ngày + cắt leading zeros theo từng chuỗi. | Tự cài `src/metrics.py` + 6 unit test giải tích (`test_wrmsse.py`) + 4-Level Store WRMSSE `feval` (`0.337 ms/round`). | So thẳng điểm `d_1914..1941` với bảng điểm `d_1942..1969` (*IJF* 2022) mà không ghi chú khác khung thời gian. |

---

## Phần 4: Đặc Tả Toán Học, Temporal CV, Model Ladder, SHAP & Inventory Simulation

### 4.1. WRMSSE 12 Tầng & 4-Level Store Early Stopping (`[MEASURED]` / `[FACT]`)

- **Cấu trúc 12 tầng (`42,840` chuỗi, ma trận CSR thưa `S` chỉ tốn `2.9 MB` RAM, chấm điểm `51 ms`):**
  `L1` Tổng (`1`), `L2` Bang (`3`), `L3` Cửa hàng (`10`), `L4` Ngành (`3`), `L5` Nhóm (`7`), `L6` Bang $\times$ Ngành (`9`), `L7` Bang $\times$ Nhóm (`21`), `L8` Cửa hàng $\times$ Ngành (`30`), `L9` Cửa hàng $\times$ Nhóm (`70`), `L10` Sản phẩm toàn hệ thống (`3,049`), `L11` Sản phẩm $\times$ Bang (`9,147`), `L12` Sản phẩm $\times$ Cửa hàng (`30,490`). Mỗi tầng có $\sum_{i \in L_k} w_i = \frac{1}{12}$.
- **Quy tắc tính Mẫu số $S_i$ và Trọng số $w_i$:**
  1. **Tách biệt rạch ròi 2 biến (`XREF-T08`):** `release_wm_yr_wk` (tuần đầu có giá trong `sell_prices.csv`) chỉ dùng lọc dòng huấn luyện; **`first_nonzero_sale_day_t0`** ($t_{0,i} = \min\{t : Y_{i,t} > 0\}$) tính độc lập sau khi cộng gộp lên từng chuỗi trong `42,840` chuỗi để tính mẫu số WRMSSE:
     $$S_i = \frac{1}{n'_i - 1} \sum_{u=2}^{n'_i} (\tilde{Y}_{i,u} - \tilde{Y}_{i,u-1})^2, \qquad n'_i = n - t_{0,i} + 1$$
  2. **Bảo vệ IEEE-754 `0 * inf = NaN`:** Mặt nạ `valid = (scales > 0) & (weights > 0)`. Nếu có chuỗi ngoại lệ $S_i = 0$ mà $w_i > 0$ (ví dụ mới bán đúng ngày `d_n`), tuyệt đối **không** chia cho `1e-12`; ghi log `n_edge_zero_scale_pos_weight` và chuẩn hóa lại trọng số phần còn lại của tầng đó về `1/12`.
  3. **Trọng số doanh thu USD 28 ngày cuối Train:** $V^{(12)}_j = \sum_{t=n-27}^{n} Y^{(12)}_{j,t} \cdot p_{j,\text{wk}(t)} \implies \mathbf{V} = S \mathbf{V}^{(12)} \implies w_i = \frac{1}{12}\frac{V_i}{V_1}$ (không dùng giá trung bình!).
- **6 Unit Tests giải tích bắt buộc (`tests/test_wrmsse.py`):** *(1)* Perfect Forecast `= 0.0` (`atol=1e-12`), *(2)* Tổng trọng số `= 1.0` & mỗi tầng `= 1/12`, *(3)* Bất biến tỷ lệ nhân $c = 7.5$, *(4)* Kiểm tra cắt `0` đầu khác nhau giữa L12 và L1, *(5)* Nghiệm giải tích **Linear Ramp** ($Y_{j,t}=t, \hat{Y}=n \implies \text{WRMSSE} = \sqrt{275.5} \approx \mathbf{16.5981926727}$ chính xác tới `1e-12`), *(6)* Chống `NaN` khi chuỗi Train toàn `0`.
- **4-Level Store WRMSSE `feval` cho Early Stopping PA 3 (`[MEASURED]`):** Khi huấn luyện từng cửa hàng, dùng ma trận thưa `S_store` `(3,060 x 3,049)` gồm **L3 Cửa hàng (`1`) + L8 Cửa hàng $\times$ Ngành (`3`) + L9 Cửa hàng $\times$ Nhóm (`7`) + L12 Cửa hàng $\times$ Sản phẩm (`3,049`)** (trọng số `1/4` mỗi tầng). Tốc độ thực đo: **`0.337 ms/vòng`** (`~0.51s` cho 1,500 cây!). Bắt buộc sắp xếp `va_df` theo `["item_id", "day"]` khớp lưới chữ nhật `(N_active_items, 28)`. Đánh giá chính thức vẫn dùng **12-Level Global WRMSSE** sau khi ghép 10 cửa hàng.

### 4.2. Trục thời gian 3 Fold CV + Locked Test & 5 Cạm bẫy Lịch

| Tập dữ liệu | Cắt Train (`<=`) | Cửa sổ Trọng số USD (28d) | Khung Dự báo (28d) | Ngày Lịch Thực Tế (`Thứ 2 -> CN`) | Bẫy lịch & Quy tắc bắt buộc |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Fold 3 (Cùng mùa 52 tuần YoY)** | `d_1..d_1549` | `d_1522..d_1549` | **`d_1550..d_1577`** | `2015-04-27` – `2015-05-24` | `MemorialDay` rơi vào `d_1578` (25/5) nên cuối tuần lễ tràn vào `d_1576..1577`! |
| **Fold 1 (Gần - 1)** | `d_1..d_1857` | `d_1830..d_1857` | **`d_1858..d_1885`** | `2016-02-29` – `2016-03-27` | Mở đầu bằng **Ngày Nhuận `2016-02-29` (`d_1858`)** $\to$ bắt buộc dùng **`lag_364`** (khớp Thứ 2), cấm `lag_365`; ngày cuối `d_1885` là **Easter 2016**! |
| **Fold 2 (Gần - 2)** | `d_1..d_1885` | `d_1858..d_1885` | **`d_1886..d_1913`** | `2016-03-28` – `2016-04-24` | `0` ngày lễ bên trong, nhưng **`sNaive` bị đầu độc bởi Easter `d_1885`** lặp 4 Chủ Nhật liên tiếp! Luôn tính TB cộng 3 Fold. |
| **Locked Test (Đánh giá 1 lần)** | `d_1..d_1913` | `d_1886..d_1913` | **`d_1914..d_1941`** | `2016-04-25` – `2016-05-22` | `OrthodoxEaster` (`d_1920`, `May 1`) trùng ngày `SNAP` đầu tháng (`F7`)! Chạy **`valid_sets=None`** với `num_boost_round` khóa từ `frozen_test_iterations.json`. |

*(Lưu ý thêm: SNAP đầu tháng trôi pha `F2 (F1) -> F5 (F2, F3) -> F7 (Locked Test)` nên biến cờ `snap_CA/TX/WI` và `day` là thiết yếu.)*

### 4.3. Kiểm soát 8 Véc-tơ Rò rỉ & Bài test vàng `test_future_sentinel`

Chặn đủ 8 nguồn rò rỉ: *(a)* Random split, *(b)* Rolling/Lag `< H`, *(c)* `sell_price` toàn cục (`kyakovlev` bug $\to$ dùng `.expanding()` & trailing `4w/52w`), *(d)* Target/group encoding chéo fold (`d <= cutoff_d`), *(e)* Giữ số `0` trước mở bán trong train / sai `t0` trong WRMSSE, *(f)* Dùng `d_1914..1941` làm `valid_sets` hoặc chỉnh siêu tham số/multiplier (`valid_sets=None`), *(g)* Sai ngưỡng lag khối tuần Direct-4W (`min_sales_lag(W_b) >= 7*b`), *(h)* Rò rỉ calibration/blend trên Test.
- **Bài test vàng `test_future_sentinel` (`tests/test_features_no_leakage.py`):** Nhân bản bảng đầu vào, ghi đè toàn bộ `sales[d > cutoff_d] = 999999.0` và `sell_price[wm_yr_wk > wk(cutoff_d + 28)] = 999999.0`, chạy `build_store_features()` cho cả Direct-28 và từng khối `W1..W4` $\to$ `assert np.array_equal(X_clean, X_corrupted, equal_nan=True)`.

### 4.4. Nấc thang Mô hình (Model Ladder), Cấu hình LightGBM 4.7.0 & Bảng Ablation 6+1

1. **M0 (`M0a`, `M0b`):** **`sNaive (m=7)`** (lặp 4 lần 7 ngày cuối `d_{n-6}..d_n` chuẩn MOFC — bỏ `sNaive_28` dư thừa) & **`MA-28`**.
2. **M1 (`M1a`, `M1b`):** **`Croston / SBA`** ($\alpha=0.1$, hệ số SBA $1 - \alpha/2 = 0.95$) viết thuần NumPy (`~9s`/fold cho 30,490 chuỗi) & **`Ridge`** Direct-28 ($\alpha \in \{1, 10, 100\}$, cắt `>= 0`).
3. **M2 (ML Lõi — L2):** **PA 3 LightGBM Direct-28 (`objective='regression'`)**, 10 cửa hàng, `lag >= 28`, cắt âm tại `0` (ghi nhận % dự báo âm thô).
4. **M3 (ML Tối ưu — Tweedie):** **PA 3 LightGBM Direct-28 (`objective='tweedie'`)**, giữ nguyên đặc trưng, quét `tweedie_variance_power` $p \in \{1.1, 1.2, 1.3\}$ trên Fold 2 chọn $p^*$.
5. **M4 (Nâng cấp A+):**
   - **`M4a` (Chủ lực):** **Direct-4-Week LightGBM Tweedie** (`W1: F1..7 lag>=7`, `W2: F8..14 lag>=14`, `W3: F15..21 lag>=21`, `W4: F22..28 lag>=28`, `40` mô hình/split).
   - **`M4c` (Chẩn đoán vĩ mô CPU `<18s`):** **Damped Holt-Winters ETS** (`statsmodels 0.15.0`, `seasonal_periods=7`) trên 24 chuỗi L1–L5 kiểm tra bias cộng dồn (`Matthias` lineage); tùy chọn calibration L3 bị khóa gắt chỉ bật khi thắng `>= 2/3` CV folds và không làm giảm Fold 3.
   - **`M4b` (Tier 3 Stretch — nếu vượt tiến độ ở Gate 2):** **10-Store Direct-28 `XGBoost` Hist Tweedie** (`device='cuda'` trên **Colab GPU `T4 15 GB VRAM`**, dư sức nạp ma trận cửa hàng mà không lo giới hạn 4 GB, có fallback CPU), trộn lồi với `M4a` theo trọng số khóa từ OOF CV. *(Chiến lược Recursive `1-1` của `YJ_STU` đưa vào mục Thảo luận/Hướng phát triển để tránh drift & lỗi vòng lặp 28 bước trong 14 ngày.)*

**Cấu hình `configs/lgbm_params.yaml` thống nhất (`LightGBM 4.x` trên Google Colab):**
```yaml
shared_invariants:
  objective: "tweedie"
  tweedie_variance_power: 1.1    # quet {1.1, 1.2, 1.3} tren Fold 2
  boost_from_average: true       # [MEASURED] nhanh hon 2.28x vs False tren LightGBM 4.x
  metric: "None"                 # dung custom 4-Level Store WRMSSE feval (0.337 ms/round)
  boosting_type: "gbdt"
  num_leaves: 63                 # giu tree SHAP nhanh (2.56x nhanh hon 127 leaves)
  min_data_in_leaf: 100
  feature_fraction: 0.7
  bagging_fraction: 0.8
  bagging_freq: 1
  lambda_l2: 1.0
  max_bin: 100
  force_col_wise: true
  num_threads: -1                # tu dong khop os.cpu_count() (2 vCPU Colab Free / 4-8 vCPU Pro)
  seed: 42
  deterministic: true
  verbose: -1
cv_sweep_tier:
  learning_rate: 0.08            # ~450 trees -> ~22-35 phut (3 phien Colab song song) [UNV-05]
  num_boost_round: 1500
  early_stopping_rounds: 50
high_precision_calibration_and_test:
  learning_rate: 0.05            # calibrate tren Fold 2 o N9 -> khoa frozen_test_iterations.json
  num_boost_round: 2500          # cho calibration Fold 2; Locked Test N11 dung valid_sets=None + frozen_iter
  early_stopping_rounds: 75      # CHI dung cho Fold 2 N9, CAM TUYET DOI tren Locked Test N11!
```

**Bảng Ablation 6 dòng có kiểm soát (`A0..A5`) + `A6` Cross-Store Pooling (`12` phút):**

| Mã | Cấu hình | Biến số cô lập duy nhất | Phạm vi chạy | Mục đích chứng minh |
| :---: | :--- | :--- | :--- | :--- |
| **`A0`** | `M0a sNaive (m=7)` | Sàn không dùng ML | 3F + Test | Mốc sàn chuẩn MOFC |
| **`A1`** | `M2-Min` *(chưa cắt pre-release)* | Bỏ `pre-release` cut | Fold 2 (10s) | Đo thiệt hại từ số `0` trước mở bán |
| **`A2`** | `M2-Min` *(đã cắt `wm_yr_wk >= release`)* | **Cắt `pre-release`** | F1 + F2 (10s) | Định lượng lợi ích lọc `~19.3%` dòng rác |
| **`A3`** | `M2-Full` *(L2 + Giá nhân quả + SNAP/Lễ)* | **Biến ngoại sinh Price/SNAP/Event** | 3F + Test (10s) | Đo giảm lỗi trên `FOODS` & tuần khuyến mãi |
| **`A4`** | `M3` *(Tweedie $p^*$, giữ nguyên FE của A3)* | **Hàm mất mát `L2 -> Tweedie`** | 3F + Test (10s) | Đo giảm lỗi trên L10–L12 & nhóm Intermittent/Lumpy |
| **`A5`** | `M4a` *(Direct-4-Week `W1..W4`, `lag>=7b`)* | **Độ tươi trễ ngắn hạn (`D28 -> D4W`)** | F2 + Test (hoặc `CA_1` 3F) | Đo bậc thang giảm WRMSSE ở Tuần 1–2 |
| **`A6`** | **`HOBBIES` Pooling:** 1 Global vs 10 Store slices | **Cross-Store Pooling vs Chuyên biệt hóa** | Fold 2 (`HOBBIES`) | Trả lời định lượng tác động của PA 3 (`<= 3.8 GB` RAM) |

### 4.5. SHAP, Sliced Error 4 Chiều & Mô phỏng Tồn kho đã vá 3 lỗi (`XREF-T07`, `XREF-T08`)

1. **SHAP (`N_shap = 20,000` = `2,000`/cửa hàng, phân tầng `Category x SBC x Revenue Tier`):** Dùng `model.predict(X, pred_contrib=True)` của LightGBM (`~87s` ở `num_leaves=63`, `<500 MB` RAM). **Giải thích đúng không gian Log-Link của Tweedie (`[MEASURED]` sai lệch `7.77e-15`):** $\log(\hat{Y}_i) = \phi_0 + \sum_m \phi_{i,m} \implies \exp(\phi_{i,m})$ là **hệ số nhân nhu cầu** (vd $\phi_{\text{SNAP}} = +0.18 \implies +20\%$ doanh số). Tổng hợp toàn cục theo trọng số doanh thu L3: $I^{\text{global}}_m = \sum_{s=1}^{10} \tilde{w}^{(L3)}_s \cdot \text{mean}_i |\phi^{(s)}_{i,m}|$, kèm **State-SNAP Sanity Heatmap** và **W1 $\to$ W4 Horizon SHAP Shift**.
2. **Sliced Error Analysis 4 chiều:** *(1)* 3 Ngành hàng (`FOODS`, `HOUSEHOLD`, `HOBBIES`); *(2)* 4 Nhóm SBC (`Smooth/Erratic/Intermittent/Lumpy` theo ngưỡng $ADI = 1.32, CV^2 = 0.49$ tính **chỉ trên `[t_{0,j}..n]` của Train**); *(3)* 4 Tuần dự báo `W1..W4` (`h=7`); *(4)* Top-10 SKU đóng góp WRMSSE cao nhất gắn nhãn tự động (`OOS >= 7 ngày 0` / `Price drop >= 10%` / `Ramp-up < 90d` / `Event Outlier`).
3. **Inventory Simulation trên 28 ngày Locked Test (`6` kịch bản $L \in \{3, 7\} \times r \in \{3, 4, 5\}$ — ĐÃ VÁ 3 LỖI `XREF-T07`):**
   - **Tham số kinh tế nhất quán chiều đơn vị:** Biên lợi nhuận $c_{s,j,t} = 0.25 \cdot p_{j,t}$ (giả định biên gộp Walmart `25%`); **chi phí lưu kho ngày bất biến theo $L$**: $h^{\text{daily}}_{j,t} = \frac{c_{s,j,t}}{7 \cdot r}$ *(vá lỗi đảo chiều $L=7$ rẻ hơn $L=3$)*; tỷ lệ tới hạn $\text{CR} = \frac{c_s}{c_s + h^{\text{daily}} \cdot L}$, $z^* = \Phi^{-1}(\text{CR})$.
   - **Ngưỡng Order-Up-To dùng `ceil` (vá lỗi sụp Fill Rate `38.2%` do `round` trên hàng chậm):**
     $$S_{j,t} = \left\lceil \max\!\left(0,\; \sum_{k=1}^{L} \hat{Y}^{(M)}_{j,t+k} + z^* \cdot \hat{\sigma}_{j,M} \cdot \sqrt{L}\right) \right\rceil$$
     với $\hat{\sigma}_{j,M}$ ước lượng **ngoài mẫu từ CV** (gộp 84 ngày 3 Fold cho `M0..M3`; đối chiếu công bằng trên Fold 2 khi so `M4a`), kèm phân tích **Fixed-$\sigma$ vs Model-$\sigma$ Decomposition**.
   - **Chỉ số báo cáo theo từng nhóm SBC:** **Total Cost (USD)**, **Stockout USD**, **Overstock USD**, **Fill Rate (%)** và **Đường hiệu quả Pareto Cost-vs-Fill-Rate** — chỉ rõ **"Ảo giác tồn dư" (Over-Stocking Illusion)** khi `sNaive`/`L2` có Fill Rate cao hơn ở hàng gián đoạn chỉ nhờ $\hat{\sigma}$ phình to kéo tồn kho an toàn tăng `+25%–55%`, đồng thời nêu trung thực hạn chế giả định chuẩn Gaussian trên chuỗi *Lumpy*.

---

## Phần 5: Phân Công Đều 3 Thành Viên (`33.3% / 33.3% / 33.3%`), Sở Hữu File & Phá Nút Thắt Song Song

### 5.1. Cân bằng khối lượng tuyệt đối (`117.0h` trong 14 ngày = `39.0h` / người $\approx$ `2.79h`/ngày) & Sở hữu File Rời nhau

| Thành viên & Nhánh Git | Vai trò chính | Giờ W1 / W2 / Tổng (%) | Các tệp sở hữu DUY NHẤT (Single Committer) | Đầu ra / Giao diện bàn giao |
| :--- | :--- | :---: | :--- | :--- |
| **TV1**<br>`feat/tv1-data-fe` | **Data, Colab Bootstrap, Polars ETL, Causal FE & EDA Lead** | `19.5h` / `19.5h` / **`39.0h` (`33.3%`)** | `requirements_colab.txt`, `.gitignore`, `README.md`, `configs/project.yaml`, `configs/features.yaml`, `src/day1_probe.py`, `src/config.py`, `src/prep.py`, `src/features.py`, `src/eda_plots.py`, `notebooks/01..03`, `docs/sections/tv1_*.md` | `colab_env_snapshot.json`, helper đồng bộ Drive↔`/content/work_cache/`, `unv_probe_report.json`, 10 `base_by_store/*.parquet`, `category_maps.json`, `build_store_features()` (`FeatureContract v1`) + slice `A6 HOBBIES`, 4 hình EDA, shard Colab **`CA_1..CA_3`** & Top-10 SKU lifecycle. |
| **TV2**<br>`feat/tv2-modeling` | **CV, Baselines, PA 3 LightGBM & M4 Upgrade Lead** | `19.5h` / `19.5h` / **`39.0h` (`33.3%`)** | `configs/lgbm_params.yaml`, `src/splits.py`, `src/baselines.py`, `src/train_lgbm.py`, `src/train_m4_upgrade.py`, `notebooks/04_model_ladder_and_pa3.ipynb`, `docs/sections/tv2_*.md` | `M0`/`M1` (`30,490 x 28`), `M2`/`M3`/Ablation/`M4` PA 3 predictions (Drive checkpoint), shard Colab **`CA_4, TX_1..TX_3`**, `frozen_test_iterations.json`, `preds_test_frozen/run_manifest.json`, `runtime_ram_log.csv`. |
| **TV3**<br>`feat/tv3-eval-qa` | **WRMSSE Engine, QA/Pytest, SHAP, Inventory & Integration Lead** | `19.5h` / `19.5h` / **`39.0h` (`33.3%`)** | `configs/eval_inventory.yaml`, `src/metrics.py`, `src/explain_and_error.py`, `src/inventory_sim.py`, `src/verify_submission.py`, `src/run_pipeline.py`, `tests/test_*.py`, `notebooks/05_eval_shap_inventory.ipynb`, `docs/final_report.md` | `wrmsse_assets.npz`, `make_store_wrmsse_feval()`, `pytest` (`<15s`), `M4c` L1–L5 ETS diagnostic, shard Colab **`WI_1..WI_3`**, `20k` SHAP + Sliced Error, 6-scen Inventory Sim, `outputs/summary.json`, `verify_submission.py`. |

### 5.2. Ma trận RACI 10 Hạng mục Cốt lõi
*(R = Thực thi, A = Chịu trách nhiệm cuối, C = Kiểm định chéo, I = Cập nhật)*

| # | Hạng mục | TV1 | TV2 | TV3 | Cổng nghiệm thu |
| :-: | :--- | :-: | :-: | :-: | :--- |
| **1** | Setup Repo, `requirements_colab.txt`, 4 YAML, `UNV-01..08` Probe | **R** | **C** | **A** | Gate 0 (N2): `day1_probe` + `colab_env_snapshot` + `FeatureContract v1` khóa. |
| **2** | Polars ETL (`base_by_store/` 10 stores) & On-the-Fly `features.py` | **A/R** | **C** | **C** | Gate 0 (`CA_1` + 10 base) & Gate 1 (`test_future_sentinel` PASS). |
| **3** | 4 Biểu đồ EDA chuẩn & chẩn đoán Top-10 SKU stockout | **A/R** | **I** | **C** | Gate 1 (N5): đối khớp số `UNV-03` & Gate 3 (N12). |
| **4** | `metrics.py` (`51ms` + `feval` `0.337ms`) & `tests/test_*.py` | **C** | **C** | **A/R** | Gate 0 (`feval` xong cho TV2 N3) & Gate 1 (`6/6` tests PASS). |
| **5** | `splits.py` + `M0` (`sNaive`, `MA-28`) & `M1` (`Croston/SBA`, `Ridge`) | **I** | **A/R** | **C** | Gate 1 (N5): TV3 chấm đủ 3 Fold CV vào `summary_cv_baselines.json`. |
| **6** | Model Ladder PA 3 (`M2`, `M3 p*`) + 6-Row Ablation + `A6 HOBBIES` | **C** | **A/R** | **C** | Gate 2 (N9): khóa `frozen_test_iterations.json` tại `lr=0.05`. |
| **7** | Gate 2 GO/NO-GO & Nâng cấp `M4a` Direct-4W (+ `M4c` ETS / `M4b` XGB) | **R** *(FE)* | **A/R** *(Train)* | **C** *(Eval/ETS)* | Gate 2 (N9) $\to$ N10: khóa 1 Champion duy nhất từ CV. |
| **8** | Locked Test `d_1914..1941` (`valid_sets=None`) + SHAP 20k + Sliced Error | **C** *(Top-10)* | **R** *(Infer)* | **A/R** *(Eval)* | Gate 3 (N11–12): `run_manifest.json` khóa 1 lần chạy duy nhất. |
| **9** | Inventory Simulation 6 kịch bản (`ceil`, $h_{\text{daily}}=c_s/(7r)$) | **I** | **C** | **A/R** | Gate 3 (N12): xuất `inventory_kpis.csv` & Pareto PNG vào `summary.json`. |
| **10** | Clean Run-All, `verify_submission.py`, Báo cáo, Slide & Mock Viva | **R** | **R** | **A/R** | Gate 3 (N13–14): `>= 90/100` Rubric, 0 sai lệch `summary.json`. |

### 5.3. Chiến lược Phá nút thắt Song song (0 ngày ngồi chờ)
- **Ngày 1–2:** TV3 làm việc độc lập **100% trực tiếp trên 3 file CSV thô** (`sales_train_evaluation.csv` `~122 MB`), hoàn thiện `wrmsse_assets.npz`, `make_store_wrmsse_feval()`, và 6 test giải tích trước khi bất kỳ mô hình nào chạy. TV2 viết `splits.py`, `M0` và `M1a` (`Croston/SBA`, `~9s`) bằng NumPy trên CSV ngang. TV1 chạy `day1_probe.py` và hoàn tất **cả 10 `base_by_store/*.parquet` trong `<20s`** cùng bản mẫu `features.py` trước tối Ngày 2 (`Gate 0`).
- **Ngày 3–4:** Sáng Ngày 3, TV2 nhận `make_store_wrmsse_feval()` từ TV3 và `base_by_store/` từ TV1 để chạy ngay **Smoke Test `CA_1`** trong `4` phút; TV1 hoàn thiện 100% 5 nhóm `features.py` vào trưa Ngày 4 để tối Ngày 4 TV2 chạy `M1b Ridge` trên cả 10 cửa hàng.

---

## Phần 6: Lịch Trình Ngày 1–14, Quy Tắc Git, Ngân Sách Compute & 4 Hard Quality Gates

### 6.1. Quy tắc Git (3 Nhánh Thành Viên → `main`) & Đồng bộ hằng ngày
- `main`: Nhánh chính bảo vệ — chỉ kéo/merge qua **Pull Request** từ 3 nhánh thành viên (yêu cầu CI xanh + `>= 1` peer review), gắn tag tại 4 mốc (`gate-0`, `gate-1`, `gate-2`, `gate-3-final`). Cấm push trực tiếp lên `main`.
- **3 nhánh làm việc riêng biệt:** `feat/tv1-data-fe` (**TV1**), `feat/tv2-modeling` (**TV2**), `feat/tv3-eval-qa` (**TV3**). Mỗi thành viên commit & push hằng ngày lên nhánh của mình (GitHub Actions CI tự động chạy trên từng nhánh), sau đó mở PR kéo về `main` và `git merge origin/main` về nhánh cá nhân để đồng bộ.
- **Sync 21:00 hằng ngày (`10` phút):** 3 câu (PR đã kéo lên `main`? / Giao diện ngày mai / Blocker RAM-runtime). Tối Gate (N2, N5, N9, N13) họp `30` phút.

### 6.2. Lịch trình Chi tiết Tuần 1 (Ngày 1–7)

| Ngày | TV1 (Data / Polars FE / EDA) | TV2 (CV / Baselines / PA 3 LGBM) | TV3 (WRMSSE / Pytest / Inventory) | Cổng / Sync |
| :---: | :--- | :--- | :--- | :--- |
| **N1** | Khởi tạo repo, `.gitignore`, `requirements_colab.txt`, `project.yaml`, `features.yaml`; mount Drive + tải 3 CSV sang `/content/work_cache/`; viết `day1_probe.py` đo `UNV-01,04,05,07` + `colab_env_snapshot.json`. | Viết `splits.py` (3 Fold CV + Locked Test) & `baselines.py` (`M0a sNaive m=7`, `M0b MA-28`, `M1a Croston/SBA`) chạy thẳng trên CSV ngang. | Thiết kế `metrics.py` (ma trận CSR `S` `42,840 x 30,490`), dựng fixture 2-item/ramp và bắt đầu viết `tests/test_wrmsse.py`. | **21:00:** Mở PR khóa `requirements_colab` & `FeatureContract v1` lên `main`. |
| **N2** | Hoàn thiện `prep.py` (Polars `.unpivot()`, cắt `release`, `Int16/Int8` `category_maps.json`), xuất **10 `base_by_store/` lên Drive & cache** + bản khung `features.py`; xuất `unv_probe_report.json`. | Hoàn tất `M0` & `M1a` trên 3 Fold CV (`~30s`), chuẩn bị `lgbm_params.yaml` & `train_lgbm.py` (`callbacks`, `num_threads=-1`, Drive per-store checkpoint, `--isolate-stores`). | Hoàn thiện `wrmsse_assets.npz`, **`make_store_wrmsse_feval()` (`0.337ms`)**, `6/6` `test_wrmsse.py` & `test_data_contract.py`; chạy kiểm tra `UNV-06`. | **★ GATE 0 (21:30):** Tag `gate-0`. Kiểm tra chéo 3 phiên Colab `CA_1` (`UNV-08`). |
| **N3** | Hoàn thiện đủ 5 nhóm FE nhân quả trong `features.py` (`.shift(H)`, `.expanding()` price, fold-bounded `enc_*`, `lag_364`); bắt đầu `eda_plots.py`. | **Unblocked!** Chạy **`CA_1` Smoke Gate** trên Colab (`M2` L2 & `M3` Tweedie Fold 2, 4-Lv `feval`, kiểm tra `psutil/VmHWM` `<= 3.5 GB` & thắng `sNaive >= 10%`). | Chấm `M0`/`M1a` 3F CV; viết `test_future_sentinel` + `test_lgbm_api_compat.py` (chặn `pl.Categorical`, test `callbacks`, `unpivot()`, `boost_from_average=True`); dựng `run_pipeline.py`. | **21:00:** Xác nhận `CA_1` Smoke Gate PASS (`G1–G4`). |
| **N4** | **Trưa N4:** Chốt 100% `features.py` (có cờ `ablation_flags` & `horizon_shift`); chạy `eda_plots.py --sbc-audit` (`UNV-03`). | **Tối N4:** Chạy `M1b Ridge` Direct-28 (10 cửa hàng $\times$ 3F $\times$ 3 alphas) trên `features.py` đã chốt. | Xây hoàn chỉnh `inventory_sim.py` (`ceil`, $h_{\text{daily}} = c_s/(7r)$) & test chạy thử trên dự báo `M0 sNaive`; chạy `test_future_sentinel` lên PR của TV1. | **21:00:** Mở PR kéo `features.py` & `tests/` từ nhánh thành viên lên `main`. |
| **N5** | Hoàn thiện **4 hình EDA PNG** + `NB 01`, `NB 02`, `NB 03` chạy sạch; hỗ trợ dry-run. | Chạy **dry-run 10 cửa hàng $\times$ 20 cây** (`--isolate-stores`) xác nhận 0 lỗi schema/OOM trước khi chạy dài cuối tuần. | Chấm chính thức **toàn bộ `M0` & `M1` trên 3 Fold CV** (`summary_cv_baselines.json`); chạy `pytest -q` (`<15s`) 100% PASS. | **★ GATE 1 (21:30):** Tag `gate-1`. Khóa sàn Baseline! |
| **N6** | Kiểm tra phân phối/null FE theo từng Fold (`NB 03`), rà soát cờ `A1/A2` (pre-release vs trimmed) & hỗ trợ shard 3 Colab cho TV2. | Chạy **full 10-store PA 3 `M2-Full` (`A3`, L2, `lr=0.08`, 3 Fold CV)** qua **3 phiên Colab song song** (mỗi phiên ~`1.1–1.5h` wall-clock). | Hoàn thiện `explain_and_error.py` (`pred_contrib=True` `20k` + `exp(phi)` + 4D Sliced Error + OOS tagger) và test trên model `CA_1` từ N3. | **21:00:** TV3 chấm sơ bộ `M2` L2 vs `M0/M1`, kiểm tra % dự báo âm thô. |
| **N7** | Chuẩn bị xong bộ cờ/cấu hình cho `A1`, `A2` và kịch bản `A6 HOBBIES` Global vs 10-Store. | Chạy **`M3` Tweedie `p`-sweep** (`{1.1, 1.2, 1.3}` trên F2) + **`M3(p*)` trên F1 & F3** qua **3 phiên Colab song song** (`~1.8–2.4h` wall-clock). | Chấm điểm 12-level WRMSSE cho `M2` vs `M3` (`p*`) trên 3 Fold CV; kiểm tra Forecast Bias % theo từng ngành hàng. | **Sync cuối Tuần 1 (21:00):** Chốt `p*` tối ưu từ CV! |

### 6.3. Lịch trình Chi tiết Tuần 2 (Ngày 8–14)

| Ngày | TV1 (Ablation / M4 FE / Top-10 SKU) | TV2 (Ablation / Calib / M4 / Test) | TV3 (Eval / ETS / SHAP / Inventory / Viva) | Cổng / Sync |
| :---: | :--- | :--- | :--- | :--- |
| **N8** | Hỗ trợ cấu hình & chạy `A6 HOBBIES` shard trên Colab; đối chứng `test_future_sentinel` trên `horizon_shift ∈ {7,14,21,28}`. | Chạy **Ablations:** `A1` (`M2-Min` w/ pre-release F2) + `A2` (`M2-Min` trimmed F1+F2) + **`A6` `HOBBIES` Cross-Store Pooling** (`~1.4–1.9h` wall-clock trên 3 phiên Colab). | Tổng hợp bảng Ablation `A0..A4` + `A6` vào CSV; kiểm thử `statsmodels` ETS 24 chuỗi L1–L5 (`~20–30s`/split). | **21:00:** Kiểm tra bảng số liệu CV trước ngày Gate 2. |
| **N9** | Chạy test `build_store_features(..., horizon_shift=7/14/21/28)` trên `CA_1` đo tốc độ sẵn sàng cho M4. | Chạy **High-Precision F2 Calibration @ `lr=0.05`** cho cả `M2` & `M3(p*)` (`~1.2–1.8h` trên 3 phiên Colab) $\to$ chốt **`frozen_test_iterations.json`**! | Chạy **`M4c` ETS Macro Diagnostic** trên L1–L5; tổng hợp báo cáo chuẩn bị Gate 2; kiểm tra tốc độ thực đo cho ngưỡng Gate 2. | **★ GATE 2 (21:30 — GO/NO-GO M4):** Khóa `M0–M3`, `frozen_test_iterations`, chốt M4 & tag `gate-2`. |
| **N10** | *(Nếu M4 GO):* Hỗ trợ shard train `M4a` trên Colab; hoàn thiện bản nháp `docs/sections/tv1_data_eda_fe.md`. | **Chạy `M4a` Direct-4-Week** (`40` models @ `lr=0.08` trên Fold 2 [`~1.4–2.0h` trên 3 Colab], hoặc `CA_1` 3F nếu GO-Lite); *(nếu Tier 3: bật GPU `T4 15 GB` chạy `M4b` XGBoost CUDA)*. | Chấm `M4a` (so sai số `W1–W2` vs `W3–W4` trên 12-level WRMSSE); khóa **1 Champion Model** từ CV để mở cửa Locked Test ngày N11. | **21:00:** Khóa vĩnh viễn Champion & cấu hình Test! |
| **N11** | Kiểm chứng `build_store_features(cutoff=1913)` 100% clean; tiếp tục viết `tv1_data_eda_fe.md` + Slide phần 1–2. | **LOCKED TEST RUN (ĐÚNG 1 LẦN, `valid_sets=None`!):** Refit `M0/M1`, `M2 (lr=0.05)`, `M3 (lr=0.05)`, `M4a (lr=0.08)` trên `d_1..1913` $\to$ dự báo **`d_1914..1941`** (`~2.5–3.5h` trên 3 Colab + Drive checkpoint); ghi `run_manifest.json`. | Chấm **1 lần Locked Test 12-Lv WRMSSE**; chạy **SHAP `20k` (`pred_contrib=True`)** + **Sliced Error 4D**; gửi danh sách **Top-10 SKU lỗi** sang TV1. | **21:00:** Đóng băng vĩnh viễn `outputs/preds_test_frozen/`. Cấm sửa model! |
| **N12** | Vẽ biểu đồ **Top-10 SKU Lifecycle** (chứng minh OOS/giảm giá/lễ); hoàn tất `tv1_data_eda_fe.md` & Slide P1–2. | Hoàn thiện `NB 04` (`SKIP_IF_CACHED=True`), viết `docs/sections/tv2_modeling_ablation.md` & Slide P3–4. | Chạy **Inventory Simulation 6 kịch bản** trên Locked Test + Fixed-$\sigma$ Decomposition; chạy sạch `NB 05` xuất **`outputs/summary.json`** cuối cùng; ghép `docs/final_report.md`. | **21:00:** Khóa 100% số liệu `summary.json` & hình ảnh PNG. |
| **N13** | Clean Run-All kiểm chéo `NB 01, 02, 03` (`<5` phút); review báo cáo của TV2/TV3. | Clean Run-All kiểm chéo `NB 04` (`SKIP_IF_CACHED=True` + live 30s `CA_1` spot-check); review báo cáo TV1/TV3. | Chạy `NB 05` live + `pytest -q` (`100% PASS`) + **`verify_submission.py`** (`0` sai lệch `summary.json`, HTTP 200 URLs); chốt `final_report.md` & Slide tổng. | **★ GATE 3 (21:30 — FINAL FREEZE):** Chấm Rubric (`>= 90/100`), tag `gate-3-final`. |
| **N14** | Ôn kỹ phần trả lời Vấn đáp **Q1, Q2, Q3** & kiểm tra `README.md`. | Ôn kỹ phần trả lời Vấn đáp **Q4, Q5, Q6, Q7**. | Chủ trì **Mock Viva 30 phút** (15p trình bày + 15p hỏi xoáy Q1–Q10); sửa lỗi trình bày nhỏ cuối cùng và niêm phong gói nộp bài. | **HOÀN TẤT & NGHIỆM THU NỘP BÀI.** |

### 6.4. Ngân sách Thời gian Tính toán trên Google Colab (`Days 1–14`)

*Quy chuẩn ước lượng cho Colab (`[CALC]` — đóng số thực đo tại `UNV-05` Ngày 1–2): Trên **Colab Free `2 vCPU`** chậm hơn `~2.5–3.5x` so với `12C` local (`~55–85p` cho 10 cửa hàng @ `lr=0.08`), nhưng khi chia **3 phiên Colab Free song song** (`CA_1..3` [TV1], `CA_4,TX_1..3` [TV2], `WI_1..3` [TV3], lưu Per-Store Checkpoint về Google Drive chung), wall-clock giảm còn **`~22–35p`/lượt** (`~1.0–1.5h/ngày` từ N6–11) và chống mất dữ liệu khi timeout `90p`/`12h`. (Cột tham chiếu `12C` giữ lại để đối chiếu lý thuyết).*

| Giai đoạn | Tác vụ chạy mô hình | Số model | `lr` | Đỉnh RSS | **3 Colab Free Song Song (`2 vCPU x 3`, est.)** | **Colab Pro (`4–8 vCPU`) / Kaggle (`4 vCPU`)** | **Tham chiếu `12C` (1 / 3 máy)** |
| :--- | :--- | ---: | :--- | :---: | ---: | ---: | ---: |
| **D1–5** | `prep` + `M0/M1a` + `CA_1` Smoke + `M1b Ridge` + Dry-run | `32` | `0.08` / Sklearn | `<= 2.3 GB` | `~1.0–1.3h` | `~0.8–1.0h` | `0.70h` / `0.45h` |
| **D6** | `M2-Full` (`A3`: L2, 3 Fold CV) | `30` | `0.08` | `<= 2.3 GB` | `~1.1–1.5h` | `~1.5–2.2h` | `1.15h` / `0.45h` |
| **D7** | `M3` `p`-sweep (F2: `p=1.1,1.2,1.3`) + `M3(p*)` (F1, F3) | `50` | `0.08` | `<= 2.3 GB` | `~1.8–2.4h` | `~2.5–3.5h` | `2.00h` / `0.80h` |
| **D8** | Ablations `A1` (F2) + `A2` (F1, F2) + `A6 HOBBIES` (F2) | `41` | `0.08` | `<= 3.8 GB` | `~1.4–1.9h` | `~2.0–2.8h` | `1.56h` / `0.65h` |
| **D9** | Calibrate F2 `M2` & `M3(p*)` @ `lr=0.05` + ETS L1–L5 | `20` | `0.05` | `<= 2.3 GB` | `~1.2–1.8h` | `~2.0–2.8h` | `1.53h` / `0.62h` |
| **D10** | `M4a` Direct-4W F2 (**GO-Full**: `40`m; **GO-Lite**: `CA_1` 3F `12`m) | `40` *(12)* | `0.08` | `<= 2.3 GB` | `~1.4–2.0h` *(0.8h)* | `~2.2–3.0h` *(0.7h)* | `1.67h` / `0.65h` |
| **D11** | **Locked Test Refit (`valid_sets=None`)**: `M0/M1` + `M2` + `M3` + `M4a` | `60` *(20)* | Frozen `iter` | `<= 2.3 GB` | `~2.5–3.5h` *(1.5h)* | `~4.0–5.5h` *(2.2h)* | `3.22h` / `1.27h` |
| **D11–14** | 12-Lv Eval + SHAP `20k` + Inv + Spot-check | `1` | `seed=42` | `<= 2.3 GB` | `~0.6h` | `~0.5h` | `0.33h` / `0.33h` |
| **TỔNG** | **GO-Full** *(chạy êm bằng 3 Colab Free + Drive Checkpoint)* | **`274`** | **Two-Tier** | **`<= 3.8 GB`** | **`~11.0–15.0h`** | **`~15.5–21.3h`** | **`12.16h` / `5.22h`** |
| **TỔNG** | **GO-Lite** *(M4a trên `CA_1` 3F; `M3` Champion 10 cửa hàng)* | **`206`** | **Two-Tier** | **`<= 3.8 GB`** | **`~8.8–11.8h`** | **`~12.2–16.7h`** | **`9.22h` / `4.32h`** |

### 6.5. Tiêu chí Đậu/Trượt 4 Hard Quality Gates & Smoke Gate `CA_1`

| Cổng | Thời điểm | Điều kiện Bắt buộc để `PASS` | Phản ứng nếu `FAIL` / Quyết định nhánh |
| :---: | :---: | :--- | :--- |
| **Gate 0** | Tối **N2** | `colab_env_snapshot.json` + `UNV-01,04,05,07,08` hoàn tất; 10 `base_by_store/` trên Drive/cache (0 `pl.Categorical`); `FeatureContract v1` khóa; `wrmsse_assets.npz` + `feval` (`0.337ms`) + `6/6` `test_wrmsse.py` PASS; parity 3 phiên Colab `<= 1e-5`. | Dừng mở rộng; sửa lỗi phiên bản/Drive sync trước sáng N3. |
| **Gate 1** | Tối **N5** | `features.py` pass `test_future_sentinel` 100%; `UNV-03,06` đóng; 4 hình EDA xong; `M0` & `M1` đủ 3 Fold CV 12-level WRMSSE; dry-run 10 cửa hàng `0` OOM (`RSS <= 3.5 GB`). | Chuyển bớt shard sang Kaggle Notebook (`30 GB RAM, 4 vCPU`) hoặc bật `--isolate-stores`. |
| **Gate 2** | Tối **N9** *(21:30)* | Đủ 3F CV `M0–M3` + `A0..A4, A6` + `M4c` ETS + `frozen_test_iterations.json` (`lr=0.05`) đã commit; `M3` thắng rõ `M0–M2`. | **Ngưỡng chuẩn hóa Colab tại Gate 2:**<br>• **GO-Full M4a (`40`m):** Xong đúng `21:30 N9` VÀ 10-store F2 @ `lr=0.08` **`<= 45 phút` (3 Colab song song)** hoặc **`<= 35 phút` (Pro/Kaggle)** & `RSS <= 3.5 GB`.<br>• **GO-Lite M4a (`CA_1` 3F):** Nếu chậm hơn hoặc trễ `< 12h`.<br>• **NO-GO (Cắt M4):** Nếu trễ quá `12:00 N10` $\to$ khóa `M3` làm Champion. |
| **Gate 3** | Tối **N13–14** | Locked Test chạy 1 lần (`valid_sets=None`, `run_manifest.json`); SHAP `20k` + Sliced Error + Top-10 SKU + 6-scen Inventory xong; `NB 01,02,03,05` chạy sống + `NB 04` cached/spot-check; `pytest` & `verify_submission.py` PASS `100%`; Rubric `>= 90/100`; xong Mock Viva. | Chỉ sửa trình bày/văn bản ngày N14; **cấm chạy lại mô hình trên Test**. |

**5 Kiểm tra của Smoke Gate `CA_1` trên Colab (Ngày 3):** `(G1)` Peak RSS (`psutil`/`VmHWM`) `<= 3.5 GB` (`--isolate-stores` / `max_bin=63` nếu `>3.5 GB`), `(G2)` Polars FE `<= 15s`, `(G3)` 100 cây LGBM `<= 180s` trên Colab Free `2 vCPU` (`<= 60s` trên Pro/Kaggle `>=4 vCPU`), `(G4)` `test_future_sentinel` PASS + 4-Level `CA_1` WRMSSE thắng `sNaive >= 10%`, `(G5)` Bảo vệ lịch trình M4.

---

## Phần 7: Bộ 6 Thẻ Bước Chuẩn 5 Trường (6 Step Cards)

### Tuần 1 — Card 1 (TV1): Polars ETL, Bộ nhớ Colab `12.7 GB`, On-the-Fly FE & 4 Biểu đồ EDA (`N1–N7`)
- **Mục tiêu:** Giải quyết bài toán `59.2M` dòng không OOM trên Google Colab (`12.7 GB` Free) bằng PA 3 (`base_by_store/` lưu Drive + cache `/content/work_cache/`), bàn giao nhanh để không ai phải chờ, hoàn thiện 5 nhóm đặc trưng chống rò rỉ (`FeatureContract v1`) và 4 biểu đồ EDA định hướng mô hình.
- **Lý thuyết nền tảng:** `polars >= 1.0` chuẩn hóa `.unpivot()` thay `.melt()`, còn `pl.Categorical` làm sập C++ trong `lightgbm 4.x` nên bắt buộc dùng `Int16/Int8`. Cắt dòng trước mở bán (`wm_yr_wk < release`) bỏ `~19.3%` số `0` giả (`UNV-02`). Toàn bộ thống kê giá phải tính nhân quả (`.expanding()` + trailing `4w/52w` để tránh lỗi rò rỉ tương lai của `kyakovlev`), rolling phải `.shift(horizon_shift)` và encoding phải giới hạn `d <= cutoff_d`.
- **Hành động cụ thể:** *(1)* N1–2 chạy bootstrap `"polars>=1.0" shap`, `day1_probe.py` xuất `colab_env_snapshot.json` & đóng `UNV-01,04,05,07`, chạy `prep.py` xuất 10 `base_by_store/*.parquet` + `category_maps.json` lên Drive/cache; *(2)* N3–4 hoàn thành `features.py` (5 nhóm: `lags >= H` + `lag_364`, shifted rolling `7/14/28/56`, calendar/SNAP/`is_christmas`, causal price, fold-bounded `enc_*` & sparsity) có cờ ablation; *(3)* N5–7 chạy `eda_plots.py --sbc-audit` (`UNV-03`) sinh 4 hình PNG và chạy sạch `NB 01–03`.
- **Đầu vào:** `sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv`, `configs/project.yaml`, `configs/features.yaml`.
- **Đầu ra:** `colab_env_snapshot.json`, `unv_probe_report.json`, `category_maps.json`, 10 `base_by_store/*.parquet`, `src/features.py` vượt qua `test_future_sentinel`, 4 hình EDA PNG, `NB 01–03`.

### Tuần 1 — Card 2 (TV2): Temporal CV, Baselines `M0/M1` & Model Ladder PA 3 `M2–M3` (`N1–N7`)
- **Mục tiêu:** Thiết lập 3 Fold CV theo trục thời gian, chạy đủ `M0/M1` trên `30,490` chuỗi, vượt qua Smoke Gate `CA_1` ở N3 và huấn luyện hoàn chỉnh PA 3 `M2 (L2)` và `M3 (Tweedie p*)` trên 3 Fold CV (có Drive Per-Store Checkpoint chống mất phiên Colab).
- **Lý thuyết nền tảng:** Expanding-Window CV gồm Fold 1 (`d_1858..1885`, có Ngày Nhuận `d_1858` & Easter `d_1885`), Fold 2 (`d_1886..1913`), và Fold 3 cùng mùa 52 tuần (`d_1550..1577`). Với `~90%` chuỗi gián đoạn (SBC), `L2` dễ dự báo âm và lệch bởi ngày đột biến; `objective='tweedie'` (Compound Poisson–Gamma, `boost_from_average=True` khởi tạo đúng `log(mean(y))` trên LightGBM `4.x`, nhanh hơn `2.28x`) vừa không bao giờ âm vừa khớp kỳ vọng WRMSSE.
- **Hành động cụ thể:** *(1)* N1–2 viết `splits.py` và `baselines.py` (`M0a sNaive m=7`, `M0b MA-28`, `M1a Croston/SBA` NumPy `~9s`); *(2)* N3–4 nạp `/content/work_cache/base_by_store/` + `make_store_wrmsse_feval()` chạy Smoke Gate `CA_1` (`num_threads=-1`, `callbacks=[early_stopping(50)]`), sau đó chạy `M1b Ridge` 10 cửa hàng $\times$ 3F; *(3)* N5–7 dry-run 10 cửa hàng (`--isolate-stores`) rồi chạy full PA 3 `M2` và `M3` (`p ∈ {1.1, 1.2, 1.3}` trên F2, `p*` trên F1 & F3) ở `lr=0.08` qua 3 phiên Colab song song.
- **Đầu vào:** `sales_train_evaluation.csv`, `base_by_store/*.parquet`, `build_store_features()`, `make_store_wrmsse_feval()`, `configs/lgbm_params.yaml`.
- **Đầu ra:** Dự báo chuẩn `outputs/predictions/{M0,M1,M2,M3}_{fold}.parquet` (`30,490 x 28`, `float32 >= 0`), log `runtime_ram_log.csv`.

### Tuần 1 — Card 3 (TV3): 12-Level WRMSSE Engine, Bộ `pytest` Anti-Leakage & Khung Inventory/SHAP (`N1–N7`)
- **Mục tiêu:** Tự chủ 100% từ Ngày 1 bằng CSV gốc để xây bộ chấm `12-level WRMSSE` (`51ms`) và `4-level Store feval` (`0.337ms`) cho TV2, phủ kín bộ test tự động chống rò rỉ và dựng xong khung SHAP + Inventory ngay trong Tuần 1.
- **Lý thuyết nền tảng:** Cộng gộp qua `S` `(42840, 30490)` trước rồi mới cắt số `0` đầu tại `first_nonzero_sale_day_t0` riêng cho từng chuỗi (khác `release_wm_yr_wk`!). Mỗi tầng chiếm `1/12` trọng số theo doanh thu USD 28 ngày cuối Train (`5` tầng L1–L5 chiếm `41.7%`). Bảo vệ `0 * inf = NaN` và tránh lỗi cắt âm/trần giả tạo.
- **Hành động cụ thể:** *(1)* N1–2 hoàn thành `metrics.py`, `wrmsse_assets.npz`, `make_store_wrmsse_feval()` (bàn giao TV2 trước N3), và `6/6` `test_wrmsse.py` (kèm Linear Ramp `16.5981926727`); *(2)* N3–4 viết `test_data_contract.py`, `test_future_sentinel`, `test_lgbm_api_compat.py` và xây `inventory_sim.py` (dùng `ceil` + $h_{\text{daily}} = c_s/(7r)$) chạy thử trên `M0`; *(3)* N5–7 chấm `M0/M1/M2/M3` 3F CV và test `explain_and_error.py` (`pred_contrib=True` `20k` + $\exp(\phi)$) trên model `CA_1`.
- **Đầu vào:** 3 file CSV gốc, dự báo và model `CA_1` từ TV2, `configs/eval_inventory.yaml`.
- **Đầu ra:** `src/metrics.py`, `wrmsse_assets.npz`, 4 file `tests/test_*.py` PASS `100%` (`<15s`), `src/inventory_sim.py`, `src/explain_and_error.py`, bảng CV `M0–M3`.

---

### Tuần 2 — Card 4 (TV1): Hỗ trợ Ablation, Chẩn đoán Top-10 SKU Stockout & Báo cáo Dữ liệu (`N8–N14`)
- **Mục tiêu:** Cung cấp cấu hình sạch cho Ablation `A1/A2/A6` và nâng cấp M4, phân tích trực quan nguyên nhân lỗi trên Top-10 SKU xấu nhất và hoàn tất phần Dữ liệu/FE/EDA trong Báo cáo & Slide.
- **Lý thuyết nền tảng:** Cô lập từng yếu tố (*pre-release trim*, *exogenous Price/SNAP*, *Cross-Store Pooling `HOBBIES`*) chứng minh giá trị khoa học thay vì chạy hộp đen. Khi không có cột `inventory`, chuỗi ngày `0` kéo dài đột ngột khi giá không đổi là chỉ dấu nhận diện *stockout*.
- **Hành động cụ thể:** *(1)* N8–9 kiểm tra `test_future_sentinel` cho `horizon_shift ∈ {7,14,21,28}` trên `CA_1`, hỗ trợ chạy shard nếu chia 3 máy; *(2)* N10–11 đảm bảo `build_store_features(cutoff=1913)` không rò rỉ cho Locked Test; *(3)* N12–14 nhận Top-10 SKU lỗi từ TV3 vẽ đồ thị `Actual vs Pred vs Sell Price`, viết `docs/sections/tv1_data_eda_fe.md`, Slide P1–2, chạy Clean Run-All `NB 01–03` và luyện Vấn đáp Q1–Q3.
- **Đầu vào:** `src/features.py`, danh sách Top-10 SKU lỗi từ TV3.
- **Đầu ra:** Hình chẩn đoán Top-10 SKU, `docs/sections/tv1_data_eda_fe.md`, Slide P1–2, `NB 01–03` chạy sạch.

### Tuần 2 — Card 5 (TV2): Ablation, Khóa `best_iteration` Gate 2, Nâng cấp M4 & Locked Test 1 Lần (`N8–N14`)
- **Mục tiêu:** Hoàn tất toàn bộ bằng chứng Ablation (`A1, A2, A6`), hiệu chuẩn `lr=0.05` trên Fold 2 để khóa số vòng cây trước khi chạm Test, triển khai `M4a` theo Gate 2, thực thi Locked Test đúng 1 lần (`valid_sets=None`) và hoàn thiện phần Mô hình.
- **Lý thuyết nền tảng:** Chạy early stopping trên `d_1914..1941` là rò rỉ tập Test. Vì vậy số vòng cây tối ưu phải được khóa từ Fold 2 tại đúng `learning_rate` tương ứng (`frozen_test_iterations.json`) trước Gate 2, và ngày N11 bắt buộc `valid_sets=None`. Direct-4-Week (`lag >= 7/14/21/28`) giải quyết điểm mù 27 ngày gần nhất của Direct-28 mà không tạo drift cộng dồn như Recursive.
- **Hành động cụ thể:** *(1)* N8 chạy `A1`, `A2` và `A6 HOBBIES` Cross-Store Pooling; *(2)* N9 chạy `M2` & `M3(p*)` trên Fold 2 @ `lr=0.05` xuất `frozen_test_iterations.json` chốt Gate 2; *(3)* N10 chạy `M4a` (40 mô hình Fold 2 @ `lr=0.08` nếu GO-Full, hoặc `CA_1` 3F nếu GO-Lite; + `M4b` XGBoost CUDA nếu Tier 3); *(4)* N11–14 refit trên `d_1..1913` (`valid_sets=None`) dự báo Locked Test 1 lần + ghi `run_manifest.json`, hoàn thiện `NB 04`, viết `tv2_modeling_ablation.md`, Slide P3–4 và luyện Vấn đáp Q4–Q7.
- **Đầu vào:** `base_by_store/`, `build_store_features()`, `make_store_wrmsse_feval()`, phán quyết Gate 2.
- **Đầu ra:** Kết quả `A1–A6` & `M4`, `frozen_test_iterations.json`, `outputs/preds_test_frozen/` + `run_manifest.json`, `NB 04`, `tv2_modeling_ablation.md`.

### Tuần 2 — Card 6 (TV3): `M4c` ETS, Locked Test Eval, SHAP `20k`, Inventory 6 Kịch bản & Kiểm toán (`N8–N14`)
- **Mục tiêu:** Chủ trì kiểm soát chất lượng Gate 2 & Gate 3, chạy `M4c` ETS vĩ mô L1–L5, chấm Locked Test 1 lần, giải thích log-link SHAP, mô phỏng tồn kho đã vá lỗi, khóa `summary.json` không sai lệch và dẫn dắt Mock Viva.
- **Lý thuyết nền tảng:** `TreeSHAP` dưới Tweedie trả về $\phi$ trong không gian $\log(\mathbb{E}[Y|X])$, nên $\exp(\phi)$ là hệ số nhân nhu cầu. Mô phỏng tồn kho dùng `ceil` và $h_{\text{daily}} = c_s/(7r)$ đảm bảo nhất quán đơn vị giữa $L=3$ và $L=7$, phản ánh đúng *Over-Stocking Illusion* ở hàng bán chậm.
- **Hành động cụ thể:** *(1)* N8–10 tổng hợp Ablation CSV, chạy `M4c` ETS (`statsmodels`, `17.4s`), chấm `M4a` (W1–W4) và khóa 1 Champion; *(2)* N11–12 chấm Locked Test 1 lần, chạy `20k` `pred_contrib=True` SHAP (L3 weighted + SNAP Heatmap + W1→W4 shift), Sliced Error 4D (gửi Top-10 SKU sang TV1), và Inventory Sim 6 kịch bản + Fixed-$\sigma$ Decomposition; chạy sạch `NB 05` xuất `outputs/summary.json`; *(3)* N13–14 ghép `docs/final_report.md` & Slide, chạy `pytest` + `verify_submission.py`, chấm Rubric và chủ trì Mock Viva 30 phút.
- **Đầu vào:** Predictions & `.txt` Champion từ TV2, hình EDA & Top-10 SKU từ TV1, các file `tv1/2_*.md`.
- **Đầu ra:** `outputs/summary.json`, toàn bộ hình SHAP / Sliced Error / Inventory Pareto, `NB 05`, log `verify_submission.py` PASS, `docs/final_report.md`, Slide tổng & biên bản Mock Viva.

---

## Phần 8: Kế Hoạch Dự Phòng, Thang Cắt Phạm Vi An Toàn & Sổ `UNV-01..UNV-08`

### 8.1. 3 Tầng Bàn giao (`MVP` vs `Target` vs `A+ Stretch`)

| Tầng | Mục tiêu | Thành phần bắt buộc |
| :--- | :---: | :--- |
| **Tier 1 — MVP (Cấm cắt)** | **A- / A** | Full **10-Store PA 3** Direct-28 `M0` (`sNaive`, `MA-28`) $\to$ `M1` (`Croston/SBA`, `Ridge`) $\to$ `M2` (L2) $\to$ `M3` (Tweedie $p^*$) tối thiểu trên `F1, F2` + Locked Test `d_1914..1941`; đủ 12-level WRMSSE; Ablation `A0..A4`; 4 hình EDA; `20k` SHAP; Sliced Error 4D + Top-10 SKU; Inventory 6 kịch bản; `pytest` + `summary.json` khớp 100%. |
| **Tier 2 — Target (Mặc định 14 ngày)** | **A / A+** | Toàn bộ Tier 1 **+** **Fold 3 YoY (`d_1550..1577`)** **+** **`A6 HOBBIES` Cross-Store Pooling** **+** **`M4c` ETS L1–L5 Diagnostic** **+** **`M4a` Direct-4-Week** (10 cửa hàng trên F2+Test nếu đạt Gate 2, hoặc `CA_1` 3F nếu GO-Lite). |
| **Tier 3 — Stretch (Vượt tiến độ)** | **A+** | Toàn bộ Tier 2 **+** **`M4b` 10-Store XGBoost Hist Tweedie (`device='cuda'` trên Colab `T4 15 GB`)** + CV-gated L3 calibration (chỉ bật nếu Gate 2 hoàn thành sớm tối N8). |

### 8.2. Thang Cắt Giảm An Toàn & Bus-Factor = 2 (`XREF-G04` — ĐÃ ĐẢO NGƯỢC LỖI PA 3 $\to$ PA 2)

> [!CAUTION]
> **Tuyệt đối KHÔNG rơi từ PA 3 về PA 2 trên Colab Free (`12.7 GB` RAM)!** PA 2 ngốn `6.8–11.5 GB` RSS (xác suất OOM `60–99%`), trong khi PA 3 chỉ ngốn `1.5–2.3 GB`. Nếu thiếu RAM hoặc chậm `2 vCPU`/ngắt phiên Colab, cắt chính xác theo thứ tự sau:
1. **Cắt #1:** Bỏ Tier 3 (`M4b` XGBoost & L3 calibration).
2. **Cắt #2:** Thu gọn `M4a` Direct-4-Week từ 10 cửa hàng xuống **GO-Lite (`CA_1` 3F)** hoặc cắt hẳn `M4a` giữ vững `M3` Direct-28 10 cửa hàng.
3. **Cắt #3:** Chạy `A1/A2` chỉ trên Fold 2; chạy Fold 3 chỉ cho `M0a` và Champion `M3` (hoặc dùng post-FE slice `d >= 710` **chỉ cho `M4a`** nếu chậm `2 vCPU` — **không bao giờ cắt `d >= 1000` cho `M2/M3`**).
4. **Cắt #4 (Colab Free quá chậm / cạn quota GPU / tràn RAM):** *(a)* Kéo tức thì nhánh làm việc / `main` sang **Kaggle Notebook (`30 GB RAM`, `4 vCPU`, gắn sẵn dataset M5 không cần tải lại!)**; *(b)* Nếu vẫn cần giảm RAM cực hạn: giữ PA 3 bật `--isolate-stores` + `max_bin: 63` + `histogram_pool_size: 256` hoặc phân mảnh **`store x cat` (30 vòng, `< 1.0 GB` RSS — đúng tầng `2-2` của `YJ_STU`!)**; *(c)* Phương án cuối cùng mới dùng **PA 1 (`CA_1`, 4-level WRMSSE)** kèm mục *Scoping Disclosure*.
- **Bus-Factor = 2 (Dự phòng 48h nếu 1 người vắng):** Vắng TV1 $\to$ TV2 phụ trách `features.py`, TV3 phụ trách `eda_plots.py`; Vắng TV2 $\to$ TV1 chạy `train_lgbm.py` trên Colab qua CLI, TV3 chạy `baselines.py`; Vắng TV3 $\to$ TV1 chạy `pytest` & `verify_submission.py`, TV2 chạy `metrics.py` & `inventory_sim.py`.

### 8.3. Sổ Đăng ký Thông số Chưa Xác Thực (`UNV-01..UNV-08` — Đóng bằng `day1_probe.py` ở Gate 0–1)

| ID | Nội dung cần kiểm chứng trên CSV / Colab thật | Lệnh kiểm tra & Khẳng định cứng | Ngưỡng kỳ vọng | Chủ trì / Gate |
| :---: | :--- | :--- | :--- | :--- |
| **`UNV-01`** | Đủ 3 file CSV chuẩn (`evaluation`, KHÔNG nhầm `validation`) | `day1_probe.py --check-raw`: assert shape `(30490, 1947)`, `(1969, 14)`, `(6841121, 4)`, 0 trùng ID. | Khớp tuyệt đối (`~325 MB`) | **TV1** / Gate 0 |
| **`UNV-02`** | Số dòng chính xác sau cắt `pre-release` & thiếu giá giữa vòng đời | `prep.py --audit`: đếm `wm_yr_wk >= release` vs `sell_price.notna()`, log số dòng từng store & assert `(sales[price.isna()]==0).all()`. | Tổng `~47.74M` (`-19.3%`); `~4.55–4.95M`/store; `0` bán khi giá NaN | **TV1** / Gate 0 |
| **`UNV-03`** | Tỷ lệ 4 nhóm SBC & Pareto doanh thu USD trên `[t_{0,j}..1913]` | `eda_plots.py --sbc-audit`: tính `ADI`/`CV^2` sau cắt `0` đầu & tỷ trọng doanh thu 28 ngày `d_1886..1913`. | Intermittent+Lumpy `~85–92%` SKU | **TV1** / Gate 1 |
| **`UNV-04`** | Chỉ số `d` chính xác của ngày lễ, sụp Noel 25/12 & ngày SNAP từng bang | `day1_probe.py --check-calendar`: in `(d, date, event)` cho `Easter`, `MemorialDay`, `OrthodoxEaster`, `Christmas`, & tập ngày `snap_CA/TX/WI`. | `d_1885=Easter`, `d_1858=Feb 29`, `d_1920=May 1+OrthodoxEaster` | **TV1** / Gate 0 |
| **`UNV-05`** | Phiên bản Colab (`colab_env_snapshot.json`), tốc độ `prep`/FE/100t & đỉnh RSS `psutil`/`VmHWM` | `run_pipeline.py --stage smoke --stores CA_1`: log phiên bản gói, số vCPU, RSS `psutil`/`VmHWM`, runtime `prep`, FE, 100 cây LGBM (`num_threads=-1`) & GPU `T4`. | `FE<=15s`, `100t<=180s` (Free `2 vCPU`), `RSS<=3.5 GB` | **TV1+2** / Gate 0 |
| **`UNV-06`** | Điểm `sNaive` 3F CV & bộ đếm ngoại lệ mẫu số WRMSSE (`S_i=0, w_i>0`) | `pytest tests/test_wrmsse.py` + `metrics.py --audit-snaive-cv`: log điểm `sNaive` F1/F2/F3 (kiểm chứng nhảy vọt Fold 2!) & `n_edge`. | `6/6` PASS; `n_edge == 0` ở F1, F2, Test | **TV3** / Gate 0–1 |
| **`UNV-07`** | Phân bố `sell_price` & kiểm tra không `NaN`/`Inf` của FE giá nhân quả | `day1_probe.py --check-prices` + `pytest tests/test_features_no_leakage.py`: assert `test_future_sentinel` & `0` NaN/Inf sau release. | `100%` PASS, `0` NaN/Inf | **TV1+3** / Gate 0–1 |
| **`UNV-08`** | Tái lập chéo giữa 3 phiên Colab của TV1, TV2 & TV3 (`requirements_colab.txt`) | Cả 3 chạy `smoke --stores CA_1`: so checksum dòng `CA_1.parquet` & 4-Level WRMSSE (`seed=42`, `deterministic=true`). | Lệch `<= 1e-5` giữa 3 phiên (mở khóa shard 3 Colab!) | **Cả 3** / Gate 0 |

---

## Phần 9: Rubric Tự Kiểm Tra 100 Điểm & 10 Câu Hỏi Vấn Đáp

### 9.1. Rubric Tự Kiểm Tra Đề Xuất Bởi Nhóm (*Team-Proposed Self-Check Rubric*)

> [!NOTE]
> **Tuyên bố nguồn gốc bắt buộc:** Thang điểm 100 dưới đây là **Team-Proposed Self-Check Rubric** do nhóm tự thiết kế để nghiệm thu tại Gate 3 (ngưỡng đạt: **`>= 90 / 100`** và không phần nào dưới `75%`), **không phải** rubric chính thức của giảng viên hay cuộc thi Kaggle.

**2 Cổng Pass/Fail Bắt buộc (Trượt 1 cổng = Chưa đạt chuẩn nộp):**
- **PF-1 (Zero Leakage & Locked Test):** Pass `100%` `test_future_sentinel` (Direct-28 & `W1..W4`), `frozen_test_iterations.json` khóa từ Gate 2, Day 11 Locked Test chạy đúng 1 lần với `valid_sets=None` (`run_manifest.json`), `0` Magic Multiplier trên Test.
- **PF-2 (Reproducibility & Anti-Hallucination):** `pytest -q` PASS `100%`, `NB 01, 02, 03, 05` chạy sạch từ đầu đến cuối + `NB 04` kiểm chứng cache + spot-check `CA_1` (`seed=42`), `verify_submission.py` báo `0` sai lệch giữa Báo cáo/Slide và `outputs/summary.json`, `0` URL chết.

| Nhóm tiêu chí | Điểm tối đa | Yêu cầu định lượng đã chuẩn hóa sau kiểm định chéo |
| :--- | :---: | :--- |
| **1. Dữ liệu, Bộ nhớ & EDA (`D1–D3`)** | **20** | Polars `.unpivot()`, `Int16/Int8` `category_maps.json` (0 `pl.Categorical`/`float16`), `base_by_store/` (`~350 MB`), on-the-fly FE (`~1.5s/store`, `lag_364`, causal expanding price), `UNV-01..08` đóng, đủ 4 biểu đồ EDA chuẩn mực (`D1=8, D2=6, D3=6`). |
| **2. Thước đo, CV & Chống Rò rỉ (`M1–M3`)** | **25** | `metrics.py` CSR `51ms` + `6/6` unit test giải tích (Linear Ramp `16.5981926727`) + 4-Level Store WRMSSE `feval` (`0.337ms`); 3F Expanding CV + giải thích đủ 4 bẫy lịch (Easter F2 `sNaive`, Leap Day, Memorial Day F3, Orthodox+SNAP); báo cáo đủ WRMSSE/RMSE/WAPE/Bias % (`M1=10, M2=8, M3=7`). |
| **3. Model Ladder, PA 3 & Ablation (`L1–L3`)** | **25** | `M0` (`sNaive m=7`, `MA-28`) $\to$ `M1` (`Croston/SBA`, `Ridge`) $\to$ `M2` (L2) $\to$ `M3` (Tweedie `p*`, `boost_from_average=True`) $\to$ `M4a` (Direct-4W); bảng Ablation `A0..A5` + `A6 HOBBIES` Cross-Store Pooling + `M4c` ETS L1–L5 (`statsmodels`); không dùng `catboost`/`statsforecast`/`sNaive_28` (`L1=9, L2=9, L3=7`). |
| **4. SHAP, Sliced Error & Inventory (`B1–B3`)** | **20** | `20k` `pred_contrib=True` SHAP (Tweedie log-link $\exp(\phi)$ lift, L3 weighted, State-SNAP Heatmap, W1 $\to$ W4 shift); Sliced Error 4 chiều + Top-10 SKU stockout forensics; Inventory Sim 6 kịch bản (`ceil`, $h_{\text{daily}} = c_s/(7r)$, OOF CV $\hat{\sigma}$, Fixed-$\sigma$ Decomp, phân tích Over-Stocking Illusion) (`B1=7, B2=6, B3=7`). |
| **5. Báo cáo, Liêm chính & Vấn đáp (`R1–R2`)** | **10** | Bảng Provenance tách bạch ý tưởng Kaggle vs tự cài đặt, phân biệt `d_1914..1941` vs `d_1942..1969` (*IJF* 2022), khớp 100% `summary.json`, hoàn thành Mock Viva 3 người (`R1=5, R2=5`). |

### 9.2. 10 Câu Hỏi Vấn Đáp Trọng Tâm (`TV1`: Q1–3 | `TV2`: Q4–7 | `TV3`: Q8–10)

| # | Câu hỏi phản biện của Giảng viên | Tóm tắt lập luận chuẩn điểm tối đa (đã tích hợp kiểm định V1+V2) | Chính / Phụ |
| :-: | :--- | :--- | :---: |
| **Q1** | Tại sao phải cắt bỏ giai đoạn `pre-release` và đâu là khác biệt giữa `release_wm_yr_wk` với `t_{0,i}`? | `~19.3%` ô đầu bảng là số `0` chưa mở bán làm loãng cây và sai mẫu số. `release_wm_yr_wk` (tuần đầu có giá) dùng lọc dòng Train; `t_{0,i}` (ngày đầu `sales > 0` sau khi gộp theo từng tầng) dùng tính mẫu số WRMSSE — tách riêng 2 biến giúp không đưa chuỗi `0-0` vào mẫu số RMSSE. | **TV1** / TV3 |
| **Q2** | Vì sao chọn PA 3 thay vì PA 2 trên Google Colab (`12.7 GB` RAM), và nhóm đã fix 6 vấn đề API/Hiệu năng nào để chạy mượt trên Colab? | Trên Colab Free (`~12.7 GB` RAM, `~10.5–11.2 GB` khả dụng), PA 2 ngốn `6.8–11.5 GB` RSS (OOM 60–99%) và làm gãy lịch sử Fold 3; PA 3 chỉ tốn `1.5–2.3 GB`/cửa hàng. Nhóm đã fix đủ 6 vấn đề: *(1)* `.unpivot()` cho `polars >= 1.0`, *(2)* `Int16/Int8` thay `pl.Categorical` (chặn crash C++ LightGBM), *(3)* `callbacks=[...]` cho `lightgbm 4.x`, *(4)* `num_threads=-1` + đo RAM `psutil`/`VmHWM` + chạy 3 phiên Colab song song & GPU `T4 15 GB` cho XGBoost, *(5)* `boost_from_average=True`, *(6)* code Pandas CoW-safe (`observed=True`, không `inplace=True`) + Per-Store Drive Checkpoint & `/content/work_cache/`. | **TV1** / TV2 |
| **Q3** | Nhóm phát hiện lỗi rò rỉ dữ liệu nào trong kernel `kyakovlev` / `YJ_STU` và chứng minh hệ thống sạch rò rỉ bằng cách nào? | Trích xuất trực tiếp `A1/1. preprocessing.py` L272–299 (`transform('max'/'mean'/'std')` và `price_momentum_m/y` dùng giá tương lai đến 2016) + L552 che mỗi `d > 1913` gây rò rỉ CV. Nhóm sửa bằng `.expanding()` + fold-bounded `enc_*` và chứng minh cơ học qua `test_future_sentinel` (phá `sales`/`sell_price` tương lai thành `999999.0` $\to$ ma trận `X` giống hệt từng bit ở Direct-28 & `W1..W4`). | **TV1** / TV3 |
| **Q4** | Tại sao dùng `objective='tweedie'` ($p \approx 1.1$) thay L2/MAE, và vì sao bật `boost_from_average=True` trên `lightgbm 4.x` của Colab? | Hơn `90%` chuỗi là Intermittent/Lumpy (SBC): L2 dự báo số âm và lệch do outlier; MAE tối ưu median nên dự báo toàn `0`. Tweedie (Compound Poisson–Gamma, hàm liên kết mũ $\hat{\mu}>0$) khớp đúng kỳ vọng $\mathbb{E}[Y|X]$ của WRMSSE. Trên toàn dòng `lightgbm 4.x`, `boost_from_average=True` đã tự khởi tạo đúng `log(mean(y))` nên hội tụ nhanh hơn **`2.28x`** so với thiết lập lỗi thời `False` năm 2020. | **TV2** / TV1 |
| **Q5** | Vì sao chọn Direct-28 và nâng cấp Direct-4-Week thay cho Recursive cuốn chiếu? | Recursive tạo sai số cộng dồn (drift) qua 28 bước, chậm gấp `28x` và dễ lỗi covariate shift trên `lag_1`. Direct-28 không drift; Direct-4-Week (`lag >= 7/14/21/28`) khôi phục đà bán hàng ngắn hạn cho Tuần 1–2 mà chỉ cần 4 khối mô hình sạch. | **TV2** / TV1 |
| **Q6** | Chia 10 cửa hàng (PA 3) có làm mất học chéo không, và Hạng 2 `Matthias` thực chất đã xử lý tầng tổng hợp như thế nào? | Đo trực tiếp bằng **Ablation `A6 HOBBIES`** (1 mô hình Global `5,650` chuỗi vs 10 lát cắt cửa hàng) thay vì đoán mò. Đính chính `Matthias` (`0.52816`, khác đội #3 `mf`): không nhân dự báo với N-BEATS và không dùng Magic Multiplier chỉnh mò Test — chỉ dùng N-BEATS L1–L5 làm chẩn đoán chọn 5 bộ LGBM bất đối xứng; nhóm khóa `valid_sets=None` trên Test với `frozen_test_iterations.json`. | **TV2** / TV3 |
| **Q7** | Thiết kế 3 Fold CV của nhóm đối phó thế nào với ngày nhuận và cạm bẫy lễ Tết 2015–2016? | Fold 3 (`d_1550..1577`) đối xứng đúng `364` ngày = `52` tuần với Test (`d_1914..1941`). Phân tích 4 bẫy: *(1)* Ngày nhuận `2016-02-29` (`d_1858`) buộc dùng `lag_364` (cấm `lag_365`); *(2)* Easter 2016 (`d_1885`) nằm ở F28 của Fold 1 và đầu độc `sNaive` của Fold 2 (lặp 4 Chủ Nhật liên tiếp); *(3)* Memorial Day tràn cuối tuần vào Fold 3 (`d_1576..1577`); *(4)* `OrthodoxEaster` trùng ngày `SNAP` 1/5 (`d_1920`) ở Locked Test. | **TV2** / TV3 |
| **Q8** | Vì sao L1–L5 chiếm `41.7%` WRMSSE, và early stopping trong PA 3 dùng thước đo gì? | 12 tầng chia đều `1/12` trọng số nên 5 tầng vĩ mô L1–L5 chiếm `5/12 = 41.7%` (giải thích vì sao `Matthias` hạng #2 dù chỉ #48 ở L12 — được nhóm kiểm chứng bằng `statsmodels` ETS L1–L5 `17.4s`). Trong vòng lặp PA 3 từng cửa hàng, dùng **4-Level Store WRMSSE `feval`** (`L3+L8+L9+L12`, `3,060` chuỗi, `0.337 ms/round`) kiểm soát cả bias cấp cửa hàng, rồi ghép 10 cửa hàng chấm **12-Level WRMSSE (`51ms`)**. | **TV3** / TV2 |
| **Q9** | Cách đọc SHAP dưới hàm liên kết Tweedie, và điểm Locked Test có so thẳng với `0.5204` (*IJF* 2022) được không? | `pred_contrib=True` của Tweedie nằm trong không gian log-margin ($\hat{Y} = e^{\phi_0}\prod e^{\phi_m}$), nên $\exp(\phi)$ là **hệ số nhân nhu cầu** (bất biến quy mô cửa hàng để gộp theo trọng số USD L3 và kiểm chứng State-SNAP Heatmap). **Không so thẳng** số tuyệt đối với `0.5204` vì *IJF* chấm `d_1942..1969` (Private) còn đồ án chấm `d_1914..1941` (Locked Test); phải so % vượt `sNaive`/`Croston` trên cùng khung ngày. | **TV3** / TV1 |
| **Q10** | Mô hình tồn kho chuyển WRMSSE ra USD như thế nào, và nhóm đã tránh bẫy làm tròn/đơn vị nào trên hàng bán chậm? | Mô phỏng Order-Up-To mất doanh số trên 28 ngày Test với $L \in \{3,7\}$, $c_s = 0.25 p$, **$h_{\text{daily}} = c_s / (7r)$** (bất biến theo $L$, tránh nghịch lý $L=7$ rẻ hơn $L=3$), **dùng `ceil`** (tránh `round` cắt `S_t=0` trên `59.2%` SKU siêu chậm làm sập Fill Rate), $\hat{\sigma}_{j,M}$ tính ngoài mẫu từ CV, và báo cáo Pareto Cost-vs-Fill-Rate theo SBC để chỉ ra *Over-Stocking Illusion* của `sNaive`/L2. | **TV3** / TV2 |
