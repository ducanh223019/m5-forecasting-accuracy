# M5 Forecasting – Accuracy: Store-Partitioned LightGBM & Inventory Capstone

[![CI](https://github.com/ducanh223019/m5-forecasting-accuracy/actions/workflows/ci.yml/badge.svg)](https://github.com/ducanh223019/m5-forecasting-accuracy/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Stage](https://img.shields.io/badge/stage-Day%200%20Blueprint%20%26%20Plan-informational)

> **Tóm tắt điều hành:** Đồ án nhóm 3 thành viên (14 ngày) giải bài toán dự báo nhu cầu bán lẻ đa cấp **Kaggle M5 Forecasting – Accuracy** (`30,490` chuỗi đáy / `42,840` chuỗi qua `12` tầng phân cấp dưới thước đo **WRMSSE**), thiết kế chuyên biệt để chạy mượt trên **Google Colab Free (`~12.7 GB` RAM, `2 vCPU`, `GPU T4 15 GB`)** với kiến trúc **PA 3 (phân mảnh 10 cửa hàng, Polars `>=1.0` + LightGBM `4.x` + Google Drive Per-Store Checkpoint)** và **Hybrid `A6 HOBBIES` Cross-Store Pooling Ablation**. Tài liệu này ở trạng thái **Day 0 (Planning & Architecture First)** — toàn bộ khung kỹ thuật, ADRs, bản kiểm toán chéo 19 điểm và Smoke CI đã khóa trước khi bắt đầu code Ngày 1.

---

## 1. Kiến trúc Hệ thống (PA 3 trên Google Colab)

```mermaid
flowchart LR
    Raw["Kaggle CSV (~325 MB, /content/work_cache/)"] -->|"Polars .unpivot() [TV1]"| Base["base_by_store/*.parquet + category_maps.json (Int16/Int8)"]
    Raw -->|"Sparse CSR init [TV3]"| Assets["wrmsse_assets.npz (42,840 x 30,490) + 4-Lv Store feval"]
    Base -->|"Polars On-the-Fly FE (d <= cutoff)"| Train["PA 3 Loop 10 Cua Hang + Drive Checkpoint [TV2]"]
    Assets -->|"4-Lv Store feval (L3+L8+L9+L12)"| Train
    Train -->|"Stitch 10 stores (30,490 x 28, Float32 >= 0)"| Stitch["outputs/predictions/{exp}_{fold}.parquet"]
    Stitch -->|"12-Lv WRMSSE + 20k SHAP + 6-Scen Inventory [TV3]"| Truth["outputs/summary.json + outputs/figures/*.png"]
```

---

## 2. Quickstart (Google Colab & Local Dev)

### Chạy trên Google Colab (Bảo toàn CUDA/NumPy wheels sẵn có)
Cell 1 trong các notebook Colab dùng cờ `--no-deps --no-build-isolation` để cài gói `m5_forecasting` mà không ghi đè wheel hệ thống của Colab:

```python
!git clone https://github.com/ducanh223019/m5-forecasting-accuracy.git
%cd m5-forecasting-accuracy
!git checkout feat/tv1-data-fe  # Doi sang feat/tv2-modeling hoac feat/tv3-eval-qa tuy thanh vien
!pip install -q -r requirements_colab.txt
!pip install -q --no-deps --no-build-isolation -e .
```

### Phát triển & Kiểm thử Cục bộ (Zero-Data CI Mirror)

```bash
pip install -e ".[dev]"
pre-commit install
ruff check .
ruff format --check .
pytest -q
```

---

## 3. Cấu trúc Repository & Điều hướng Tài liệu

| Đường dẫn | Vai trò | Tài liệu liên kết |
| :--- | :--- | :--- |
| **`docs/plan/`** | Khung kiến trúc dự án, 6 quy tắc API/hiệu năng Colab, đặc tả WRMSSE/CV/Model Ladder/SHAP/Inventory, lịch 14 ngày, 6 Step Cards, `UNV-01..08`, Rubric & 10 câu Vấn đáp | [m5_project_framework_and_2week_plan.md](docs/plan/m5_project_framework_and_2week_plan.md) |
| **`docs/audit/`** | Biên bản phân bổ 2-Wave 6-Subagent & Sổ đối chiếu kiểm định chéo 19 điểm (`XREF-T01..T08`, `XREF-G01..G08`, `XREF-C01..C03`) | [m5_subagent_cross_verification_audit.md](docs/audit/m5_subagent_cross_verification_audit.md) |
| **`docs/adr/`** | Nhật ký Quyết định Kiến trúc (MADR): PA 3 vs PA 2 trên Colab, LightGBM `4.x` + Polars `Int16/Int8`, Temporal CV + WRMSSE + Inventory fixes | [docs/adr/README.md](docs/adr/README.md) |
| **`configs/`** | 4 tệp YAML tách rời chủ sở hữu (`project.yaml`, `features.yaml`, `lgbm_params.yaml`, `eval_inventory.yaml`) | [configs/lgbm_params.yaml](configs/lgbm_params.yaml) |
| **`src/m5_forecasting/`** | Gói Python cài đặt chuẩn PEP 621 (hiện ở mức Day 0 stub trước khi triển khai Ngày 1–14) | [src/m5_forecasting/__init__.py](src/m5_forecasting/__init__.py) |
| **`tests/`** | Kiểm thử `pytest` không cần dữ liệu thật (`test_smoke.py` Day 0 xanh CI ngay từ Commit #1) | [tests/test_smoke.py](tests/test_smoke.py) |
| **`data_raw/`** | Hướng dẫn tải 3 tệp CSV M5 từ Kaggle (gitignored hoàn toàn) | [data_raw/README.md](data_raw/README.md) |
| **`CONTRIBUTING.md`** | Quy trình Git 3 nhánh (`feat/tv1-data-fe`, `feat/tv2-modeling`, `feat/tv3-eval-qa` → `main`), Conventional Commits & checklist PR | [CONTRIBUTING.md](CONTRIBUTING.md) |

---

## 4. Lộ trình 14 Ngày & Phân công Đều 3 Thành viên (`33.3% / 33.3% / 33.3%`)

| Mốc | Thời điểm | Trạng thái | Mục tiêu & Cổng Nghiệm thu |
| :--- | :---: | :---: | :--- |
| **Day 0** | Ngày 0 | ✅ Hoàn tất | Khởi tạo repo chuẩn ML, tài liệu Plan Colab, Audit 20 XREF, 3 ADRs, 4 YAML khóa, 3 nhánh thành viên & Green Smoke CI |
| **Gate 0** | Tối Ngày 2 | ⬜ Chờ triển khai | Tải 3 CSV chuẩn, đóng `UNV-01,04,05,07,08` (`colab_env_snapshot.json`), 10 `base_by_store/`, `wrmsse_assets.npz`, `feval` (`<2 ms`) |
| **Gate 1** | Tối Ngày 5 | ⬜ Chờ triển khai | Hoàn thiện `features.py` + `test_future_sentinel` 100% PASS, 4 biểu đồ EDA, chấm đủ `M0` & `M1` trên 3 Fold CV |
| **Gate 2** | Tối Ngày 9 | ⬜ Chờ triển khai | Hoàn tất `M2` (L2) vs `M3` (Tweedie) + Ablation `A0..A4, A6` + `M4c` ETS + khóa `frozen_test_iterations.json` + GO/NO-GO `M4a` |
| **Gate 3** | Tối Ngày 13–14 | ⬜ Chờ triển khai | Locked Test `d_1914..1941` chạy **1 lần** (`valid_sets=None`), `20k` SHAP, Sliced Error 4D, Inventory 6 kịch bản, `summary.json`, Mock Viva |

- **TV1 — `feat/tv1-data-fe` (`33.3%` / `39.0h` = `19.5h` W1 + `19.5h` W2):** Data, Colab Drive↔`/content/work_cache/` bootstrap helper (`config.py`), Polars `.unpivot()` ETL, On-the-Fly Causal FE, chuẩn bị slice `A6 HOBBIES`, 4 biểu đồ EDA, shard Colab `CA_1..CA_3` & Top-10 SKU stockout forensics.
- **TV2 — `feat/tv2-modeling` (`33.3%` / `39.0h` = `19.5h` W1 + `19.5h` W2):** Temporal CV (`splits.py`), Baselines (`sNaive`, `MA-28`, `Croston/SBA`, `Ridge`), PA 3 LightGBM Tweedie (`train_lgbm.py`), Day 9 calibration (`frozen_test_iterations.json`), M4 Direct-4-Week, shard Colab `CA_4, TX_1..TX_3` & Locked Test 1-time refit.
- **TV3 — `feat/tv3-eval-qa` (`33.3%` / `39.0h` = `19.5h` W1 + `19.5h` W2):** 12-Level WRMSSE + 4-Level Store `feval`, toàn bộ `pytest` chống rò rỉ, `run_pipeline.py`, `M4c` `statsmodels` L1–L5 ETS, shard Colab `WI_1..WI_3`, `20k` SHAP, Inventory Sim 6 kịch bản & tích hợp báo cáo/Mock Viva.

---

## 5. Nguồn Tham khảo & Bản quyền

- **Chuẩn mực cuộc thi & Benchmark chính thức:** [Mcompetitions/M5-methods](https://github.com/Mcompetitions/M5-methods), Hạng 1 `YJ_STU` ([Kaggle #163684](https://www.kaggle.com/competitions/m5-forecasting-accuracy/discussion/163684)), Hạng 2 `Matthias` ([matthiasanderer/m5-accuracy-competition](https://github.com/matthiasanderer/m5-accuracy-competition), [Kaggle #164599](https://www.kaggle.com/competitions/m5-forecasting-accuracy/discussion/164599)), `kyakovlev` kernels ([Simple FE](https://www.kaggle.com/code/kyakovlev/m5-simple-fe)), và evaluator `m5a_eval.py` / `sibmike`.
- **Chuẩn cấu trúc Repo:** Tham khảo từ `drivendataorg/cookiecutter-data-science` (v2), `GokuMohandas/Made-With-ML`, `ashleve/lightning-hydra-template`, `microsoft/forecasting`, `Nixtla/statsforecast` & `unit8co/darts`.
- **Giấy phép:** Mã nguồn phát hành theo [MIT License](LICENSE). Dữ liệu Walmart M5 thuộc bản quyền cuộc thi Kaggle và tuân theo điều khoản sử dụng của Kaggle (không lưu trữ trong repository).
