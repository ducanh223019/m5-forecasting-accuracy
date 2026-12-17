# M5 Forecasting – Accuracy: Dự báo Nhu cầu LightGBM Phân mảnh Cửa hàng & Mô phỏng Tồn kho

[![CI](https://github.com/ducanh223019/m5-forecasting-accuracy/actions/workflows/ci.yml/badge.svg)](https://github.com/ducanh223019/m5-forecasting-accuracy/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Stage](https://img.shields.io/badge/stage-Day%200%20Blueprint%20%26%20Plan-informational)

> **Tóm tắt điều hành:** Đồ án nhóm 3 thành viên (14 ngày) giải bài toán dự báo nhu cầu bán lẻ đa cấp **Kaggle M5 Forecasting – Accuracy** (`30,490` chuỗi đáy / `42,840` chuỗi qua `12` tầng phân cấp dưới thước đo **WRMSSE**), thiết kế chuyên biệt để chạy mượt trên **Google Colab Free (`~12.7 GB` RAM, `2 vCPU`, `GPU T4 15 GB`)** với kiến trúc **PA 3 (phân mảnh 10 cửa hàng, Polars `>=1.0` + LightGBM `4.x` + Checkpoint từng cửa hàng trên Google Drive)** và **Thử nghiệm Bóc tách gộp liên cửa hàng `A6 HOBBIES` (Hybrid Cross-Store Pooling Ablation)**. Tài liệu này ở trạng thái **Ngày 0 (Thiết kế & Kiến trúc trước khi lập trình)** — toàn bộ khung kỹ thuật, ADRs, bản kiểm toán chéo 19 điểm và Smoke CI đã khóa trước khi bắt đầu triển khai Ngày 1.

---

## 1. Kiến trúc Hệ thống (PA 3 trên Google Colab)

```mermaid
flowchart LR
    Raw["CSV Kaggle (~325 MB, /content/work_cache/)"] -->|"Polars .unpivot() [TV1]"| Base["base_by_store/*.parquet + category_maps.json (Int16/Int8)"]
    Raw -->|"Khởi tạo Sparse CSR [TV3]"| Assets["wrmsse_assets.npz (42,840 x 30,490) + feval 4 tầng theo Cửa hàng"]
    Base -->|"Polars FE tại chỗ (d <= cutoff)"| Train["Vòng lặp PA 3 10 Cửa hàng + Checkpoint Drive [TV2]"]
    Assets -->|"feval 4 tầng theo Cửa hàng (L3+L8+L9+L12)"| Train
    Train -->|"Ghép 10 cửa hàng (30,490 x 28, Float32 >= 0)"| Stitch["outputs/predictions/{exp}_{fold}.parquet"]
    Stitch -->|"WRMSSE 12 tầng + 20k SHAP + Tồn kho 6 kịch bản [TV3]"| Truth["outputs/summary.json + outputs/figures/*.png"]
```

---

## 2. Khởi chạy nhanh (Google Colab & Phát triển Cục bộ)

### Chạy trên Google Colab (Bảo toàn các gói biên dịch CUDA/NumPy sẵn có)
Cell 1 trong các notebook Colab dùng cờ `--no-deps --no-build-isolation` để cài gói `m5_forecasting` mà không ghi đè wheel hệ thống của Colab:

```python
!git clone https://github.com/ducanh223019/m5-forecasting-accuracy.git
%cd m5-forecasting-accuracy
!git checkout feat/tv1-data-fe  # Đổi sang feat/tv2-modeling hoặc feat/tv3-eval-qa tùy thành viên
!pip install -q -r requirements_colab.txt
!pip install -q --no-deps --no-build-isolation -e .
```

### Phát triển & Kiểm thử Cục bộ (Bản sao CI không cần dữ liệu)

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
| **`docs/adr/`** | Nhật ký Quyết định Kiến trúc (MADR): PA 3 vs PA 2 trên Colab, LightGBM `4.x` + Polars `Int16/Int8`, CV theo thời gian + WRMSSE + vá lỗi Tồn kho | [docs/adr/README.md](docs/adr/README.md) |
| **`configs/`** | 4 tệp YAML tách rời chủ sở hữu (`project.yaml`, `features.yaml`, `lgbm_params.yaml`, `eval_inventory.yaml`) | [configs/lgbm_params.yaml](configs/lgbm_params.yaml) |
| **`src/m5_forecasting/`** | Gói Python cài đặt chuẩn PEP 621 (khởi tạo khung từ Ngày 0 cho lộ trình triển khai Ngày 1–14) | [src/m5_forecasting/__init__.py](src/m5_forecasting/__init__.py) |
| **`tests/`** | Kiểm thử `pytest` không cần dữ liệu thật (`test_smoke.py` Ngày 0 xanh CI ngay từ Commit #1) | [tests/test_smoke.py](tests/test_smoke.py) |
| **`data_raw/`** | Hướng dẫn tải 3 tệp CSV M5 từ Kaggle (bỏ qua hoàn toàn trong Git) | [data_raw/README.md](data_raw/README.md) |
| **`CONTRIBUTING.md`** | Quy trình Git 3 nhánh (`feat/tv1-data-fe`, `feat/tv2-modeling`, `feat/tv3-eval-qa` → `main`), chuẩn Conventional Commits & danh mục kiểm tra PR | [CONTRIBUTING.md](CONTRIBUTING.md) |

---

## 4. Lộ trình 14 Ngày & Phân công Đều 3 Thành viên (`33.3% / 33.3% / 33.3%`)

| Mốc | Thời điểm | Trạng thái | Mục tiêu & Cổng Nghiệm thu |
| :--- | :---: | :---: | :--- |
| **Ngày 0** | Ngày 0 | ✅ Hoàn tất | Khởi tạo repo chuẩn ML, tài liệu Kế hoạch Colab, Kiểm toán 20 XREF, 3 ADRs, 4 YAML khóa, 3 nhánh thành viên & Smoke CI xanh |
| **Gate 0** | Tối Ngày 2 | ⬜ Chờ triển khai | Tải 3 CSV chuẩn, đóng `UNV-01,04,05,07,08` (`colab_env_snapshot.json`), 10 `base_by_store/`, `wrmsse_assets.npz`, `feval` (`<2 ms`) |
| **Gate 1** | Tối Ngày 5 | ⬜ Chờ triển khai | Hoàn thiện `features.py` + `test_future_sentinel` đạt 100%, 4 biểu đồ EDA, chấm đủ `M0` & `M1` trên 3 Fold CV |
| **Gate 2** | Tối Ngày 9 | ⬜ Chờ triển khai | Hoàn tất `M2` (L2) vs `M3` (Tweedie) + Bóc tách `A0..A4, A6` + `M4c` ETS + khóa `frozen_test_iterations.json` + chốt GO/NO-GO `M4a` |
| **Gate 3** | Tối Ngày 13–14 | ⬜ Chờ triển khai | Locked Test `d_1914..1941` chạy **1 lần** (`valid_sets=None`), `20k` SHAP, phân tích sai số đa chiều 4D, Mô phỏng tồn kho 6 kịch bản, `summary.json`, diễn tập vấn đáp |

- **TV1 — `feat/tv1-data-fe` (`33.3%` / `39.0h` = `19.5h` Tuần 1 + `19.5h` Tuần 2):** Dữ liệu, tiện ích đồng bộ Colab Drive↔`/content/work_cache/` (`config.py`), ETL Polars `.unpivot()`, tạo đặc trưng nhân quả tại chỗ (On-the-Fly Causal FE), chuẩn bị lát cắt `A6 HOBBIES`, 4 biểu đồ EDA, phân mảnh Colab `CA_1..CA_3` & điều tra thiếu hàng Top-10 SKU.
- **TV2 — `feat/tv2-modeling` (`33.3%` / `39.0h` = `19.5h` Tuần 1 + `19.5h` Tuần 2):** Chia tập CV theo thời gian (`splits.py`), các mô hình nền (`sNaive`, `MA-28`, `Croston/SBA`, `Ridge`), LightGBM Tweedie PA 3 (`train_lgbm.py`), hiệu chỉnh Ngày 9 (`frozen_test_iterations.json`), M4 Direct-4-Week, phân mảnh Colab `CA_4, TX_1..TX_3` & huấn luyện lại 1 lần cho Locked Test.
- **TV3 — `feat/tv3-eval-qa` (`33.3%` / `39.0h` = `19.5h` Tuần 1 + `19.5h` Tuần 2):** Bộ tính WRMSSE 12 tầng + `feval` 4 tầng theo cửa hàng, toàn bộ `pytest` chống rò rỉ, `run_pipeline.py`, `M4c` `statsmodels` L1–L5 ETS, phân mảnh Colab `WI_1..WI_3`, `20k` SHAP, Mô phỏng tồn kho 6 kịch bản & tích hợp báo cáo/diễn tập vấn đáp.

---

## 5. Nguồn Tham khảo & Bản quyền

- **Chuẩn mực cuộc thi & Benchmark chính thức:** [Mcompetitions/M5-methods](https://github.com/Mcompetitions/M5-methods), Hạng 1 `YJ_STU` ([Kaggle #163684](https://www.kaggle.com/competitions/m5-forecasting-accuracy/discussion/163684)), Hạng 2 `Matthias` ([matthiasanderer/m5-accuracy-competition](https://github.com/matthiasanderer/m5-accuracy-competition), [Kaggle #164599](https://www.kaggle.com/competitions/m5-forecasting-accuracy/discussion/164599)), `kyakovlev` kernels ([Simple FE](https://www.kaggle.com/code/kyakovlev/m5-simple-fe)), và evaluator `m5a_eval.py` / `sibmike`.
- **Chuẩn cấu trúc Repo:** Tham khảo từ `drivendataorg/cookiecutter-data-science` (v2), `GokuMohandas/Made-With-ML`, `ashleve/lightning-hydra-template`, `microsoft/forecasting`, `Nixtla/statsforecast` & `unit8co/darts`.
- **Giấy phép:** Mã nguồn phát hành theo [MIT License](LICENSE). Dữ liệu Walmart M5 thuộc bản quyền cuộc thi Kaggle và tuân theo điều khoản sử dụng của Kaggle (không lưu trữ trong repository).
