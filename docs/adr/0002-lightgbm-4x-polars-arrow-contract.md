---
status: Accepted
date: 2026-12-16
decision-makers: TV1, TV2, TV3
---

# ADR-002: Hợp đồng `Polars Int16/Int8` cho `LightGBM 4.x`, `boost_from_average=True` & Chống mất phiên Colab

## Context and Problem Statement
Các kernel Kaggle 2020 dùng Pandas `category` và `boost_from_average=False`, `early_stopping_rounds` kwargs. Thử nghiệm thực tế trên `polars 2.2.0` + `lightgbm 4.7.0` + `pandas 3.1.1` và đối chiếu môi trường Google Colab phát hiện 6 lỗi API và hiệu năng nghiêm trọng.

## Decision Outcome and Consequences
1. **Bootstrap & `.unpivot()`:** `requirements_colab.txt` chỉ cài delta (`polars>=1.0`, `lightgbm>=4.3`, `shap`, `pyyaml`, `psutil`) nhằm bảo toàn CUDA/NumPy wheels của Colab; dùng `.unpivot()` thay `.melt()`.
2. **Cấm `pl.Categorical` vào LightGBM:** `pl.Categorical` gây crash C++ (`Unsupported Arrow type: dictionary`). Toàn bộ biến phân loại ánh xạ qua `data_processed/category_maps.json` sang `Int16`/`Int8`.
3. **`LightGBM 4.x` API:** Bắt buộc `callbacks=[lgb.early_stopping(...), ...]` và khóa `boost_from_average: true` (hội tụ nhanh hơn `2.28x` trên dữ liệu gián đoạn).
4. **Tự động phần cứng & Cache:** Dùng `num_threads: -1`, đo RAM Linux qua `psutil`/`VmHWM`, đọc ghi tốc độ cao qua `/content/work_cache/` và lưu Per-Store Checkpoint lên Drive.
5. **Pandas CoW-safe:** Viết `.loc[...]`, cấm `inplace=True`, luôn truyền `observed=True`.

## Confirmation
- `configs/features.yaml` & `configs/lgbm_params.yaml` khóa các cờ bất biến.
- `tests/test_lgbm_api_compat.py` (Ngày 3) kiểm chứng `callbacks`, `Int16/Int8`, `.unpivot()`, và `boost_from_average=True` trực tiếp trên Colab.
