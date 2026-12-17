---
status: Đã chấp thuận
date: 2026-12-16
decision-makers: TV1, TV2, TV3
---

# ADR-002: Hợp đồng `Polars Int16/Int8` cho `LightGBM 4.x`, `boost_from_average=True` & Chống mất phiên Colab

## Bối cảnh và Bài toán
Các kernel Kaggle năm 2020 dùng Pandas `category`, `boost_from_average=False`, và tham số `early_stopping_rounds` trực tiếp trong hàm huấn luyện. Thử nghiệm thực tế trên `polars 2.2.0` + `lightgbm 4.7.0` + `pandas 3.1.1` kết hợp đối chiếu môi trường Google Colab đã phát hiện 6 lỗi API và hiệu năng nghiêm trọng.

## Kết quả Quyết định và Hệ quả
1. **Khởi tạo môi trường & `.unpivot()`:** `requirements_colab.txt` chỉ cài các gói bổ sung (`polars>=1.0`, `lightgbm>=4.3`, `shap`, `pyyaml`, `psutil`) nhằm bảo toàn các gói biên dịch CUDA/NumPy sẵn có của Colab; dùng `.unpivot()` thay `.melt()`.
2. **Cấm truyền `pl.Categorical` vào LightGBM:** `pl.Categorical` gây lỗi sập ở tầng C++ (`Unsupported Arrow type: dictionary`). Toàn bộ biến phân loại được ánh xạ qua `data_processed/category_maps.json` sang `Int16`/`Int8`.
3. **API `LightGBM 4.x`:** Bắt buộc dùng `callbacks=[lgb.early_stopping(...), ...]` và khóa `boost_from_average: true` (hội tụ nhanh hơn `2.28x` trên dữ liệu gián đoạn).
4. **Tự động nhận diện phần cứng & Bộ nhớ đệm:** Dùng `num_threads: -1`, đo RAM Linux qua `psutil`/`VmHWM`, đọc ghi tốc độ cao qua `/content/work_cache/` và lưu Checkpoint từng cửa hàng lên Google Drive.
5. **An toàn Copy-on-Write trên Pandas:** Viết gán qua `.loc[...]`, cấm `inplace=True`, luôn truyền `observed=True`.

## Xác nhận & Kiểm chứng
- `configs/features.yaml` & `configs/lgbm_params.yaml` khóa các cờ bất biến.
- `tests/test_lgbm_api_compat.py` (Ngày 3) kiểm chứng `callbacks`, `Int16/Int8`, `.unpivot()`, và `boost_from_average=True` trực tiếp trên Colab.
