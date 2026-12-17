---
status: Đã chấp thuận
date: 2026-12-16
decision-makers: TV1, TV2, TV3
---

# ADR-003: CV Mở rộng theo Thời gian, `feval` 4 tầng theo Cửa hàng, Khóa `best_iteration` & Vá lỗi Tồn kho

## Bối cảnh và Bài toán
Kiểm toán đối kháng Đợt 1–2 phát hiện rò rỉ giá tương lai trong kernel `kyakovlev`, rò rỉ mã hóa mục tiêu (target encoding) giữa các fold CV trong `A1`, nguy cơ dùng dừng sớm (early stopping) trên tập Locked Test, 4 bẫy lịch giai đoạn 2015–2016, và 3 lỗi toán học trong mô phỏng tồn kho.

## Kết quả Quyết định và Hệ quả
1. **Chia tập CV & Lịch:** Khóa 3 Fold (`Fold 1: d_1858..1885`, `Fold 2: d_1886..1913`, `Fold 3 YoY: d_1550..1577`) + Locked Test (`d_1914..1941`). Dùng `lag_364` (cấm `lag_365` do Ngày Nhuận `2016-02-29`). Không so trực tiếp điểm số tuyệt đối với bảng xếp hạng *IJF* 2022 (`d_1942..1969`).
2. **Thước đo & Dừng sớm (Early Stopping):** Chấm điểm chính thức bằng **WRMSSE 12 tầng** (`42,840` chuỗi, tách `release_wm_yr_wk` khỏi `t_{0,i}`); dừng sớm nội bộ trong PA 3 dùng **`feval` WRMSSE 4 tầng theo Cửa hàng** (`L3+L8+L9+L12`, `3,060` chuỗi).
3. **Chống rò rỉ dữ liệu:** Đặc trưng giá tính hoàn toàn nhân quả bằng `.expanding()` + cửa sổ trượt quá khứ `4w/52w`; bộ mã hóa chỉ khớp trên `d <= cutoff_d`; kiểm thử tự động bằng `test_future_sentinel`. Locked Test Ngày 11 dùng `frozen_test_iterations.json` (đã khóa tại Gate 2) và **`valid_sets=None`**.
4. **Mô phỏng Tồn kho:** Dùng làm tròn lên `ceil` (thay cho `round`), khóa $h_{\text{daily}} = c_s / (7 \cdot r)$ bất biến theo thời gian giao hàng $L$, ước lượng độ lệch chuẩn $\hat{\sigma}$ từ OOF CV, và báo cáo đường cong Pareto theo nhóm SBC.

## Xác nhận & Kiểm chứng
- `configs/eval_inventory.yaml` và `tests/test_smoke.py` được khóa ngay từ Ngày 0; `tests/test_wrmsse.py` & `tests/test_features_no_leakage.py` hoàn thiện ở Gate 0–1.
