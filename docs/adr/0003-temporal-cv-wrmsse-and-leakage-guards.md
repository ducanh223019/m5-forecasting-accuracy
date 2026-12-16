---
status: Accepted
date: 2026-12-16
decision-makers: TV1, TV2, TV3
---

# ADR-003: Temporal Expanding CV, 4-Level Store `feval`, Khóa `best_iteration` & Vá lỗi Tồn kho

## Context and Problem Statement
Kiểm toán đối kháng Wave 1–2 phát hiện rò rỉ giá tương lai trong `kyakovlev`, rò rỉ CV encoding trong `A1`, nguy cơ early stopping trên Locked Test, 4 bẫy lịch 2015–2016, và 3 lỗi toán học trong mô phỏng tồn kho.

## Decision Outcome and Consequences
1. **CV & Lịch:** Khóa 3 Fold (`Fold 1: d_1858..1885`, `Fold 2: d_1886..1913`, `Fold 3 YoY: d_1550..1577`) + Locked Test (`d_1914..1941`). Dùng `lag_364` (cấm `lag_365` do Ngày Nhuận `2016-02-29`). Không so trực tiếp số tuyệt đối với bảng điểm *IJF* 2022 (`d_1942..1969`).
2. **Thước đo & Early Stopping:** Chấm chính thức bằng **12-Level WRMSSE** (`42,840` chuỗi, tách `release_wm_yr_wk` khỏi `t_{0,i}`); early stopping nội bộ PA 3 dùng **4-Level Store WRMSSE `feval`** (`L3+L8+L9+L12`, `3,060` chuỗi).
3. **Chống rò rỉ:** Giá tính nhân quả bằng `.expanding()` + trailing `4w/52w`; encoding fit trên `d <= cutoff_d`; kiểm thử tự động bằng `test_future_sentinel`. Locked Test Ngày 11 dùng `frozen_test_iterations.json` (khóa tại Gate 2) và **`valid_sets=None`**.
4. **Mô phỏng Tồn kho:** Dùng `ceil` (thay `round`), khóa $h_{\text{daily}} = c_s / (7 \cdot r)$ bất biến theo $L$, ước lượng $\hat{\sigma}$ từ OOF CV, và báo cáo Pareto theo nhóm SBC.

## Confirmation
- `configs/eval_inventory.yaml` và `tests/test_smoke.py` khóa ngay từ Day 0; `tests/test_wrmsse.py` & `tests/test_features_no_leakage.py` hoàn thiện ở Gate 0–1.
