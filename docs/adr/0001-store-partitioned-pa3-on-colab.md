---
status: Accepted
date: 2026-12-16
decision-makers: TV1, TV2, TV3
---

# ADR-001: Phân mảnh 10 Cửa hàng (PA 3) + Hybrid `HOBBIES` Ablation thay PA 2 Global trên Google Colab

## Context and Problem Statement
Bảng dài M5 (`sales_train_evaluation.csv`, `30,490` chuỗi $\times$ `1,941` ngày) tạo `59.18M` dòng thô (`~47.74M` dòng sau cắt `pre-release`). Trên Google Colab Free (`~12.7 GB` RAM, `~10.5–11.2 GB` khả dụng, `2 vCPU`, ngắt phiên sau `90p` idle / `12h`), huấn luyện 1 mô hình Global dù đã cắt còn 2–2.5 năm (PA 2) vẫn có đỉnh RSS `6.8–11.5 GB`.

## Considered Options
1. **PA 2 (Global cắt `d_1000..d_1941`):** Giữ pooling liên cửa hàng, nhưng đỉnh RSS `6.8–8.5 GB` (Polars) / `8.5–11.5 GB` (Pandas) gây rủi ro OOM `60–99%` trên Colab Free và cắt mất lịch sử 4.24 năm trước Fold 3 YoY (`d_1550..1577`).
2. **PA 3 (Store-Partitioned 10 vòng lặp, giữ 100% `d_1..d_1941`) + `A6 HOBBIES` Ablation:** Đỉnh RSS mỗi cửa hàng chỉ `1.5–2.3 GB` (`0%` OOM), giữ trọn 100% 12 tầng WRMSSE (`42,840` chuỗi) và 5.4 năm lịch sử, tương đồng kiến trúc Hạng 1 `YJ_STU`, đồng thời cho phép lưu checkpoint Drive sau từng cửa hàng.

## Decision Outcome and Consequences
- Chọn **PA 3 + Hybrid `A6 HOBBIES` Cross-Store Pooling Ablation** (`<= 3.8 GB` RSS) để đo định lượng tác động pooling vs chuyên biệt hóa.
- Bù tốc độ `2 vCPU` Colab Free bằng chạy song song 3 phiên Colab của TV1/TV2/TV3 (`CA_1..3`, `CA_4+TX_1..3`, `WI_1..3`).
- Thang cắt dự phòng cấm rơi từ PA 3 về PA 2 trên máy/Colab ít RAM; ưu tiên Kaggle `30 GB` hoặc phân mảnh `store x cat` (`30` vòng, `< 1.0 GB` RSS).

## Confirmation
- `configs/project.yaml` khóa 10 cửa hàng & `history_cutoff_d: 1`.
- Smoke Gate `CA_1` (Ngày 3) xác nhận `psutil`/`VmHWM` Peak RSS `<= 3.5 GB`.
