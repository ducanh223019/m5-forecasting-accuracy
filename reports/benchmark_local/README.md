# Thời gian huấn luyện và suy luận (đo đồng bộ trên một máy)

Tạo bằng `python -m m5_forecasting.benchmark`; bảng gốc là các file `benchmark_*.csv` trong thư mục này. Kết quả gốc của TV2 (`models/`, `reports/experiments.csv`) được giữ nguyên. Máy đo: `AMD Ryzen 7 7840H  w/ Radeon 780M Graphics` (16 luồng), 31,3 GB RAM, **mọi mô hình chỉ dùng CPU**, ngày 25/12/2026.

| Mô hình | Train 5 fold (s) | RAM đỉnh (MB) | 1 SKU × 28 ngày, p50 / p95 (ms) | 30.490 SKU × 28 ngày, p50 / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| Seasonal Naive (`E00`) | 7,1 | 3.321,0 | 0,0052 / 0,0057 | 1,5 / 1,6 |
| LightGBM Tweedie baseline (`E01`) | 1.243,1 | 6.590,0 | 0,4994 / 0,8746 | 1.672,8 / 1.733,8 |
| XGBoost Tweedie (`E08`) | 3.058,6 | 24.057,0 | 0,3743 / 0,5824 | 510,0 / 573,8 |
| LightGBM đã tune (`E09`) | 1.645,6 | 16.157,0 | 0,4640 / 0,7625 | 2.239,6 / 2.276,8 |
| Ensemble (`E10`), đầu-cuối | 4.815,9 | 24.057,0 | 0,9949 / 1,1971 | 2.797,2 / 2.827,2 |

- **Phạm vi thời gian huấn luyện:** dựng đặc trưng, huấn luyện, dự báo và chấm điểm 5 fold; không gồm nạp CSV. `E10` đầu-cuối = `E08` (3.058,6 s) + `E09` (1.645,6 s) + bước blend `E10` (111,7 s), chưa tính bước tìm siêu tham số Optuna.
- **Thời gian từng fold (CPU):**
  - `E01`: `[238,6; 252,7; 247,9; 248,2; 255,0]` s (`best_iterations`: `[199, 200, 200, 200, 200]`)
  - `E08`: `[830,7; 552,6; 476,9; 464,2; 731,4]` s (`best_iterations`: `[499, 250, 198, 180, 352]`)
  - `E09`: `[326,9; 316,7; 349,9; 253,8; 397,1]` s (`best_iterations`: `[250, 227, 199, 76, 228]`)
- **Ngưỡng 2.700 s:** `E00` (7,1 s), `E01` (1.243,1 s) và `E09` (1.645,6 s) đạt; `E08` (3.058,6 s, ~51,0 phút) và `E10` đầu-cuối (4.815,9 s, ~80,3 phút) vượt ngưỡng 2.700 s khi train hoàn toàn trên CPU.
- **Phạm vi thời gian suy luận:** chỉ tính lệnh dự báo khi đặc trưng đã sẵn trong RAM, dùng mô hình fold 4 đã lưu. Một SKU chạy 1 luồng (lặp 300 lần); toàn bộ 30.490 SKU chạy 16 luồng. Cả bốn mô hình có học đều dưới ngưỡng 100 ms cho một SKU. Độ lệch tuyệt đối lớn nhất so với OOF đã lưu (`max_abs_diff_vs_saved_oof`): `E01` = `3,81e-6`, `E08` = `7,63e-6`, `E09` = `6,60e-6`.
- **Chuẩn bị khi mở ứng dụng** (một lần, trung vị 3 lượt): nạp dữ liệu `7,712 s` (min `7,594`, max `9,122`), dựng đặc trưng `16,813 s` (min `16,012`, max `19,361`), nạp mô hình `E08` `0,012 s` (min `0,010`, max `0,149`).
- **Ngưỡng RAM:** RAM đỉnh ở đây lấy mức đỉnh do hệ điều hành ghi (gồm cả nạp dữ liệu), nên cao hơn cách lấy mẫu rời rạc trong `experiments.csv`.
  - **Máy cục bộ (`<= 24.576 MB` / 24 GB):** toàn bộ mô hình đều đạt, kể cả `E08` (24.057,0 MB, còn dư ~519 MB). Lưu ý `E08` (24.057,0 MB) và `E09` (16.157,0 MB) đều vượt mức 12.288 MB nên cần cấu hình RAM >= 24 GB khi chạy cục bộ.
  - **Colab High-RAM (`<= 51.200 MB`, `> 50 GB`):** toàn bộ mô hình đều đạt với biên độ lớn (`E08` ~47,0%, `E09` ~31,6% ngưỡng 51.200 MB).
- **Độ chính xác lấy theo mô hình đã lưu của TV2 (`experiments.csv`), không theo lượt đo này.** Train lại khớp chính xác WRMSSE ở `E00` (`1,123518`), `E01` (`0,849603`), `E10` (`0,664970`) và gần như trùng khớp ở `E09` (`0,680824` so với `0,680717`). `E08` lệch nhẹ giữa CPU và GPU gốc: CPU `0,670704`, GPU `0,668277`.
- **Giới hạn của phép đo:** mỗi mô hình chỉ huấn luyện một lượt trong điều kiện máy có vài tiến trình nền. Toàn bộ 5 cấu hình (`E00`, `E01`, `E08`, `E09`, `E10`) đều đo trên cùng một CPU và hoàn tất liền mạch trong một lượt, không có rollback hay OOM.

## So với lượt chạy gốc của TV2

Lượt gốc chạy `E08` trên GPU và lấy mẫu RAM theo cách khác, nên hai cột chỉ để tham khảo, không dùng để so phần cứng.

| Mô hình | Train gốc (s) | Train đo lại, CPU (s) | RAM gốc (MB) | RAM đo lại (MB) |
| :--- | :---: | :---: | :---: | :---: |
| `E00` | 9,8 | 7,1 | 1.537 | 3.321,0 |
| `E01` | 2.000,5 | 1.243,1 | 6.329 | 6.590,0 |
| `E08` | 595,6 (GPU) | 3.058,6 | 13.579 | 24.057,0 |
| `E09` | 2.263,9 | 1.645,6 | 11.092 | 16.157,0 |
| `E10`, chỉ bước blend | 106,9 | 111,7 | 1.675 | 4.337,0 |

## Các file

| File | Nội dung |
| :--- | :--- |
| `benchmark_train.csv` | Thời gian train, RAM đỉnh, WRMSSE train lại, thời gian từng fold |
| `benchmark_inference.csv` | Thời gian dự báo cho 1 SKU và toàn bộ SKU |
| `benchmark_preparation.csv` | Thời gian nạp dữ liệu, dựng đặc trưng, nạp mô hình |

## Chạy lại

```bash
python -m m5_forecasting.benchmark --inference
python -m m5_forecasting.benchmark --train E08   # E00, E01, E08, E09, E10; chạy từng mô hình một
```
