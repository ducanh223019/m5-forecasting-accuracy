# Thời gian huấn luyện và suy luận (đo đồng bộ trên một máy)

Tạo bằng `python -m m5_forecasting.benchmark`; bảng gốc là các file `benchmark_*.csv` trong thư mục này. Kết quả gốc của TV2 (`models/`, `reports/experiments.csv`) được giữ nguyên. Máy đo: Intel Core i9-14900K (32 luồng), 30,6 GB RAM, **mọi mô hình chỉ dùng CPU**, ngày 25/12/2026.

| Mô hình | Train 5 fold (s) | RAM đỉnh (MB) | 1 SKU × 28 ngày, p50 / p95 (ms) | 30.490 SKU × 28 ngày, p50 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| Seasonal Naive (`E00`) | 4,7 | 4.016 | 0,002 / 0,003 | 0,3 |
| LightGBM Tweedie baseline (`E01`) | 883,6 | 7.441 | 0,18 / 0,21 | 467 |
| XGBoost Tweedie (`E08`) | 2.297,8 | 19.621 | 0,13 / 0,14 | 175 |
| LightGBM đã tune (`E09`) | 933,5 | 16.039 | 0,17 / 0,18 | 636 |
| Ensemble (`E10`), đầu-cuối | 3.270,9 | 19.621 | 0,38 / 0,42 | 861 |

- **Phạm vi thời gian huấn luyện:** dựng đặc trưng, huấn luyện, dự báo và chấm điểm 5 fold; không gồm nạp CSV. `E10` = `E08` + `E09` + 39,6 s bước blend, chưa tính bước tìm siêu tham số Optuna.
- **Ngưỡng 2.700 s:** `E01`, `E08`, `E09` đạt; `E10` đầu-cuối không đạt.
- **Phạm vi thời gian suy luận:** chỉ tính lệnh dự báo khi đặc trưng đã sẵn trong RAM, dùng mô hình fold 4 đã lưu. Một SKU chạy 1 luồng, lặp 300 lần; toàn bộ SKU chạy 32 luồng, lặp 10 lần. Cả bốn mô hình có học đều dưới ngưỡng 100 ms cho một SKU.
- **Chuẩn bị khi mở ứng dụng** (một lần, trung vị 3 lượt): nạp dữ liệu 5,5 s và dựng đặc trưng 12,5 s.
- **RAM đỉnh cao hơn `experiments.csv`** vì ở đây lấy mức đỉnh do hệ điều hành ghi, gồm cả nạp dữ liệu; lượt gốc của `E08` và `E09` chỉ lấy mẫu tại vài thời điểm. `E08` và `E09` đều vượt 12.288 MB, đạt mức 24.576 MB cho máy cục bộ.
- **Độ chính xác lấy theo mô hình đã lưu của TV2 (`experiments.csv`), không theo lượt đo này.** Train lại cho cùng WRMSSE ở `E00`, `E01` và gần như bằng ở `E09` (0,6808 so với 0,6807). `E08` lệch rõ hơn: CPU 0,6757, GPU 0,6683.
- **Giới hạn của phép đo:** mỗi mô hình chỉ huấn luyện một lượt, trong khi máy có vài tiến trình nền. `E08` bị dừng hai lần do gần hết RAM và chạy tiếp từ fold đã lưu; thời gian là tổng của 5 fold hoàn tất, có thể hơi cao vì thiếu RAM. Bảng đo đồng bộ trên `i9-14900K` được giữ nguyên toàn bộ (không ghi đè riêng dòng `E08` từ máy có CPU khác như `AMD Ryzen 7 7840H` với `18,5 GB` RAM trống < đỉnh `19,6 GB`, nhằm tránh làm sai lệch so sánh cùng phần cứng giữa 5 mô hình); các phép đo Peak RAM mới sau khi tối ưu bộ nhớ bằng streaming `QuantileDMatrix` đã được ghi nhận riêng ở Giai đoạn C bên dưới (`../stage_c_ram_benchmark.json`).

## So với lượt chạy gốc của TV2

Lượt gốc chạy `E08` trên GPU và lấy mẫu RAM theo cách khác, nên hai cột chỉ để tham khảo, không dùng để so phần cứng.

| Mô hình | Train gốc (s) | Train đo lại, CPU (s) | RAM gốc (MB) | RAM đo lại (MB) |
| :--- | :---: | :---: | :---: | :---: |
| `E00` | 9,8 | 4,7 | 1.537 | 4.016 |
| `E01` | 2.000,5 | 883,6 | 6.329 | 7.441 |
| `E08` | 595,6 (GPU) | 2.297,8 | 13.579 | 19.621 |
| `E09` | 2.263,9 | 933,5 | 11.092 | 16.039 |
| `E10`, chỉ bước blend | 106,9 | 39,6 | 1.675 | 4.559 |

## Các file

| File | Nội dung |
| :--- | :--- |
| `benchmark_train.csv` | Thời gian train, RAM đỉnh, WRMSSE train lại, thời gian từng fold |
| `benchmark_inference.csv` | Thời gian dự báo cho 1 SKU và toàn bộ SKU |
| `benchmark_preparation.csv` | Thời gian nạp dữ liệu, dựng đặc trưng, nạp mô hình |

## Tối ưu RAM đỉnh ở Giai đoạn C (`../stage_c_ram_benchmark.json`)

Đo độc lập trên cùng máy RTX 4060 CUDA với phép lấy mẫu RSS đối xứng bên trong `DataIter.next()` và `os_peak_wset_mb` của hệ điều hành cho `E08_SPEC`:

| Chế độ đo | RAM đỉnh HĐH (MB) | RSS lấy mẫu (MB) | Thời gian (s) | WRMSSE |
| :--- | :---: | :---: | :---: | :---: |
| Nguyên khối (Monolithic), Fold 0 | 22.665,6 | 18.938,3 | 160,7 | 0,669130 |
| Streaming (`chunk_days = 96`), Fold 0 | **16.959,5 (−25,2%)** | **13.348,0 (−29,5%)** | 211,4 | 0,669130 |
| Streaming (`chunk_days = 96`), đủ 5 fold | 18.011,7 | 14.120,1 | 931,2 | 0,668324 |

Streaming theo khối 96 ngày kết hợp ép `float32` theo khối chuỗi giảm `5.706,1 MB` (`−25,2%`) đỉnh bộ nhớ HĐH ở Fold 0 với dự báo trùng khớp tuyệt đối; đủ 5 fold đạt ngưỡng máy cục bộ `24.576 MB` nhưng vẫn vượt ngưỡng Colab `12.288 MB`.

## Chạy lại

```bash
python -m m5_forecasting.benchmark --inference
python -m m5_forecasting.benchmark --train E08   # E00, E01, E08, E09, E10; chạy từng mô hình một
```
