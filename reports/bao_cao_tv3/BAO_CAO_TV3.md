# Báo cáo phần TV3: Đánh giá, phân tích lỗi, giải thích mô hình và demo

**Đề tài:** Dự báo nhu cầu bán lẻ phân cấp 28 ngày (M5 Forecasting Accuracy)

| Mục | Nội dung |
| :-- | :-- |
| Thành viên | TV3, Evaluation, XAI & Demo |
| Họ tên, MSSV | Đinh Huy Hoàng, 2451062013 |
| Mã nguồn phụ trách | `evaluate.py`, `stage5.py`, `benchmark.py`, `improvements.py`, `dl_model.py`, `demo.py`, `tests/test_behavior.py`, `notebooks/02-error-analysis.ipynb`, `models/MODEL_CARD.md` |
| Mô hình được đánh giá | `E08` (mô hình cuối trên Test); `E11`, `E11-DIR`, `E12`, `E13` (chỉ 5-fold CV) |

## Tóm tắt

Phần này đánh giá mô hình dự báo, tìm ra nó sai ở đâu và vì sao, kiểm tra nó dựa vào đâu để dự báo, rồi đưa vào một demo chạy tại chỗ. Trên 5 fold kiểm định theo thời gian, `E08` đạt **WRMSSE 0,668 ± 0,062**, thấp hơn Seasonal Naive 40,5%. Trên tập Test, chỉ mở một lần, `E08` đạt **0,674**, thấp hơn Seasonal Naive 26,1%. Toàn bộ **100/100** mẫu lỗi lớn nhất đã được rà soát thủ công (23 đứt bán/chuỗi số 0, trong đó 9 đứt bán ngắn 3–6 ngày; 10 lễ/SNAP xác nhận SSE; 68 không thuộc 5 nhãn). Sau phân tích lỗi, nhóm thử nghiệm thêm `E11`, `E11-DIR`, `E12` (LightGBM `L9`) và nhánh Deep Learning `E13` (PyTorch MLP + Entity Embeddings `L9`) **chỉ trên 5-fold CV, không mở lại tập Test**; nổi bật là **`E13(E08+MLP)` đạt WRMSSE 0,6381** so với `E08` **0,6683** (thắng **5/5** fold, `DM p = 0,00338`). Dù vậy, ba điểm yếu cốt lõi của `E08` gốc vẫn cần lưu ý: phản ứng trễ khi nhu cầu vừa thay đổi, phản ứng sai chiều khi giảm giá, và thua trung bình 28 ngày ở tổng 28 ngày cấp gộp trên tập Test.

## 1. Phạm vi công việc và đầu vào

| Nhận từ | Nội dung |
| :-- | :-- |
| TV1 | Dữ liệu đã kiểm toán rò rỉ; 5 fold cố định (`folds.csv`), tập Test `d_1914..d_1941` được niêm phong |
| TV2 | Các thí nghiệm `E00–E10`, mô hình và dự báo ngoài mẫu (OOF) của từng fold |

Dữ liệu gồm 30.490 chuỗi mặt hàng × cửa hàng, gộp thành 42.840 chuỗi ở 12 cấp. Trong vùng đã mở bán, 59,7% ô bằng 0. `E08` dùng 37 đặc trưng; **mọi đặc trưng lịch sử bán đều lùi ít nhất 28 ngày** để không rò rỉ tương lai.

Phần việc của TV3: thiết lập độ đo và kiểm định thống kê, phân tích lỗi, ablation, SHAP, kiểm thử hành vi, mở tập Test, Model Card và demo.

## 2. Phương pháp đánh giá

### 2.1 Độ đo

**WRMSSE** là độ đo tối ưu. Với mỗi chuỗi:

`RMSSE = sqrt( trung bình (y − ŷ)² trong 28 ngày / trung bình (y_t − y_{t−1})² trên tập huấn luyện )`

WRMSSE là tổng RMSSE có trọng số theo doanh thu, mỗi cấp trong 12 cấp chiếm 1/12. Trọng số chỉ tính trên 28 ngày cuối của phần huấn luyện thuộc từng fold. Càng thấp càng tốt.

Để đọc sai số theo phần trăm, báo cáo dùng thêm **WAPE** (tổng sai số tuyệt đối chia tổng lượng bán) và **độ lệch** (tổng dự báo so với tổng thực tế; âm là dự báo thấp).

### 2.2 Chia dữ liệu và mốc so sánh

| Fold | Kỳ kiểm định | Thời gian |
| :-: | :-- | :-- |
| 0 | `d_1774..d_1801` | 07/12/2015 – 03/01/2016 |
| 1 | `d_1802..d_1829` | 04/01 – 31/01/2016 |
| 2 | `d_1830..d_1857` | 01/02 – 28/02/2016 |
| 3 | `d_1858..d_1885` | 29/02 – 27/03/2016 |
| 4 | `d_1886..d_1913` | 28/03 – 24/04/2016 |

Mỗi fold huấn luyện trên toàn bộ quá khứ rồi dự báo 28 ngày kế tiếp; các kỳ kiểm định không chồng nhau. Ba mốc so sánh: **Seasonal Naive** (`E00`, lặp lại tuần gần nhất), **MA28** (trung bình 28 ngày gần nhất) và **LightGBM cơ sở** (`E01`, không có lịch sử bán).

### 2.3 Kiểm định thống kê

- **Khoảng tin cậy 95% theo fold** cho hiệu WRMSSE giữa hai mô hình.
- **Bootstrap theo cụm mặt hàng** cho hiệu RMSSE cấp 12, vì các cửa hàng bán cùng một mặt hàng không độc lập.
- **Diebold–Mariano** cho chuỗi sai số theo thời gian.
- **Wilcoxon** được tính nhưng không dùng để kết luận: với 5 fold, p nhỏ nhất có thể là 0,0625.

Chỉ dùng ba kiểm định đầu vì chúng tôn trọng cấu trúc chuỗi thời gian và phụ thuộc chéo giữa cửa hàng; các kiểm định i.i.d. kiểu Alpaydin `5×2cv` giả định các lượt chia độc lập, cùng phân phối nên không phù hợp với khung kiểm định mở rộng gốc theo thời gian.

### 2.4 Quy trình mở tập Test

1. Chạy thử trên fold 4 qua đúng đường dựng đặc trưng và chấm điểm; dự báo lệch bản đã lưu tối đa 7,6×10⁻⁶, điểm trùng 0,550199.
2. Huấn luyện mô hình cuối trên `d_1..d_1913` (CPU, 212 cây là trung vị 5 fold), dự báo 28 ngày.
3. Ghi mã băm của mô hình và dự báo **trước khi đọc nhãn**.
4. Chạy thử bước chấm điểm bằng nhãn giả.
5. Mở nhãn thật và chấm ngày 25/12/2026. Chương trình từ chối chạy lần hai.

## 3. Kết quả kiểm định

### 3.1 Điểm WRMSSE

| Mô hình | Trung bình ± độ lệch chuẩn | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| MA28 | 1,188 ± 0,085 | 1,335 | 1,226 | 1,155 | 1,091 | 1,135 |
| Seasonal Naive | 1,124 ± 0,192 | 1,471 | 1,166 | 1,074 | 0,938 | 0,969 |
| LightGBM cơ sở | 0,850 ± 0,066 | 0,906 | 0,846 | 0,923 | 0,837 | 0,736 |
| **`E08`** | **0,668 ± 0,062** | **0,669** | **0,696** | **0,728** | **0,697** | **0,550** |

![WRMSSE từng fold](../bao_cao_E08/hinh/wrmsse_theo_fold.png)

| So sánh | Hiệu WRMSSE | CI 95% theo fold | Fold thắng | p (Diebold–Mariano) |
| :-- | :-: | :-: | :-: | :-: |
| `E08` − Seasonal Naive | −0,455 | [−0,718; −0,192] | 5/5 | 0,001 |
| `E08` − LightGBM cơ sở | −0,181 | [−0,229; −0,133] | 5/5 | < 0,001 |

Cả hai khoảng tin cậy đều nằm dưới 0, nên `E08` tốt hơn hai mốc một cách đáng tin cậy.

### 3.2 Theo 12 cấp

![Điểm theo 12 cấp](../bao_cao_E08/hinh/stage5_level_scores.png)

`E08` tốt nhất ở cả 12 cấp. Lợi thế lớn ở cấp 1–9 (cấp toàn hệ thống: 0,412 so với 0,944 của Seasonal Naive) nhưng nhỏ ở cấp 10–12: tại cấp mặt hàng × cửa hàng, `E08` chỉ thấp hơn MA28 2,9%.

### 3.3 Sai số theo phần trăm, tổng 28 ngày

| Cấp gộp | `E08` | Seasonal Naive | MA28 |
| :-- | :-: | :-: | :-: |
| Toàn hệ thống | **2,5%** | 6,1% | 3,5% |
| Cửa hàng | **3,5%** | 6,8% | 4,4% |
| Cửa hàng × ngành hàng | **4,5%** | 8,3% | 5,1% |
| Mặt hàng (cộng 10 cửa hàng) | 18,5% | 19,7% | **17,2%** |
| Mặt hàng × cửa hàng | 30,8% | 38,2% | 30,8% |

Ở cấp mặt hàng, `E08` không hơn MA28 nếu tính bằng WAPE. Một phần do bản chất độ đo: WAPE có lợi cho dự báo gần trung vị, còn `E08` được huấn luyện để dự báo trung bình.

### 3.4 Theo nhóm

| Trục | RMSSE cấp 12 có trọng số của `E08` |
| :-- | :-- |
| Bang | TX 1,006 · CA 1,035 · WI 1,092 |
| Ngành hàng | HOUSEHOLD 1,011 · HOBBIES 1,048 · FOODS 1,059 |
| Kiểu nhu cầu | Erratic 0,939 · Smooth 0,943 · Lumpy 1,076 · Intermittent 1,085 |
| Mặt hàng có dưới 56 ngày bán | 6,147 (Seasonal Naive 8,435), dự báo cao 25% |

![Sai số theo cửa hàng và ngành hàng](../bao_cao_E08/hinh/cua_hang_nganh_hang.png)

`E08` tốt hơn Seasonal Naive ở 29/30 ô cửa hàng × ngành hàng. FOODS bị dự báo thấp ở cả 10 cửa hàng.

## 4. Căn cứ chọn mô hình cuối

Tiêu chí chính là WRMSSE trung bình trên 5 fold, kèm các ngưỡng bắt buộc: thời gian huấn luyện không quá 2.700 giây, RAM đỉnh trong giới hạn và dự báo không âm. Tập Test không dùng để chọn.

| Ứng viên | WRMSSE | Fold 4 | Thời gian | RAM đỉnh |
| :-- | :-: | :-: | :-: | :-: |
| `E05` LightGBM | 0,697 ± 0,069 | 0,573 | 1.489 s | 11.352 MB |
| `E09` LightGBM đã tinh chỉnh | 0,681 ± 0,064 | 0,556 | 2.264 s | 11.092 MB |
| **`E08` XGBoost** | 0,668 ± 0,062 | **0,550** | 596 s | 13.579 MB |
| `E10` ghép `E08` và `E09`, nhân hệ số ngành hàng | **0,665 ± 0,040** | 0,592 | **2.966 s** | 13.579 MB |

`E10` có điểm trung bình thấp nhất và ổn định hơn giữa các fold, nhưng không được chọn:

1. **Vượt ngưỡng thời gian:** tính cả `E08`, `E09` và bước ghép là 2.966 giây.
2. **Chưa có bằng chứng tốt hơn:** hiệu `E10 − E08` chỉ −0,003, CI 95% [−0,052; +0,046], p = 0,51.
3. **Thua ở fold 4** (fold gần tập Test nhất), và phải bảo trì hai mô hình.

Fold 4 và độ phức tạp là tiêu chí phụ, dùng khi hai điểm trung bình gần nhau.

**Ngưỡng RAM và thời gian theo môi trường:** chuẩn Google Colab High-RAM là **51.200 MB (> 50 GB)** (`configs/base.yaml`) và cấu hình máy cục bộ 32 GB RAM là **24.576 MB** (`configs/local.yaml`). Với RAM đỉnh gốc 13.579 MB và phép đo lại chỉ dùng CPU 24.057,0 MB (mục 11.2), **`E08` đạt cả hai ngưỡng RAM**. Với ngưỡng thời gian `≤ 2.700 s`, `E08` **đạt** trên GPU gốc (`595,6 s`), còn trên phép đo lại hoàn toàn bằng CPU tốn `3.058,6 s` (vượt nhẹ 358,6 s); `E10` đầu-cuối vượt ngưỡng trên cả hai phép đo (`2.966 s` gốc, `4.815,9 s` CPU). Thời gian của `E09` trong bảng chưa gồm 2.709 giây tìm tham số bằng Optuna.

## 5. Kết quả trên tập Test

Tập Test là `d_1914..d_1941` (25/04 đến 22/05/2016).

| Mô hình | WRMSSE Test | WRMSSE kiểm định |
| :-- | :-: | :-: |
| **`E08`** | **0,674** | 0,668 |
| Seasonal Naive | 0,913 | 1,124 |
| MA28 | 1,118 | 1,188 |

| Cấp | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `E08` | 0,48 | 0,51 | 0,61 | 0,51 | 0,56 | 0,54 | 0,59 | 0,64 | 0,69 | 0,98 | 0,98 | 1,00 |
| Naive | 0,75 | 0,75 | 0,80 | 0,76 | 0,82 | 0,78 | 0,83 | 0,84 | 0,89 | 1,18 | 1,24 | 1,31 |
| MA28 | 1,16 | 1,13 | 1,12 | 1,15 | 1,21 | 1,13 | 1,16 | 1,10 | 1,11 | 1,08 | 1,04 | 1,03 |

`E08` tốt hơn cả hai mốc ở đủ 12 cấp. Ở cấp 12, hiệu `E08 − Naive` là −0,303 [−0,316; −0,291] và `E08 − MA28` là −0,027 [−0,034; −0,021] (CI 95%, bootstrap theo mặt hàng).

| Sai số tổng 28 ngày | `E08` | Seasonal Naive | MA28 |
| :-- | :-: | :-: | :-: |
| Toàn hệ thống | 5,0% | 7,4% | **3,9%** |
| Cửa hàng | 5,8% | 7,4% | **4,2%** |
| Mặt hàng (cộng 10 cửa hàng) | 15,7% | 15,6% | **14,7%** |
| Mặt hàng × cửa hàng | **27,5%** | 34,1% | 28,0% |

Đọc kết quả:

- Điểm Test sát trung bình kiểm định, nên ước lượng từ 5 fold là hợp lý. Tuy nhiên nó kém fold 4 (0,550).
- **Ở tổng 28 ngày cấp gộp, `E08` thua MA28** do dự báo thấp 5,0%. Theo từng ngày thì `E08` tốt hơn nhiều: toàn hệ thống sai 5,5% so với 11,8%.
- Phản ứng trễ lặp lại: hàng vừa tăng trên gấp đôi bị dự báo thấp 26,7%, hàng vừa giảm trên một nửa bị dự báo cao 29,9%.

## 6. Phân tích lỗi

### 6.1 Sai số đến từ đâu

| Thành phần sai số bình phương cấp 12 | Tỷ trọng |
| :-- | :-: |
| Nhiễu ngẫu nhiên tối thiểu (giả định Poisson) | 53% |
| Lệch mức bán cả kỳ | 15% |
| Phần còn lại (đợt tăng, đợt giảm, hết hàng) | 32% |

Khoảng một nửa sai số khó giảm thêm. Đây là ước lượng gần đúng vì mức bán trung bình được lấy từ chính dự báo.

### 6.2 Phản ứng trễ

Chia các chuỗi theo lượng bán 28 ngày gần nhất so với 28 ngày trước đó (số liệu kiểm định).

| Xu hướng gần đây | Tỷ trọng lượng bán | Độ lệch `E08` | Khoảng ở 5 fold |
| :-- | :-: | :-: | :-: |
| Giảm trên 50% | 3,2% | **+29,1%** | +16,0% đến +85,5% |
| Giảm 20–50% | 16,2% | +5,0% | +0,9% đến +9,4% |
| Ổn định | 55,2% | −2,3% | −6,0% đến +0,8% |
| Tăng 25–100% | 17,6% | −8,8% | −12,5% đến −6,5% |
| Tăng trên 100% | 7,8% | **−25,4%** | −30,4% đến −19,2% |

![Độ lệch theo xu hướng](../bao_cao_E08/hinh/do_lech_theo_xu_huong.png)

Đây là lỗi có hệ thống, lặp lại ở cả 5 fold. **Nguyên nhân:** dữ liệu bán mới nhất mô hình thấy cho ngày `t` là ngày `t − 28`.

### 6.3 Một trăm lỗi lớn nhất

Lấy 20 chuỗi đóng góp nhiều nhất vào WRMSSE cấp 12 ở mỗi fold (`reports/stage5_error_sample_100.csv`). 100 mẫu chỉ gồm 27 mặt hàng; bốn mặt hàng `HOBBIES_1_354` (19), `HOBBIES_1_158` (17), `FOODS_3_120` (14), `FOODS_1_096` (13) chiếm 63 mẫu. Toàn bộ **100/100 mẫu đã được rà soát thủ công** (`reviewed = True`); một mẫu có thể mang nhiều nhãn (27 mẫu đơn nhãn, 5 mẫu đa nhãn, 68 mẫu không thuộc 5 nhãn).

| Nhóm chuẩn hóa (5 taxonomy) | Số mẫu | Ghi chú rà soát |
| :-- | :-: | :-- |
| Hết hàng / chuỗi số 0 (`stockout_zero_inflation`) | **23** | Gồm **9 mẫu đứt bán ngắn (3–6 ngày 0 liên tiếp trên SKU bán nhanh)**, 8 đứt bán dài, 1 sụt cung 6/28 ngày, 5 chuỗi 0/đứt đợt bán khác |
| Lễ hoặc SNAP xác nhận SSE (`holiday_event_shift`) | **10** | Chỉ gắn khi ngày lễ/SNAP đóng góp lớn vào SSE; 5 mẫu trùng nhãn khác |
| Đơn mua sỉ / đỉnh đột biến (`outlier_bulk_order`) | **3** | 2 mẫu trùng lễ/SNAP, 1 mẫu độc lập |
| Mặt hàng mới (`cold_start_new_item`) | **1** | Dưới 56 ngày có giá, trùng nhãn lễ/SNAP |
| Giảm giá (`promo_price_spike`) | **0** | 1 ca giảm 7 ngày nhưng trùng đứt bán 7 ngày nên xếp vào hết hàng |
| Không thuộc 5 nhãn | **68** | Xem phân rã dưới đây |

Phân rã 68 mẫu không thuộc 5 nhãn theo ghi chú chính: **29** dao động tự nhiên ở SKU doanh thu rất lớn, **18** lệch mức dự báo thấp, **10** xu hướng đổi mạnh (phản ứng trễ), **7** lệch mức dự báo cao, và **4** dao động/sai số ngẫu nhiên ngày đỉnh.

- **Kiểm định giả dược (placebo) lễ/SNAP** (`reports/stage5_holiday_placebo.csv`): khi dời lịch 0 ngày, luật gắn nhãn **9,48%** cửa sổ / **7,03%** doanh thu; khi dời giả 7 / 14 / 21 ngày lần lượt là **8,49%** / **4,99%**, **7,84%** / **4,52%** và **7,98%** / **4,67%** (tỷ trọng doanh thu ở lịch thật cao hơn 2,04–2,51 điểm phần trăm).
- **Cận trên cải thiện WRMSSE** nếu dự báo đúng tuyệt đối từng nhóm (`reports/stage5_cause_ceilings.csv`): lễ/SNAP **0,0477** (14.447 cửa sổ, 9,48%), đơn mua sỉ **0,0300** (2.040, 1,34%), giảm giá **0,0041** (354, 0,23%), hết hàng **0,0026** (2.889, 1,90%), mặt hàng mới **0,0004** (134, 0,09%), không nhãn nào **0,4738** (133.380, 87,49%).

![Cận trên cải thiện theo nguyên nhân](../bao_cao_E08/hinh/stage5_cause_ceilings.png)

Hình trên minh họa WRMSSE giảm tối đa bao nhiêu nếu dự báo đúng hoàn toàn từng nhóm nguyên nhân. Phần lớn sai số vẫn nằm ở nhóm không thuộc 5 nhãn sự kiện đặc biệt.

### 6.4 Thử nghiệm khắc phục phản ứng trễ (`E08-W`)

Mỗi tuần của kỳ dự báo có một mô hình riêng, dùng lịch sử bán trễ 7, 14, 21, 28 ngày. Đã kiểm tra trước là cách này không rò rỉ dữ liệu trong kỳ dự báo.

| Chỉ số (kiểm định) | `E08` | `E08-W` |
| :-- | :-: | :-: |
| WRMSSE trung bình | 0,668 | 0,664 |
| WRMSSE fold 4 | **0,550** | 0,602 |
| Sai số tổng 28 ngày, mặt hàng × cửa hàng | 30,8% | **28,6%** |
| Độ lệch, hàng vừa tăng trên gấp đôi | −25,4% | **−10,9%** |
| Độ lệch, hàng vừa giảm trên một nửa | +29,1% | **−2,4%** |

`E08-W` giảm phản ứng trễ rõ rệt nhưng WRMSSE chưa khác biệt (hiệu −0,004, CI 95% [−0,048; +0,039]), fold 4 xấu đi và phải bảo trì 4 mô hình. Vì vậy giữ `E08`. `E08-W` là lựa chọn tốt hơn nếu mục tiêu là dự báo cho từng mặt hàng tại từng cửa hàng. Mô hình này không được chạy trên Test.

## 7. Ablation: đóng góp của từng thành phần

Huấn luyện lại một bản thu nhỏ của `E08` (1/5 số ngày thường, mọi ngày sự kiện, 250 cây), mỗi lần đổi một thành phần. Bản đủ đặc trưng đạt 0,701, nên chỉ đọc phần chênh lệch.

| Thành phần | Thay đổi WRMSSE khi có | CI 95% | Fold có ích | Kết luận |
| :-- | :-: | :-: | :-: | :-- |
| Lịch sử bán | −0,191 | [−0,295; −0,088] | 5/5 | Rất quan trọng |
| Giá và SNAP | −0,029 | [−0,127; +0,069] | 3/5 | Chưa đủ bằng chứng |
| Lọc số 0 cấu trúc | −0,012 | [−0,043; +0,019] | 4/5 | Chưa đủ bằng chứng |
| Target encoding | +0,150 | [+0,033; +0,267] | 0/5 | Có hại theo cách cài hiện tại, đã loại |
| Ép dự báo không giảm khi giá giảm | +0,026 | [−0,049; +0,100] | 1/5 | Không áp dụng |

![Ablation](../bao_cao_E08/hinh/stage5_ablation.png)

Kết quả target encoding chủ yếu nói về cách cài kiểu leave-one-out trên từng dòng, không phải về target encoding nói chung.

## 8. Giải thích mô hình (SHAP)

SHAP tính trên 20.000 dòng, 4.000 dòng mỗi fold, mỗi fold dùng đúng mô hình của fold đó. Giá trị cộng ở thang log, nên đọc như hệ số nhân.

### 8.1 Mô hình dựa vào đâu

Lịch sử bán chiếm 74,3% tổng ảnh hưởng, lịch 9,0%, mã định danh 7,4%, giá 5,8%, SNAP 1,8%, sự kiện 1,7%.

![SHAP summary](../bao_cao_E08/hinh/stage5_shap_summary.png)

Trung bình trượt 56, 28 và 14 ngày chiếm 54,8% và giữ nguyên vị trí 1, 2, 3 ở cả 5 fold. Điều này khớp với ablation. Top 20 đều là đặc trưng có nghĩa nghiệp vụ, không thấy dấu hiệu rò rỉ.

### 8.2 Đối chiếu với EDA

![EDA và SHAP](../bao_cao_E08/hinh/stage5_eda_shap.png)

| Quy luật (hệ số nhân) | Dữ liệu | SHAP |
| :-- | :-: | :-: |
| Thứ Bảy / Chủ nhật | 1,20 / 1,20 | 1,18 / 1,17 |
| Thứ Ba đến thứ Năm | 0,88–0,89 | 0,90 |
| SNAP, FOODS ở CA / TX / WI | 1,07 / 1,14 / 1,28 | 1,10 / 1,11 / 1,15 |
| Giáng sinh | gần 0 | 0,21 (chỉ phần của `event_name_1`) |

Các quy luật chính đều cùng chiều. Với 13 sự kiện trong kỳ kiểm định, dự báo cuối cùng cùng phía với thực tế ở 12 sự kiện (ngoại lệ là SuperBowl), nhưng phần SHAP riêng của nhóm sự kiện khớp kém hơn: mỗi sự kiện chỉ xuất hiện một lần nên còn nhiễu.

![Tác động sự kiện](../bao_cao_E08/hinh/su_kien.png)

Trong 18 đặc trưng về lịch sử bán và giá, 17 đặc trưng có SHAP cùng chiều với tương quan thật. Ngoại lệ `zero_rate_28` là hiệu ứng bù trừ với các trung bình trượt.

### 8.3 Ca sai điển hình

`FOODS_3_382` tại `CA_3`, ngày `d_1905`: thực tế 0, dự báo 36,2. Đợt bán tăng trong tháng 3 đã kết thúc nhưng `roll_mean_56` vẫn kéo dự báo lên 3,05 lần. Cả năm ca waterfall (một ca mỗi fold) đều do dự báo bám mức bán trong quá khứ.

![Waterfall fold 4](../bao_cao_E08/hinh/stage5_shap_waterfall_fold_4.png)

## 9. Kiểm thử

### 9.1 Kiểm thử hành vi (CheckList)

| Loại | Phép thử | Tỷ lệ đạt | Đọc kết quả |
| :-: | :-- | :-: | :-- |
| INV | Đảo thứ tự dòng, dự báo giữ nguyên | 100% | Đạt |
| DIR | Tăng lịch sử bán 1,5 lần, dự báo phải tăng | 92,8% | Tốt |
| MFT | Lịch sử toàn 0, dự báo dưới 0,5 | 69,9% | Trong dữ liệu, các dòng này vẫn bán trung bình 0,53 cái/ngày |
| DIR | Giảm giá 20%, dự báo không được giảm | 52,8% | **Không đạt**: tổng dự báo giảm 19% |

Mỗi tuần chỉ 0,7–1,7% mức giá thay đổi nên mô hình học được "món rẻ bán chạy hơn món đắt" chứ chưa học được "giảm giá thì bán nhiều hơn". **Không dùng `E08` để mô phỏng khuyến mãi.**

### 9.2 Kiểm thử tự động

`pytest -q` có **129** bài kiểm thử tự động. Không môi trường nào có bài lỗi; số bài bỏ qua phụ thuộc thư viện và dữ liệu có trên máy (đo ngày 26/12/2026, Linux, Python 3.12):

| Môi trường | Qua | Bỏ qua | Lỗi | Lý do bỏ qua |
| :-- | :-: | :-: | :-: | :-- |
| Clone mới, chỉ cài `requirements.txt`, chưa có dữ liệu thô | 126 | 3 | 0 | 2 bài demo cần `features_test.npy` (dựng từ dữ liệu thô); 1 bài `E13` cần `torch` |
| Như trên, có dữ liệu thô trong `data_raw/` | 128 | 1 | 0 | Thiếu `torch` (gói tùy chọn, `pip install -e .[dl]`) |
| Có dữ liệu thô và `torch` | 129 | 0 | 0 | — |

**48** bài nằm ở `tests/test_behavior.py`: công thức RMSSE/WRMSSE, tổng hợp 12 cấp, kiểm định thống kê, hành vi CheckList, hợp đồng đầu vào của demo, khớp dự báo trong demo với Test, cùng các kiểm thử cho `benchmark`, `improvements`, `dl_model` và bảng `foods_store_bias`.

## 10. Demo sản phẩm

Demo Gradio chạy tại chỗ, đã thử khi chặn mạng ngoài.

![Giao diện demo](hinh/demo.png)

**Chức năng:** chọn cửa hàng và mặt hàng; xem 28 ngày lịch sử, 28 ngày dự báo, Seasonal Naive và thực tế; biểu đồ SHAP waterfall cho từng ngày; tab kiểm tra đầu vào bằng Pydantic.

**Nhất quán với lúc chấm điểm:** mô hình `reports/final_E08/e08_final.ubj` đã được theo dõi trong Git; ma trận `features_test.npy` (~126 MB, `gitignored`) được hàm `ensure_test_features()` trong `m5_forecasting/demo.py` tự động dựng lại sạch từ `d_1..d_1913` (`use_full_calendar_events=False`) nếu thiếu trên đĩa, nên số hiển thị luôn trùng số đã chấm trên Test.

```bash
python -m m5_forecasting.demo      # mở http://127.0.0.1:7860
```

**Kịch bản khoảng 2 phút:**

| Bước | Thao tác | Điều cần nói, kể cả điểm yếu |
| :-: | :-- | :-- |
| 1 | Ví dụ FOODS bán đều (`FOODS_3_064`, `CA_1`) | Bắt được nhịp tuần và sai số ngày thấp hơn Naive (6,84 so với 9,21), nhưng tổng dự báo thấp: 646,6 so với 792 thực tế |
| 2 | Mở waterfall | Trung bình trượt 56 và 28 ngày quyết định phần lớn dự báo |
| 3 | Ví dụ HOBBIES bán thưa (`HOBBIES_1_006`, `CA_1`) | Tổng 28 ngày sát (31,3 so với 30), nhưng sai số từng ngày cao hơn Naive (1,19 so với 1,00) |
| 4 | Tab kiểm tra đầu vào: `horizon = 35` | Pydantic từ chối |

Hai ví dụ được chọn theo lịch sử bán đến `d_1913`, không theo độ chính xác.

## 11. Chi phí tính toán

### 11.1 Thời gian train của các thí nghiệm (lượt chạy gốc, 5 fold)

| Thí nghiệm | Nội dung | Thời gian train (s) | RAM đỉnh (MB) | WRMSSE |
| :-- | :-- | :-: | :-: | :-: |
| `E00` | Seasonal Naive | 9,8 | 1.537 | 1,124 |
| `E01` | LightGBM cơ sở | 2.000,5 | 6.329 | 0,850 |
| `E02` | Lọc số 0 cấu trúc | 1.330,7 | 4.500 | 0,844 |
| `E03` | Thêm lag và rolling | 2.184,9 | 9.676 | 0,701 |
| `E04` | Thêm target encoding (loại) | 1.635,2 | 10.120 | 0,786 |
| `E05` | Thêm đặc trưng giá, SNAP, sự kiện | 1.488,6 | 11.352 | 0,697 |
| `E06a` | Tweedie p = 1,2 | 1.484,6 | 11.761 | 0,698 |
| `E06b` | Poisson | 1.657,7 | 11.361 | 0,742 |
| `E07` | CatBoost (GPU) | 845,7 | 11.919 | 0,774 |
| **`E08`** | **XGBoost (GPU)** | **595,6** | 13.579 | **0,668** |
| `E09` | LightGBM tinh chỉnh | 2.263,9 | 11.092 | 0,681 |
| `E10` | Riêng bước ghép mô hình | 106,9 | 1.675 | 0,665 |

`E09` cần thêm 2.708,7 giây tìm tham số bằng Optuna. Các thí nghiệm không cùng thiết bị (`E07`, `E08` dùng GPU), nên **không so tốc độ giữa các thuật toán bằng bảng này**.

### 11.2 Đo lại trên cùng một máy, chỉ dùng CPU

Đo ngày 25/12/2026 trên `AMD Ryzen 7 7840H  w/ Radeon 780M Graphics` (16 luồng, 31,3 GB RAM, **chỉ dùng CPU**; `reports/benchmark_local/`). Thời gian train gồm dựng đặc trưng, huấn luyện, dự báo và chấm 5 fold, không gồm nạp CSV. Một SKU chạy 1 luồng (lặp 300 lần); toàn bộ 30.490 SKU chạy 16 luồng.

| Mô hình | Train (s) | RAM đỉnh (MB) | WRMSSE train lại / gốc | 1 SKU p50/p95 (ms) | 30.490 SKU p50/p95 (ms) |
| :-- | :-: | :-: | :-: | :-: | :-: |
| `E00` Naive | 7,1 | 3.321,0 | 1,123518 / 1,123518 | 0,0052 / 0,0057 | 1,5 / 1,6 |
| `E01` LGBM | 1.243,1 | 6.590,0 | 0,849603 / 0,849603 | 0,4994 / 0,8746 | 1.672,8 / 1.733,8 |
| **`E08` XGB** | 3.058,6 | 24.057,0 | 0,670704 / 0,668277 | **0,3743 / 0,5824** | **510,0 / 573,8** |
| `E09` LGBM+ | 1.645,6 | 16.157,0 | 0,680824 / 0,680717 | 0,4640 / 0,7625 | 2.239,6 / 2.276,8 |
| `E10` đầu-cuối | **4.815,9** | 24.057,0 | 0,664970 / 0,664970 | 0,9949 / 1,1971 | 2.797,2 / 2.827,2 |

- `E10` đầu-cuối = `E08` (3.058,6 s) + `E09` (1.645,6 s) + bước blend `E10` (111,7 s), chưa gồm Optuna.
- Thời gian từng fold (CPU): `E01` `[238,6; 252,7; 247,9; 248,2; 255,0]` s (`best_iterations`: `[199, 200, 200, 200, 200]`); `E08` `[830,7; 552,6; 476,9; 464,2; 731,4]` s (`[499, 250, 198, 180, 352]`); `E09` `[326,9; 316,7; 349,9; 253,8; 397,1]` s (`[250, 227, 199, 76, 228]`).
- Trên CPU, `E08` train chậm hơn `E09` khoảng 1,86 lần nhưng dự báo toàn bộ 30.490 SKU nhanh nhất trong các mô hình có học (p50 `510,0 ms`, nhanh gấp 4,4 lần `E09`). Độ lệch tuyệt đối lớn nhất so với OOF đã lưu (`max_abs_diff_vs_saved_oof`): `E01` = `3,81×10⁻⁶`, `E08` = `7,63×10⁻⁶`, `E09` = `6,60×10⁻⁶`.

### 11.3 Thời gian chuẩn bị và dự báo

Đo trên cùng máy `AMD Ryzen 7 7840H` (trung vị 3 lượt lặp cho chuẩn bị; 300 lượt cho suy luận `E08` fold 4 đã lưu).

| Bước | Trung vị | Khoảng (min – max) |
| :-- | :-: | :-: |
| Nạp dữ liệu (một lần) | 7,712 s | 7,594 – 9,122 s |
| Dựng đặc trưng (một lần) | 16,813 s | 16,012 – 19,361 s |
| Nạp mô hình `E08` (một lần) | 0,012 s | 0,010 – 0,149 s |
| Dự báo 1 SKU × 28 ngày (`E08`, 1 luồng) | 0,3743 ms | p95: 0,5824 ms |
| Dự báo 30.490 SKU × 28 ngày (`E08`, 16 luồng) | 510,0 ms | p95: 573,8 ms |

Số mili giây chỉ tính lệnh dự báo khi đặc trưng đã sẵn trong RAM, không gồm thời gian dựng đặc trưng.

### 11.4 Mô hình cuối và các ngưỡng

Mô hình cuối (`d_1..d_1913`, CPU, 212 cây) train trong **336,4 giây**, RAM đỉnh **17.079 MB**. Thử nghiệm `E08-W` cần train thêm 15 mô hình, khoảng 18 phút trên RTX 5070 Ti.

| Ràng buộc | Đo được | Ngưỡng | Kết quả |
| :-- | :-: | :-: | :-: |
| Train 5 fold `E08` (GPU gốc) | 595,6 s | ≤ 2.700 s | **Đạt** |
| Train 5 fold `E08` (CPU thuần) | 3.058,6 s | ≤ 2.700 s | **Chưa đạt** (vượt 358,6 s) |
| Train 5 fold `E00` / `E01` / `E09` (CPU) | 7,1 / 1.243,1 / 1.645,6 s | ≤ 2.700 s | **Đạt** |
| Train 5 fold `E10` đầu-cuối (CPU) | 4.815,9 s | ≤ 2.700 s | **Chưa đạt** |
| RAM đỉnh `E08` 5 fold (CPU) | 24.057,0 MB | ≤ 51.200 MB (Colab High-RAM) | **Đạt** |
| RAM đỉnh `E08` 5 fold (CPU) | 24.057,0 MB | ≤ 24.576 MB (máy cục bộ) | **Đạt** (dư 519 MB) |
| RAM đỉnh mô hình cuối (CPU) | 17.079 MB | ≤ 51.200 MB / ≤ 24.576 MB | **Đạt** cả hai |
| Dự báo không âm, không NaN | nhỏ nhất 0,019 | ≥ 0 | **Đạt** |
| Mặt hàng mới, RMSSE có trọng số (`< 56` ngày có giá) | 0,73 lần | ≤ 1,25 lần | **Đạt** |
| Mặt hàng mới, `evaluate_cold_start_bound()`, OOF `E08` đã lưu | **1,72 lần** | ≤ 1,25 lần | **Chưa đạt** |
| Như trên, sau bước đặt 0 cho SKU chưa mở bán | 0,92 lần | ≤ 1,25 lần | **Đạt** |

### 11.5 Hai cách đo mặt hàng mới (cold-start)

Hai con số 0,73 và 1,72 lần của `E08` đều tính trên cùng một file OOF, nhưng trả lời hai câu hỏi khác nhau:

- **Cách A, `disaggregate_scores()` (`stage5.py`):** RMSSE cấp 12 của SKU có dưới 56 ngày có giá trong Train, **trọng số theo doanh thu 28 ngày cuối của Train**. SKU chưa từng bán trong Train có trọng số bằng 0, nên cách này không nhìn thấy lỗi ở nhóm đó.
- **Cách B, `evaluate_cold_start_bound()` (`train.py`):** RMSE **không trọng số** so với Seasonal Naive, tách hai nhóm: SKU mở bán trong khoảng 8 tuần cuối của Train (gồm cả SKU chưa từng có giá), và riêng SKU chưa từng có giá trong Train (`unseen_in_train`, chỉ có ở fold 0–2). Phải đạt ngưỡng ở mọi fold. Đây là cách dùng cho ràng buộc `≤ 1,25 lần`.

| OOF | Cách A | Cách B, SKU mới (fold cao nhất) | Cách B, `unseen_in_train` fold 0 / 1 / 2 | Theo cách B | WRMSSE |
| :-- | :-: | :-: | :-: | :-: | :-: |
| `E08`, bản đã lưu | 0,7287 | 0,8675 | **1,7239 / 1,5851** / 0,9315 | **Chưa đạt** | 0,668277 |
| `E08`, sau khi đặt 0 | 0,7287 | 0,8675 | 0,9157 / 0,8630 / 0,8164 | **Đạt** | 0,668324 |
| `E13(E08+MLP)` | 0,7293 | 0,8678 | 0,9175 / 0,8651 / 0,8139 | **Đạt** | 0,638116 |

**Nguyên nhân:** OOF của `E02–E09` được lưu trước khi có bước `apply_causal_release_zero_mask()`, nên vẫn dự báo dương ở những ngày SKU chưa có giá niêm yết. Bước này chỉ dùng giá đã biết trước, không dùng doanh số; với `E08` nó đổi 1.065 ô và làm WRMSSE trung bình đổi +0,00005. Mô hình cuối và demo đã áp bước này khi dự báo; các file OOF trong `models/` thì chưa được lưu lại.

**Ý nghĩa khi chọn mô hình:** sau bước đặt 0, `E08` và `E13` đều đạt và gần như ngang nhau ở cold-start. Lý do ưu tiên `E13` là WRMSSE trên 5 fold (mục 12.3), không phải cold-start.

## 12. Thử nghiệm cải tiến sau phân tích lỗi và nhánh Deep Learning (5-fold CV)

> **Lưu ý chống rò rỉ Test:** Tập Test `d_1914..d_1941` **KHÔNG được mở lại** cho bất kỳ thí nghiệm nào trong mục này. Toàn bộ `E11`, `E11-DIR`, `E12`, `E13` và các bản phối trộn chỉ được huấn luyện và đánh giá nghiêm ngặt trên **5-fold CV (OOF)**. Bảng gốc nằm ở `reports/tv3_improvements/*.csv`.

### 12.1 `E11` và chẩn đoán giá `E11-DIR`

`E11` mở rộng `E08` lên 41 đặc trưng (`use_full_calendar_events=True` cùng 4 đặc trưng xu hướng/nghi hết hàng nhân quả `lag ≥ 28`), đạt WRMSSE **0,6745** (kém `E08` **+0,0062**, dù thắng fold 0, 3, 4). Phép tách từng cột giá cho bài kiểm tra CheckList `DIR` giảm giá 20% trên `E08` fold 4 (`dir_price_decomposition.csv`) chỉ rõ nguồn gây sai chiều:

| Cột giá bị giảm 20% | Tỷ lệ qua `DIR` | Tổng dự báo đổi |
| :-- | :-: | :-: |
| `sell_price` | 64,32% | −0,67% |
| `price_rel_to_hist` | **40,62%** | **−13,93%** |
| `price_momentum_7d` | **59,40%** | **−11,29%** |
| `price_rel_to_max` | 44,72% | −2,59% |
| `price_rel_to_dept` | 63,75% | −1,95% |
| Cả 5 cột đồng thời | **49,05%** | **−22,89%** |

Ràng buộc đơn điệu âm chọn lọc (`-1` chỉ cho `price_rel_to_hist`, `price_momentum_7d`, `price_rel_to_max`) tạo `E11-DIR` (`e11_dir_comparison.csv`):

| Mô hình | WRMSSE TB | Fold 4 | Qua `DIR` (5 cột) | Tỷ số 5 cột / 3 cột | Train (s) | Quyết định |
| :-- | :-: | :-: | :-: | :-: | :-: | :-- |
| `E08` | **0,6683** | 0,5502 | 49,05% | 0,7711 / 0,7698 | 595,6 | Giữ |
| `E11` | 0,6745 | **0,5470** | 52,85% | 0,7930 / 0,8010 | 711,1 | Tham chiếu |
| `E11-DIR` | 0,6750 | 0,5491 | **96,17%** | **1,1403 / 1,1607** | 640,4 | `keep_monotone=False` |

Ràng buộc đơn điệu sửa gần triệt để chiều phản ứng giá nhưng làm WRMSSE tệ hơn `E08` (+0,0067) và `E11` (+0,0005), nên giữ `keep_monotone=False`.

### 12.2 `E12`: LightGBM cấp `L9` và điều hòa Nested LOFO

Để giảm sai số cấp gộp do cộng dồn từ 30.490 chuỗi đáy nhiều nhiễu, `E12` huấn luyện LightGBM Tweedie neo gốc dự báo `origin` ở cấp `L9` (`70 Store × Dept`, 32 đặc trưng; `95,62 s`, RAM `2.410,1 MB` theo cách lấy mẫu RSS rời rạc, thấp hơn mức đỉnh do hệ điều hành ghi ở mục 11.2), rồi điều hòa tỷ lệ có giảm chấn `L9 → L12` với hệ số `λ` chọn qua Nested LOFO (`[0,5; 0,5; 0,35; 0,4; 0,4]` với `E08`, `[0,6; 0,5; 0,4; 0,55; 0,5]` với `E11`).

- Ở cấp `L9` trước điều hòa, `E12` đạt **0,6828**, thấp hơn tổng `E08` (**0,6912**).
- Sau điều hòa, `E12(E08+L9)` đạt WRMSSE **0,6594** (Δ **−0,0089** so với `E08`, CI 95% [−0,0283; +0,0106], thắng 3/5 fold, `DM p = 0,0436`).
- Bước thu hẹp cold-start nhân quả chọn `α = 1,0` ở cả 5 fold, nên `E12+CS` trùng hệt `E12(E08+L9)`.

### 12.3 `E13`: PyTorch MLP + Entity Embeddings cấp `L9` và so sánh tổng hợp

Nhánh Deep Learning gọn nhẹ `E13` (`84.367` tham số, RTX 4060 Laptop GPU, `356,51 s`, VRAM đỉnh `504,51 MB`) dùng **chung đúng bộ dữ liệu `origin → h=1..28`** của `E12` để so sánh công bằng 1-1 giữa GBDT và mạng nơ-ron. Ở cấp `L9` trước điều hòa, `E13` đạt **0,6685** (thấp hơn `E12` **0,6828** và tổng `E08` **0,6912**; thắng `E12` ở **4/5** fold, chỉ thua fold 2: 0,7503 so với 0,7103).

| Mô hình | WRMSSE ± std | Fold 4 | L1–L9 | L9 | Δ vs `E08` | CI 95% | Thắng | DM p |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `E08` | 0,6683 ± 0,0619 | 0,5502 | 0,5436 | 0,6912 | 0,0000 | — | — | — |
| `E11` | 0,6745 ± 0,0700 | 0,5470 | 0,5528 | 0,6941 | +0,0062 | [−0,0225; +0,0350] | 3/5 | 0,4509 |
| `E11-DIR` | 0,6750 ± 0,0693 | 0,5491 | 0,5523 | 0,6928 | +0,0067 | [−0,0253; +0,0388] | 4/5 | 0,0972 |
| `E12(E08+L9)` | 0,6594 ± 0,0628 | 0,5369 | 0,5323 | 0,6675 | −0,0089 | [−0,0283; +0,0106] | 3/5 | 0,0436 |
| `E12(E11+L9)` | 0,6630 ± 0,0667 | 0,5365 | 0,5381 | 0,6688 | −0,0052 | [−0,0362; +0,0257] | 3/5 | 0,7355 |
| **`E13(E08+MLP)`** | **0,6381 ± 0,0575** | **0,5285** | **0,5049** | **0,6441** | **−0,0302** | **[−0,0375; −0,0228]** | **5/5** | **0,00338** |
| `E08+Blend(E12,E13)` | 0,6394 ± 0,0580 | 0,5285 | 0,5065 | 0,6450 | −0,0289 | [−0,0347; −0,0231] | 5/5 | 0,00339 |
| `E11+MLP(L9)` | 0,6437 ± 0,0604 | 0,5294 | 0,5132 | 0,6484 | −0,0246 | [−0,0369; −0,0123] | 5/5 | 0,8694 |
| `E11+Blend(E12,E13)` | 0,6435 ± 0,0602 | 0,5294 | 0,5130 | 0,6481 | −0,0248 | [−0,0367; −0,0129] | 5/5 | 0,8623 |

`E13(E08+MLP)` là cấu hình CV tốt nhất: thắng `E08` trên **5/5** fold, khoảng tin cậy 95% nằm trọn dưới 0, `DM p = 0,00338`, và `WI_2` hạ từ `1,2096` xuống `1,2017` (`E11+Blend` đạt `1,1992`). Trong `E08+Blend(E12,E13)`, Nested LOFO gán trọng số `w_dl = 1,0` ở 4/5 fold (`0,8` ở fold 1), cho thấy `E13` đóng góp gần như toàn bộ phần cải thiện.

![So sánh cấp L9 và tổng hợp cải tiến](../tv3_improvements/e13_l9_comparison.png)

### 12.4 Thiên lệch `FOODS` theo cửa hàng, phản ứng trễ và WAPE 28 ngày

Độ lệch (%) của ngành `FOODS` trên cả 10 cửa hàng (`foods_store_bias.csv`; âm là dự báo thấp):

| Mô hình | CA1 | CA2 | CA3 | CA4 | TX1 | TX2 | TX3 | WI1 | WI2 | WI3 | Tổng | Âm |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `E08` | −2,8 | −3,9 | −3,6 | −1,2 | −2,4 | −2,5 | −1,7 | −3,2 | −7,6 | −3,5 | −3,51 | 10/10 |
| `E11` | −3,6 | −4,4 | −4,2 | −2,1 | −3,4 | −3,1 | −2,5 | −3,7 | −8,5 | −4,5 | −4,25 | 10/10 |
| `E11-DIR` | −3,8 | −4,3 | −4,2 | −2,4 | −3,5 | −3,3 | −2,5 | −3,9 | −8,5 | −4,4 | −4,33 | 10/10 |
| `E12(E08+L9)` | −3,0 | −4,7 | −3,1 | −1,7 | −3,0 | −2,8 | −2,1 | −2,6 | −8,1 | −4,9 | −3,84 | 10/10 |
| **`E13(E08+MLP)`** | **−2,1** | −4,2 | **−1,8** | −1,3 | **−1,9** | **−1,6** | **−0,7** | **−2,5** | **−6,9** | −3,7 | **−2,86** | **10/10** |
| `E08+Blend` | −2,2 | −4,2 | −1,8 | −1,3 | −1,9 | −1,6 | −0,8 | −2,5 | −6,9 | −3,8 | −2,88 | 10/10 |
| `E11+MLP(L9)` | −2,4 | −4,4 | −2,0 | −1,7 | −2,3 | −1,8 | −1,0 | −2,7 | −7,2 | −4,2 | −3,16 | 10/10 |

Cải thiện rõ nhất ở `E13(E08+MLP)` (giảm tổng độ lệch từ −3,51% xuống −2,86%), nhưng **cả 10/10 cửa hàng vẫn dự báo thấp** (nặng nhất là `WI_2` −6,86%).

So sánh độ lệch theo xu hướng và WAPE tổng 28 ngày (%) với `MA28` (`trend_wape_diagnostics.csv`):

| Mô hình | Giảm >50% | Tăng >100% | WAPE L1 | Bang | Cửa hàng | Mặt hàng | L12 SKU |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `E08` | +29,10 | −25,41 | 2,48 | 2,90 | 3,48 | 18,47 | 30,81 |
| `E11` | +26,44 | −25,97 | 2,98 | 3,36 | 3,93 | 18,41 | 30,74 |
| `E11-DIR` | +29,06 | −27,34 | 3,06 | 3,48 | 4,06 | 18,79 | 31,02 |
| `E12(E08+L9)` | +28,62 | −25,47 | 2,72 | 3,04 | 3,51 | 18,48 | 30,77 |
| **`E13(E08+MLP)`** | +29,49 | −24,85 | **2,05** | **2,48** | **3,11** | 18,35 | 30,74 |
| `E11+MLP(L9)` | +27,33 | −25,15 | 2,24 | 2,68 | 3,31 | 18,25 | **30,68** |
| `MA28` | −44,19 | −2,04 | 3,53 | 3,95 | 4,38 | **17,20** | 30,77 |

`E13(E08+MLP)` giảm mạnh WAPE 28 ngày cấp gộp (toàn hệ thống **2,05%** so với `E08` 2,48% và `MA28` 3,53%), song **không loại bỏ được phản ứng trễ** (+29,49% / −24,85%) vì vẫn neo vào lịch sử bán `lag ≥ 28`.

## 13. Hạn chế và hướng cải thiện

**Hạn chế**

1. Chỉ có một kỳ Test 28 ngày, nên không biết điểm Test dao động bao nhiêu giữa các kỳ.
2. Điểm kiểm định hơi lạc quan vì số cây được chọn bằng dừng sớm trên chính fold dùng để chấm.
3. 22/28 ngày của Test thuộc tháng 5, tháng không có trong 5 fold.
4. Phản ứng trễ khi nhu cầu vừa thay đổi (giảm mạnh trên `E08-W`, nhưng chưa hết trên `E12`/`E13` do `lag ≥ 28`).
5. Thiên lệch âm của ngành `FOODS` vẫn xảy ra trên cả **10/10** cửa hàng ở mọi mô hình đã thử.
6. Không phân biệt được hết hàng với không có khách mua vì dữ liệu không có tồn kho. Nếu dùng dự báo để nhập hàng, điều này có thể tạo vòng lặp khiến thiếu hàng nặng thêm.
7. SHAP không phải quan hệ nhân quả; khớp với EDA không chứng minh mô hình đúng.

**Các cải tiến đã thử trên 5-fold CV (không mở lại Test):**

1. Mô hình theo tuần `E08-W` (mục 6.4): giảm phản ứng trễ nhưng WRMSSE không khác biệt rõ và thua fold 4.
2. `E11` (41 đặc trưng lịch sự kiện đầy đủ + xu hướng/nghi hết hàng nhân quả, mục 12.1): chưa vượt `E08` trung bình.
3. `E11-DIR` (ràng buộc đơn điệu chọn lọc theo giá, mục 12.1): sửa gần hết sai chiều giá nhưng WRMSSE tăng nhẹ nên giữ `keep_monotone=False`.
4. `E12` (LightGBM `L9` + điều hòa Nested LOFO, mục 12.2): cải thiện nhẹ (−0,0089, `DM p = 0,0436`).
5. `E13` (PyTorch MLP + Entity Embeddings `L9` + điều hòa Nested LOFO, mục 12.3): cải thiện mạnh nhất (−0,0302, thắng 5/5 fold, `DM p = 0,00338`).

**Hướng tiếp theo nếu đưa vào vận hành (chưa thực hiện):**

1. Kiểm chứng `E13(E08+MLP)` trên nhiều kỳ Test/cuốn chiếu ngoài mẫu trước khi thay thế `E08`.
2. Gắn cờ nghi hết hàng dựa trên dữ liệu tồn kho thực trước khi tái huấn luyện.
3. Theo dõi dịch chuyển phân bố (`PSI`, `KS-test`) và chấm lại `Realized WRMSSE` sau mỗi chu kỳ 28 ngày.

## Cách tạo lại kết quả

```bash
pytest -q
python -m m5_forecasting --stage evaluate                          # đánh giá OOF GĐ 5 (không đọc Test), khoảng 1 phút
python -m m5_forecasting.stage5                                    # như trên; thêm --steps ablation để huấn luyện lại ablation
python -m m5_forecasting.report_e08                                # bảng và hình E08
python -m m5_forecasting.benchmark --inference                     # đo suy luận & chuẩn bị
python -m m5_forecasting.benchmark --train E08                     # E00, E01, E08, E09, E10 (từng mô hình)
python -m m5_forecasting.improvements --steps e11,e12,summary      # E11, E11-DIR, E12, bảng tổng hợp CV
python -m m5_forecasting.dl_model                                  # E13 PyTorch MLP + Entity Embeddings (L9)
python -m m5_forecasting.final_test lock                           # đã khóa thì từ chối
python -m m5_forecasting.final_test open                           # đã mở thì từ chối
python -m m5_forecasting.demo                                      # tự dựng lại features_test.npy nếu thiếu
python reports/bao_cao_tv3/build_pdf.py                            # xuất BAO_CAO_TV3.pdf
```

Bảng gốc nằm ở `reports/stage5_*.csv`, `reports/weekly_E08/`, `reports/final_E08/`, `reports/benchmark_local/` và `reports/tv3_improvements/`.

## Tài liệu tham khảo

1. Makridakis, S., Spiliotis, E., Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. *International Journal of Forecasting*, 38(4), 1346–1364.
2. Diebold, F. X., Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
3. Lundberg, S. M., Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 30*.
4. Lundberg, S. M. et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56–67.
5. Ribeiro, M. T., Wu, T., Guestrin, C., Singh, S. (2020). Beyond accuracy: Behavioral testing of NLP models with CheckList. *ACL 2020*.
6. Mitchell, M. et al. (2019). Model cards for model reporting. *FAT\* 2019*.
7. Kapoor, S., Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9).
8. Raschka, S. (2018). Model evaluation, model selection, and algorithm selection in machine learning. arXiv:1811.12808.
