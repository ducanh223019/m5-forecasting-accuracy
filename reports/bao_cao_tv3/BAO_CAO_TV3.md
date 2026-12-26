# Báo cáo phần TV3: Đánh giá, phân tích lỗi, giải thích mô hình và demo

**Đề tài:** Dự báo nhu cầu bán lẻ phân cấp 28 ngày (M5 Forecasting Accuracy)

| Mục | Nội dung |
| :-- | :-- |
| Thành viên | TV3, Evaluation, XAI & Demo |
| Họ tên, MSSV | Đinh Huy Hoàng - 2451062013 |
| Mã nguồn phụ trách | `evaluate.py`, `stage5.py`, `demo.py`, `tests/test_behavior.py`, `notebooks/02-error-analysis.ipynb`, `models/MODEL_CARD.md` |
| Mô hình được đánh giá | `E08`, XGBoost với hàm mất mát Tweedie |

## Tóm tắt

Phần này đánh giá mô hình dự báo, tìm ra nó sai ở đâu và vì sao, kiểm tra nó dựa vào đâu để dự báo, rồi đưa vào một demo chạy tại chỗ. Trên 5 fold kiểm định theo thời gian, `E08` đạt **WRMSSE 0,668 ± 0,062**, thấp hơn Seasonal Naive 40,5%. Trên tập Test, chỉ mở một lần, `E08` đạt **0,674**, thấp hơn Seasonal Naive 26,1%. Mô hình tốt ở việc xếp đúng mức bán theo từng ngày, nhưng có ba điểm yếu rõ: phản ứng trễ khi nhu cầu vừa thay đổi, phản ứng sai chiều khi giảm giá, và thua trung bình 28 ngày ở tổng 28 ngày cấp gộp trên tập Test. Ở vòng hoàn thiện tiếp theo, nhóm đã rà soát đủ **100/100** mẫu lỗi, tối ưu RAM đỉnh bằng `QuantileDMatrix` streaming (`−25,2%` đỉnh HĐH ở fold 0), và thử nghiệm 4 giả thuyết cải tiến 1 biến/lần (`E11–E14`) **chỉ trên 5-fold CV `d_1..d_1913`** (không mở lại Test): cả 4 đều bị loại trên WRMSSE 12 cấp nên **`E08` tiếp tục là mô hình đơn được chọn**.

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
- Hàm kiểm định F 5×2cv đã viết trong `evaluate.py` nhưng không dùng cho kết quả nào ở đây.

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
| Kiểu nhu cầu | Erratic 0,939 · Smooth 0,942 · Lumpy 1,076 · Intermittent 1,085 |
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

**Ngưỡng RAM áp dụng là của máy cục bộ (24.576 MB).** `E08` vượt ngưỡng 12.288 MB của Colab; nếu áp ngưỡng Colab thì `E08` bị loại và ứng viên tốt nhất còn lại là `E09` (0,681). Thời gian của `E09` trong bảng chưa gồm 2.709 giây tìm tham số bằng Optuna.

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

Lấy 20 chuỗi đóng góp nhiều nhất vào WRMSSE cấp 12 ở mỗi fold. 100 mẫu chỉ gồm 27 mặt hàng; bốn mặt hàng `HOBBIES_1_354`, `HOBBIES_1_158`, `FOODS_3_120`, `FOODS_1_096` chiếm 63 mẫu. **Đã hoàn tất rà soát 100/100 mẫu** (`reviewed = True`, đồng bộ giữa `reports/bao_cao_E08/bang/ra_soat_100_mau.csv` và `reports/stage5_error_sample_100.csv`; bảng tổng hợp ở `reports/bao_cao_E08/bang/tong_hop_ra_soat_100_mau.csv`).

| Nguyên nhân chuẩn M5 (một mẫu có thể nhiều nhãn) | Luật gợi ý | Sau rà soát (100/100) | Chênh lệch |
| :-- | :-: | :-: | :-: |
| Hết hàng | 8 | **21** | +13 |
| Lễ hoặc SNAP | 31 | **12** | −19 |
| Đơn mua sỉ | 3 | **4** | +1 |
| Mặt hàng mới | 1 | **1** | 0 |
| Giảm giá | 0 | **0** | 0 |
| Không thuộc 5 nhóm chuẩn | 64 | **64** | 0 |

Trong **64 mẫu không thuộc 5 nhóm chuẩn**, rà soát tách rõ: **34** `dao động từng ngày`, **12** `dự báo thấp hệ thống` (tập trung ở `FOODS` bán nhanh như `FOODS_3_511@CA_1`), **10** thuần `phản ứng trễ` (**19** mẫu nếu tính cả các ca kết hợp với hết hàng/lễ/SKU mới), và **8** `đổi mức nhu cầu` đột ngột trong kỳ.

- **Xác nhận giả dược lễ/SNAP:** Dời lịch sự kiện đi 7–21 ngày, luật vẫn gắn nhãn 18,6–20,9% cửa sổ (so với 22,3% ở lịch thật). Rà soát tay loại **20/31** nhãn trùng hợp (7 ca thực chất là hết hàng rơi vào ngày SNAP/lễ, 3 ca phản ứng trễ, `#11` đơn mua sỉ, `#14` SKU mới và 8 ca dao động ngẫu nhiên), chỉ giữ 11 ca thật và bổ sung `#3` (tụt bán sát Giáng sinh `23–24/12`).
- **Luật hết hàng `>= 7` ngày bỏ sót nhiều đợt đứt bán ngắn:** Trong 11 mẫu đứt bán 3–6 ngày (`#2, #8, #15, #28, #30, #37, #45, #48, #51, #59, #94`), **8/11 mẫu là hết hàng thật** (gồm bộ ba `#45, #51, #59` mở đầu đợt hết hàng chuỗi `FOODS_3_120` kéo dài 16 ngày sang fold 3); 3 mẫu còn lại (`#15, #30, #94`) không phải hết hàng. Ngoài ra rà soát phát hiện thêm `#70` (đứt bán 13 ngày bị bỏ sót do `nz=61% < 70%`), 2 ca đứt ngắn 2 ngày tốc độ cao (`#10, #43`) và 2 ca di chứng hết hàng kỳ trước (`#22, #96`).
- **Đơn mua sỉ:** Bổ sung `#11` (`FOODS_3_120@TX_2` bùng `130–141` cái ngày `14–15/12`, bị luật bỏ sót vì trùng `Chanukah End`). Giảm giá giữ `0/100` (duy nhất `#65` giảm `-20,1%` nhưng đang hết hàng `a=0`).

![Cận trên cải thiện theo nguyên nhân](../bao_cao_E08/hinh/stage5_cause_ceilings.png)

Hình trên tính theo **luật gợi ý tự động trên toàn bộ 152.450 cửa sổ OOF** (5 fold × 30.490 chuỗi), cho biết WRMSSE giảm tối đa bao nhiêu nếu dự báo đúng hoàn toàn từng nhóm. Đơn mua sỉ là nguyên nhân cụ thể lớn nhất ngoài lễ/SNAP, chỉ 0,030 (con số 0,107 của lễ/SNAP quá lạc quan do nhãn trùng hợp đã kiểm chứng ở trên).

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

### 6.5 Thử nghiệm 4 cải tiến 1 biến/lần trên 5-fold CV (`E11–E14`, Giai đoạn C)

Bốn thí nghiệm 1 biến/lần được chạy **nghiêm ngặt trên 5-fold CV cố định `d_1..d_1913`** (`folds.csv`, `seed = 42`, mọi đặc trưng lịch sử bán `lag >= 28`, RTX 4060 CUDA streaming `chunk_days = 96`) nhằm kiểm chứng trực tiếp các điểm yếu của `E08`. **Tập Test `d_1914..d_1941` tuyệt đối không mở lại**; các dòng gốc `E00–E10` trong `reports/experiments.csv` và thư mục `reports/final_E08/` giữ nguyên toàn vẹn.

| Mã | Thay đổi duy nhất trên `E08` | WRMSSE 5-fold | Hiệu vs `E08` (CI 95% fold) | Thắng | p (DM) | Cấp 12 (CI 95%) | Quyết định |
| :-: | :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| **`E08`** | Tham chiếu (37 ĐT) | **0,6683 ± 0,0619** | — | — | — | — | **Giữ** |
| `E11` | +3 tỷ số xu hướng `lag >= 28` (40 ĐT) | 0,6753 ± 0,0547 | +0,0070 [−0,0110; +0,0250] | 2/5 | 0,348 | −0,0016 [−0,0027; −0,0004] | Loại |
| `E12` | +5 cờ nghi hết hàng `>= 3` ngày 0 (42 ĐT) | 0,6740 ± 0,0665 | +0,0058 [−0,0093; +0,0208] | 2/5 | 0,431 | −0,0025 [−0,0037; −0,0012] | Loại |
| `E13` | +5 tương tác `sự kiện × ngành` (42 ĐT) | 0,6704 ± 0,0678 | +0,0021 [−0,0239; +0,0281] | **4/5** | 0,782 | −0,0014 [−0,0025; −0,0004] | Loại |
| `E14` | Đơn điệu `−1` chỉ 3 biến giá tương đối (37 ĐT) | 0,6761 ± 0,0695 | +0,0078 [−0,0105; +0,0261] | 2/5 | 0,171 | +0,0017 [+0,0006; +0,0028] | Loại |

*Wilcoxon 5 fold:* `p = 0,4375` (`E11`, `E12`) và `p = 0,6250` (`E13`, `E14`). Vì **0/4** thí nghiệm đạt `keep` trên WRMSSE 12 cấp, không chạy tổ hợp có điều kiện `E15`.

- **`E11` (xu hướng nhân quả `lag >= 28`):** Độ lệch 5 nhóm xu hướng không cải thiện (`Giảm >50%`: `+29,1% → +28,4%`; `Tăng >100%`: `−25,4% → −26,3%`). Khẳng định gốc rễ phản ứng trễ là khoảng trống 27 ngày gần nhất không quan sát được, không phải thiếu tỷ số quá khứ.
- **`E12` (cờ nghi hết hàng nhân quả):** Cải thiện cấp 12 lớn nhất (`−0,0025`), nhưng `FOODS` vẫn bị dự báo thấp ở **10/10 cửa hàng** (trung bình `−3,23% → −3,71%`, `WI_2` `−7,60% → −8,22%`) và nhóm `>= 10` cái/ngày lệch `−6,29% → −6,48%`.
- **`E13` (tương tác `sự kiện × ngành hàng` nhân quả):** Thắng `E08` ở **4/5 fold** (fold 0, 2, 3, 4), cải thiện cấp 12 (`−0,0014`) và giảm MAE trên 13 sự kiện kiểm định từ **`0,0491` xuống `0,0444`** (Giáng sinh dự báo `0,039 → 0,006` so với thực tế `0,0004`, SHAP nhóm sự kiện `0,178 → 0,054`; SuperBowl `1,036 → 1,007`), nhưng tăng mạnh ở fold 1 (`0,6962 → 0,7356`) khiến trung bình 5 fold tăng `+0,0021` nên bị loại.
- **`E14` (đơn điệu chỉ trên 3 biến giảm giá tương đối):** Giảm mức phạt WRMSSE **3,3 lần** so với ràng buộc cả 5 biến giá ở mục 7 (`+0,0078` vs `+0,0256`) và sửa triệt để CheckList `DIR` (mục 9.1), nhưng vẫn làm xấu cả WRMSSE 12 cấp lẫn cấp 12 nên bị loại. Nguồn: `reports/stage_c_*.csv`, `reports/stage_c_summary.json`.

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

### 9.1 Kiểm thử hành vi (CheckList) — trước và sau thử nghiệm `E14`

| Loại | Phép thử | `E08` (đạt / tỷ số tổng) | `E14` (đơn điệu 3 biến giá) | Đọc kết quả |
| :-: | :-- | :-: | :-: | :-- |
| INV | Đảo thứ tự dòng, dự báo giữ nguyên | 100,0% (×1,000) | 100,0% (×1,000) | Đạt tuyệt đối |
| DIR | Tăng lịch sử bán 1,5 lần, dự báo tăng | 92,8% (×1,436) | 92,7% (×1,434) | Tốt, ổn định |
| MFT | Lịch sử toàn 0, dự báo dưới 0,5 | 69,9% (×0,347) | 71,6% (×0,344) | Thực tế nhóm này bán TB 0,53 cái/ngày |
| DIR | Giảm giá 20% (5 biến giá), không giảm | **52,8% (×0,810)** | **94,4% (×1,124)** | `E08` lỗi (−19,0%); `E14` sửa được (+12,4%) |
| DIR | Giảm giá tương đối 20% (3 biến promo) | **50,7% (×0,808)** | **100,0% (×1,141)** | `E14` đạt 100%, nhưng WRMSSE +0,0078 |

**Chứng minh nguyên nhân gốc (`reports/stage_c_price_dir_diagnosis.csv`):** Khi giảm 20% riêng từng nhóm biến giá trên `E08`, `sell_price` tuyệt đối (`×0,992`, đạt `59,4%`) và `price_rel_to_dept` (`×0,989`, đạt `62,2%`) gần như trung tính; chỉ giảm **3 biến giảm giá tương đối** (`price_rel_to_hist`, `price_rel_to_max`, `price_momentum_7d`) đã tạo tỷ số tổng **`×0,808` (`−19,2%`, đạt `50,7%`)** — giải thích gần như toàn bộ mức giảm `−19,0%`. Trong dữ liệu quan sát M5 (chỉ `0,7–1,7%` giá thay đổi mỗi tuần), các đợt giá tụt sâu dưới lịch sử SKU chủ yếu là **xả kho cuối vòng đời (clearance markdown)** khi sức mua suy giảm. `E14` xác nhận cơ chế này nhưng vẫn phải đánh đổi WRMSSE (`+0,0078` trên 5-fold CV) nên bị loại (`E11–E13` giữ `INV = 100%`, `DIR` lịch sử bán `92,7–93,6%`, `DIR` giá 5 biến `49,3–51,2%`). **Giữ nguyên cảnh báo: không dùng `E08` để mô phỏng khuyến mãi.**

### 9.2 Kiểm thử tự động

`pytest -q` qua **135/135** khi có dữ liệu thô trong `data_raw/`; trên clone mới chưa có dữ liệu thô là 132 qua, 3 bỏ qua (3 bài demo cần dựng đặc trưng từ dữ liệu thô), 0 lỗi (đo trên Linux, Python 3.12). Gồm 55 test ở `tests/test_behavior.py`, 41 test ở `tests/test_data.py` và 39 test ở `tests/test_pipeline.py`: công thức RMSSE/WRMSSE, tổng hợp 12 cấp, kiểm định thống kê, hành vi, chống rò rỉ `L3.1/L3.2` cho mọi đặc trưng mới (`E11–E13`), khớp bit-for-bit streaming `QuantileDMatrix`, ràng buộc đơn điệu `E14`, hợp đồng đầu vào của demo, dự báo demo trùng Test đã khóa, đồng bộ 100/100 mẫu lỗi và tính nhất quán xuyên suốt các báo cáo.

## 10. Demo sản phẩm

Demo Gradio chạy tại chỗ, đã thử khi chặn mạng ngoài.

![Giao diện demo](hinh/demo.png)

**Chức năng:** chọn cửa hàng và mặt hàng; xem 28 ngày lịch sử, 28 ngày dự báo, Seasonal Naive và thực tế; biểu đồ SHAP waterfall cho từng ngày; tab kiểm tra đầu vào bằng Pydantic.

**Nhất quán với lúc chấm điểm:** demo dùng đúng mô hình và ma trận đặc trưng đã khóa, nên số trên màn hình trùng số đã chấm trên Test.

```bash
python -m m5_forecasting.demo      # mở http://127.0.0.1:7860
```

Cần có `reports/final_E08/e08_final.ubj`. Nếu file `features_test.npy` (khoảng 126 MB, không nằm trong Git) chưa có sẵn trên đĩa, `demo.py` tự động tái dựng nhân quả đúng ma trận đặc trưng trong RAM chỉ từ `d_1..d_1913` (không đọc nhãn Test, khớp dự báo Test đã khóa trong `3,8×10⁻⁶`).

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
| `E11` | GĐ C: +3 tỷ số xu hướng `lag >= 28` (GPU, loại) | 893,8 | 15.659 | 0,675 |
| `E12` | GĐ C: +5 cờ hết hàng nhân quả (GPU, loại) | 961,9 | 16.576 | 0,674 |
| `E13` | GĐ C: +5 tương tác sự kiện × ngành (GPU, loại) | 962,9 | 15.477 | 0,670 |
| `E14` | GĐ C: đơn điệu 3 biến giá tương đối (GPU, loại) | 814,4 | 14.282 | 0,676 |

`E09` cần thêm 2.708,7 giây tìm tham số bằng Optuna. Các thí nghiệm `E11–E14` chỉ đánh giá trên 5-fold CV `d_1..d_1913` với lấy mẫu RSS đối xứng trong `DataIter.next()` (đỉnh HĐH lần lượt `19.570`, `20.681`, `19.589`, `17.903 MB`). Các thí nghiệm không cùng thiết bị (`E07`, `E08`, `E11–E14` dùng GPU), nên **không so tốc độ giữa các thuật toán bằng bảng này**.

### 11.2 Đo lại trên cùng một máy, chỉ dùng CPU

Intel Core i9-14900K, 30,6 GB RAM. Thời gian train gồm dựng đặc trưng, huấn luyện, dự báo và chấm 5 fold, không gồm nạp CSV.

| Mô hình | Train 5 fold (s) | RAM đỉnh (MB) | 1 mặt hàng × 28 ngày, p50 / p95 (ms) | 30.490 chuỗi × 28 ngày (ms) |
| :-- | :-: | :-: | :-: | :-: |
| Seasonal Naive | 4,7 | 4.016 | 0,002 / 0,003 | 0,3 |
| LightGBM cơ sở | 883,6 | 7.441 | 0,18 / 0,21 | 467 |
| **`E08`** | 2.297,8 | 19.621 | **0,13 / 0,14** | **175** |
| `E09` | 933,5 | 16.039 | 0,17 / 0,18 | 636 |
| `E10`, đầu-cuối | **3.270,9** | 19.621 | 0,38 / 0,42 | 861 |

Trên CPU, `E08` train chậm hơn `E09` khoảng 2,5 lần nhưng dự báo nhanh nhất trong các mô hình có học. Mỗi mô hình chỉ đo một lượt train; `E08` bị dừng hai lần do gần hết RAM rồi chạy tiếp từ fold đã lưu, nên số `2.297,8 s` có thể hơi cao. Bảng đo đồng bộ trên `i9-14900K` được giữ nguyên để so sánh công bằng cả 5 mô hình trên cùng phần cứng, không ghi đè riêng `E08` từ CPU khác.

### 11.3 Thời gian dự báo

| Bước | Thời gian |
| :-- | :-: |
| Nạp dữ liệu (một lần) | 5,5 giây |
| Dựng đặc trưng (một lần) | 12,5 giây |
| Dự báo 1 mặt hàng × 28 ngày, mô hình cuối | 0,21 ms (p95: 0,32 ms) |
| Một lượt trong demo, gồm đọc đặc trưng | khoảng 3 ms |

Số mili giây chỉ tính khi đặc trưng đã có sẵn, không gồm thời gian dựng đặc trưng.

### 11.4 Mô hình cuối và các ngưỡng

Mô hình cuối (`d_1..d_1913`, CPU, 212 cây) train trong **336,4 giây**, RAM đỉnh **17.079 MB**. Thử nghiệm `E08-W` cần train thêm 15 mô hình, khoảng 18 phút trên RTX 5070 Ti.

| Ràng buộc | Đo được | Ngưỡng | Kết quả |
| :-- | :-: | :-: | :-: |
| Train 5 fold của `E08` | 595,6 s (GPU); 2.297,8 s (CPU) | ≤ 2.700 s | Đạt |
| RAM đỉnh, mô hình cuối | 17.079 MB | ≤ 12.288 MB (Colab) | **Không đạt** |
| | | ≤ 24.576 MB (máy cục bộ) | Đạt |
| Dự báo không âm, không NaN | nhỏ nhất 0,019 | ≥ 0 | Đạt |
| Mặt hàng mới, RMSSE có trọng số (dưới 56 ngày bán) | 0,73 lần | ≤ 1,25 lần | Đạt |
| Mặt hàng mới, `evaluate_cold_start_bound()`, OOF `E08` đã lưu | **1,72 lần** | ≤ 1,25 lần | **Không đạt** |
| Như trên, sau bước đặt 0 cho SKU chưa mở bán | 0,92 lần | ≤ 1,25 lần | Đạt |

**Vì sao có hai con số 0,73 và 1,72:** cùng một file OOF nhưng hai cách đo. `disaggregate_scores()` gán trọng số theo doanh thu 28 ngày cuối của Train, nên SKU chưa từng bán có trọng số 0 và lỗi ở nhóm này không hiện ra. `evaluate_cold_start_bound()` tính RMSE không trọng số và tách riêng nhóm SKU chưa có giá trong Train (chỉ có ở fold 0–2); đây là cách dùng cho ngưỡng 1,25 lần.

| OOF | SKU chưa có giá trong Train, fold 0 / 1 / 2 | SKU mới (fold cao nhất) | Kết quả |
| :-- | :-: | :-: | :-: |
| `E08`, bản đã lưu | **1,724 / 1,585** / 0,932 | 0,868 | **Không đạt** |
| `E08`, sau khi đặt 0 | 0,916 / 0,863 / 0,816 | 0,868 | Đạt |
| `E11` | 0,916 / 0,875 / 0,818 | 0,857 | Đạt |
| `E12` | 0,918 / 0,841 / 0,811 | 0,866 | Đạt |
| `E13` | 0,916 / 0,903 / 0,848 | 0,866 | Đạt |
| `E14` | 0,916 / 0,853 / 0,858 | 0,867 | Đạt |

OOF của `E08` được lưu trước khi có bước `apply_causal_release_zero_mask()`. Bước này chỉ dùng giá đã biết trước, đổi 1.065 ô và làm WRMSSE trung bình đổi +0,00005. OOF của `E11–E14`, mô hình cuối và demo đều đã áp bước này.

### 11.5 Tối ưu RAM đỉnh ở Giai đoạn C (`reports/stage_c_ram_benchmark.json`)

Chia khối chuỗi (`series_chunk = 4096`) khi ép `float64 → float32` ở bước dựng đặc trưng và streaming theo khối 96 ngày (`chunk_days = 96`) vào `xgb.QuantileDMatrix` (giải phóng ngay `X_va/dtrain/dval/bst` sau mỗi fold). Đo đối xứng trong các tiến trình độc lập trên cùng máy RTX 4060 CUDA cho `E08_SPEC`:

| Chế độ đo (`E08_SPEC`, CUDA) | RAM đỉnh HĐH (`os_peak_wset`) | RSS lấy mẫu đối xứng | Thời gian | WRMSSE |
| :-- | :-: | :-: | :-: | :-: |
| Nguyên khối (Monolithic), Fold 0 | 22.665,6 MB | 18.938,3 MB | 160,7 s | 0,669130 |
| Streaming (`chunk_days = 96`), Fold 0 | **16.959,5 MB (−25,2%)** | **13.348,0 MB (−29,5%)** | 211,4 s | 0,669130 |
| Streaming (`chunk_days = 96`), đủ 5 fold | 18.011,7 MB | 14.120,1 MB | 931,2 s | 0,668324 |

Streaming cắt **`5.706,1 MB` (`−25,2%`)** đỉnh bộ nhớ HĐH và **`5.590,3 MB` (`−29,5%`)** RSS lấy mẫu mà giữ khớp tuyệt đối Fold 0 (`0,000000`) và lệch chỉ `+4,7×10⁻⁵` ở 5 fold (cùng `best_iters = [500, 212, 256, 142, 207]`). Toàn bộ 5 fold đạt ngưỡng máy cục bộ `24.576 MB` (`configs/local.yaml`), nhưng vẫn vượt ngưỡng Colab `12.288 MB` (`configs/base.yaml`) do bước lượng tử hóa C++ của `QuantileDMatrix` trên ~45,5 triệu dòng.

## 12. Hạn chế và hướng cải thiện

**Hạn chế**

1. Chỉ có một kỳ Test 28 ngày, nên không biết điểm Test dao động bao nhiêu giữa các kỳ.
2. Điểm kiểm định hơi lạc quan vì số cây được chọn bằng dừng sớm trên chính fold dùng để chấm.
3. 22/28 ngày của Test thuộc tháng 5, tháng không có trong 5 fold.
4. Phản ứng trễ khi nhu cầu vừa thay đổi.
5. Không phân biệt được hết hàng với không có khách mua vì dữ liệu không có tồn kho. Nếu dùng dự báo để nhập hàng, điều này có thể tạo vòng lặp khiến thiếu hàng nặng thêm.
6. SHAP không phải quan hệ nhân quả; khớp với EDA không chứng minh mô hình đúng.

**Hướng cải thiện — kết quả kiểm chứng trên 5-fold CV và bước mở rộng ngoài dữ liệu M5:**

1. Mô hình theo tuần `E08-W` (đã thử, mục 6.4): giảm mạnh phản ứng trễ và WAPE cấp 12, nhưng WRMSSE 12 cấp chưa khác biệt và fold 4 xấu đi → chưa thay `E08`.
2. Đặc trưng xu hướng `lag >= 28` (`E11`, mục 6.5): cấp 12 giảm `−0,0016` nhưng không khắc phục phản ứng trễ và WRMSSE tăng `+0,0070` → loại.
3. Cờ nghi hết hàng nhân quả (`E12`, mục 6.5): cải thiện cấp 12 tốt nhất (`−0,0025`) nhưng `FOODS` vẫn âm `10/10` cửa hàng, WRMSSE tăng `+0,0058` → loại; cần dữ liệu tồn kho thực tế.
4. Tương tác `sự kiện × ngành hàng` nhân quả (`E13`, mục 6.5): thắng `4/5` fold và giảm MAE 13 sự kiện (`0,0491 → 0,0444`), nhưng fold 1 tăng `+0,0394` khiến WRMSSE tăng `+0,0021` → loại.
5. Ràng buộc đơn điệu chỉ trên 3 biến giảm giá tương đối (`E14`, mục 6.5 & 9.1): sửa CheckList `DIR` lên `94,4%`/`100,0%` với mức phạt nhỏ hơn 3,3× bản ablation 5 biến, nhưng WRMSSE vẫn tăng `+0,0078` → loại; giữ cảnh báo khuyến mãi.
6. Nếu triển khai thật: tích hợp dữ liệu tồn kho/stockout thời gian thực, theo dõi dịch chuyển phân bố (`PSI`, `KS-test`) và chấm lại WRMSSE sau mỗi chu kỳ 28 ngày.

## Cách tạo lại kết quả

```bash
pytest -q
python -m m5_forecasting --stage evaluate   # đánh giá OOF GĐ 5, không đọc Test (khoảng 1 phút)
python -m m5_forecasting.stage5             # như trên; thêm --steps ablation để huấn luyện lại ablation
python -m m5_forecasting.report_e08         # bảng và hình
python -m m5_forecasting.stage_c --steps ram,e11,e12,e13,e14,diagnostics  # chạy lại RAM & E11–E14 (mặc định chỉ chạy diagnostics)
python -m m5_forecasting.final_test lock    # đã khóa thì từ chối
python -m m5_forecasting.final_test open    # đã mở thì từ chối
python -m m5_forecasting.demo
```

Bảng gốc nằm ở `reports/experiments.csv`, `reports/stage5_*.csv`, `reports/stage_c_*.csv/.json`, `reports/bao_cao_E08/bang/`, `reports/weekly_E08/` và `reports/final_E08/`.

## Tài liệu tham khảo

1. Makridakis, S., Spiliotis, E., Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. *International Journal of Forecasting*, 38(4), 1346–1364.
2. Diebold, F. X., Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
3. Lundberg, S. M., Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 30*.
4. Lundberg, S. M. et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56–67.
5. Ribeiro, M. T., Wu, T., Guestrin, C., Singh, S. (2020). Beyond accuracy: Behavioral testing of NLP models with CheckList. *ACL 2020*.
6. Mitchell, M. et al. (2019). Model cards for model reporting. *FAT\* 2019*.
7. Kapoor, S., Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9).
8. Raschka, S. (2018). Model evaluation, model selection, and algorithm selection in machine learning. arXiv:1811.12808.
