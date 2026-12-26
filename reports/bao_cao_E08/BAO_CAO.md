# Báo cáo đánh giá và giải thích mô hình E08

**Bài toán:** dự báo lượng bán 28 ngày cho 30.490 cặp mặt hàng × cửa hàng của Walmart (dữ liệu M5).
**Mô hình được chọn:** `E08`, XGBoost với hàm mất mát Tweedie.
**Phạm vi số liệu:** 5 fold kiểm định, `d_1774..d_1913` (07/12/2015 đến 24/04/2016). Điểm cuối cùng trên tập Test `d_1914..d_1941` ở mục 4.6; các phân tích còn lại dựa trên kiểm định.

## Tóm tắt

**Trên tập Test (mở một lần), `E08` đạt WRMSSE 0,674**, thấp hơn Seasonal Naive 26,1%. Ở tổng 28 ngày cấp gộp, `E08` thua trung bình 28 ngày (mục 4.6). Các số dưới đây là kết quả kiểm định.

1. **`E08` đạt WRMSSE 0,668 ± 0,062**, thấp hơn Seasonal Naive 40,5% và thấp hơn LightGBM cơ sở 21,3%. `E08` tốt hơn cả hai mốc ở cả 5 fold.
2. **Dự báo tốt ở cấp gộp.** Tổng 28 ngày sai trung bình 2,5% ở toàn hệ thống và 3,5% ở từng cửa hàng.
3. **Dự báo yếu ở từng mặt hàng tại từng cửa hàng.** Tổng 28 ngày sai 30,8%, chỉ ngang cách lấy trung bình 28 ngày gần nhất.
4. **Điểm yếu lớn nhất là phản ứng trễ.** Hàng vừa tăng trên gấp đôi bị dự báo thấp 25%; hàng vừa giảm trên một nửa bị dự báo cao 29%. Hiện tượng lặp lại ở cả 5 fold. Nguyên nhân là mọi đặc trưng lịch sử bán đều lùi ít nhất 28 ngày.
5. **Mô hình học đúng các quy luật chính của dữ liệu:** cuối tuần, SNAP và Giáng sinh. Với các sự kiện nhỏ hơn thì chỉ khớp một phần.
6. **Không dùng `E08` để mô phỏng giảm giá:** khi giảm giá 20%, tổng dự báo lại giảm 19%.
7. **Đã thử mỗi tuần một mô hình (`E08-W`, mục 6.5).** Sai số tổng 28 ngày ở cấp mặt hàng × cửa hàng giảm từ 30,8% xuống 28,6% và phản ứng trễ giảm rõ, nhưng WRMSSE gần như không đổi (0,668 → 0,664).
8. **Đã thử 4 cải tiến 1 biến/lần trên 5-fold CV (`E11–E14`, mục 6.6) và tối ưu RAM đỉnh (mục 10).** Cả 4 thí nghiệm đều bị loại trên WRMSSE 12 cấp (`E11` xu hướng `+0,0070`; `E12` cờ hết hàng `+0,0058`; `E13` sự kiện × ngành hàng `+0,0021`, thắng 4/5 fold và giảm MAE 13 sự kiện `0,0491 → 0,0444`; `E14` đơn điệu chỉ trên 3 biến giảm giá tương đối kéo CheckList DIR lên `94,4%`/`100,0%` nhưng WRMSSE tăng `+0,0078`). Streaming theo khối ngày giảm RAM đỉnh hệ điều hành `5.706,1 MB` (`−25,2%`) ở fold 0. **`E08` vẫn là mô hình đơn được chọn; tập Test không được mở lại.**

---

## 1. Bài toán và dữ liệu

| Mục | Giá trị |
| :-- | :-- |
| Số chuỗi cấp đáy | 30.490 (3.049 mặt hàng × 10 cửa hàng) |
| Số chuỗi ở cả 12 cấp | 42.840 |
| Khu vực | 3 bang: CA (4 cửa hàng), TX (3), WI (3) |
| Ngành hàng | FOODS, HOBBIES, HOUSEHOLD (7 nhóm hàng) |
| Thời gian dùng để huấn luyện và kiểm định | `d_1..d_1913`, từ 29/01/2011 |
| Đầu ra | Lượng bán từng ngày trong 28 ngày tới, không âm |

Ba đặc điểm của dữ liệu ảnh hưởng trực tiếp đến cách làm:

- **Nhiều số 0:** 59,7% ô dữ liệu sau khi mở bán bằng 0. Vì vậy dùng hàm mất mát Tweedie và không dùng MAPE.
- **Số 0 cấu trúc:** 21,1% ô dữ liệu thuộc giai đoạn mặt hàng chưa mở bán. Các dòng này bị loại khỏi tập huấn luyện.
- **Phần lớn mặt hàng bán thưa:** theo phân loại Syntetos–Boylan sau khi mở bán, 72,8% chuỗi là Intermittent, 18,3% là Lumpy; chỉ 6,2% là Smooth.

## 2. Mô hình E08

| Thành phần | Cấu hình |
| :-- | :-- |
| Thuật toán | XGBoost, một mô hình chung cho mọi chuỗi |
| Hàm mất mát | Tweedie, `variance_power = 1,1` |
| Tham số chính | `learning_rate = 0,05`, `max_depth = 8`, `min_child_weight = 50`, `subsample = 0,8`, `colsample_bytree = 0,8` |
| Số cây | Tối đa 500, dừng sớm sau 50 vòng; thực tế 500, 212, 256, 142, 207 ở fold 0 đến 4 |
| Xử lý sau | Cắt về 0 nếu âm; đặt 0 cho mặt hàng chưa mở bán |

Mô hình dùng 37 đặc trưng:

| Nhóm | Số lượng | Nội dung |
| :-- | :-: | :-- |
| Mã định danh | 5 | Mặt hàng, nhóm hàng, ngành hàng, cửa hàng, bang |
| Lịch và sự kiện | 9 | Thứ, ngày, tháng, năm, tên và loại sự kiện, số ngày đến sự kiện kế tiếp |
| SNAP | 5 | Cờ SNAP từng bang, SNAP đang hiệu lực, SNAP × FOODS |
| Giá | 5 | Giá bán, giá so với lịch sử, với mức cao nhất, với nhóm hàng, biến động 7 ngày |
| Lịch sử bán | 13 | Lag 28, 35, 42, 56; trung bình, độ lệch chuẩn, lớn nhất theo cửa sổ 7–56 ngày; tỷ lệ ngày 0; số ngày từ lần bán cuối |

**Mọi đặc trưng lịch sử bán đều lùi ít nhất 28 ngày.** Cách này tránh rò rỉ dữ liệu tương lai và cho phép dự báo cả 28 ngày bằng một mô hình. Cái giá phải trả được phân tích ở mục 6.2.

## 3. Cách đánh giá

**Chia dữ liệu:** 5 fold theo thời gian. Mỗi fold huấn luyện trên toàn bộ quá khứ rồi dự báo 28 ngày kế tiếp; các kỳ kiểm định không chồng nhau.

| Fold | Kỳ kiểm định | Thời gian |
| :-: | :-- | :-- |
| 0 | `d_1774..d_1801` | 07/12/2015 – 03/01/2016 |
| 1 | `d_1802..d_1829` | 04/01 – 31/01/2016 |
| 2 | `d_1830..d_1857` | 01/02 – 28/02/2016 |
| 3 | `d_1858..d_1885` | 29/02 – 27/03/2016 |
| 4 | `d_1886..d_1913` | 28/03 – 24/04/2016 |

**Độ đo:**

- **WRMSSE** là độ đo chính. Nó lấy trung bình sai số ở 12 cấp gộp, có trọng số theo doanh thu. Càng thấp càng tốt.
- **WAPE** là tổng sai số tuyệt đối chia tổng lượng bán, dùng để đọc sai số theo phần trăm.
- **Độ lệch** là tổng dự báo so với tổng thực tế. Âm nghĩa là dự báo thấp.

**Mốc so sánh:**

- **Seasonal Naive (`E00`):** lặp lại tuần gần nhất.
- **MA28:** mỗi ngày dự báo bằng trung bình 28 ngày gần nhất.
- **LightGBM cơ sở (`E01`):** chỉ có mã định danh, lịch và giá; không có lịch sử bán.

## 4. Kết quả

### 4.1 Điểm WRMSSE

| Mô hình | Trung bình ± độ lệch chuẩn | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| MA28 | 1,188 ± 0,085 | 1,335 | 1,226 | 1,155 | 1,091 | 1,135 |
| Seasonal Naive (`E00`) | 1,124 ± 0,192 | 1,471 | 1,166 | 1,074 | 0,938 | 0,969 |
| LightGBM cơ sở (`E01`) | 0,850 ± 0,066 | 0,906 | 0,846 | 0,923 | 0,837 | 0,736 |
| **XGBoost (`E08`)** | **0,668 ± 0,062** | **0,669** | **0,696** | **0,728** | **0,697** | **0,550** |

![WRMSSE từng fold](hinh/wrmsse_theo_fold.png)

Mức chênh lệch có đáng tin không:

| So sánh | Hiệu WRMSSE | CI 95% theo fold | Số fold thắng | p (Diebold–Mariano) |
| :-- | :-: | :-: | :-: | :-: |
| `E08` − `E00` | −0,455 | [−0,718; −0,192] | 5/5 | 0,001 |
| `E08` − `E01` | −0,181 | [−0,229; −0,133] | 5/5 | < 0,001 |

Cả hai khoảng tin cậy đều nằm dưới 0. Không dùng kiểm định Wilcoxon để kết luận, vì với 5 fold p-value nhỏ nhất có thể đạt là 0,0625.

### 4.2 Điểm theo 12 cấp

| Cấp | `E08` | Seasonal Naive | MA28 |
| :-- | :-: | :-: | :-: |
| 1. Toàn hệ thống | **0,412** | 0,944 | 1,247 |
| 2. Bang | **0,475** | 0,962 | 1,204 |
| 3. Cửa hàng | **0,553** | 1,004 | 1,182 |
| 4. Ngành hàng | **0,464** | 1,009 | 1,246 |
| 5. Nhóm hàng | **0,532** | 1,115 | 1,288 |
| 6. Bang × ngành | **0,537** | 1,033 | 1,199 |
| 7. Bang × nhóm | **0,605** | 1,108 | 1,226 |
| 8. Cửa hàng × ngành | **0,624** | 1,069 | 1,165 |
| 9. Cửa hàng × nhóm | **0,691** | 1,123 | 1,174 |
| 10. Mặt hàng | **1,048** | 1,357 | 1,155 |
| 11. Mặt hàng × bang | **1,036** | 1,360 | 1,097 |
| 12. Mặt hàng × cửa hàng | **1,043** | 1,399 | 1,074 |

`E08` tốt nhất ở cả 12 cấp. Lợi thế rất lớn ở cấp 1–9 nhưng nhỏ ở cấp 10–12: tại cấp 12, `E08` chỉ thấp hơn MA28 2,9%.

![Điểm theo cấp](hinh/stage5_level_scores.png)

### 4.3 Sai số theo phần trăm

| Cấp gộp | Tổng 28 ngày: `E08` | Naive | MA28 | Từng ngày: `E08` | Naive | MA28 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: |
| Toàn hệ thống | **2,5%** | 6,1% | 3,5% | **4,7%** | 10,3% | 13,5% |
| Bang | **2,9%** | 6,4% | 4,0% | **6,0%** | 11,6% | 14,4% |
| Cửa hàng | **3,5%** | 6,8% | 4,4% | **7,3%** | 12,9% | 15,5% |
| Cửa hàng × ngành hàng | **4,5%** | 8,3% | 5,1% | **9,0%** | 15,4% | 16,8% |
| Cửa hàng × nhóm hàng | **5,4%** | 9,5% | 6,2% | **10,8%** | 17,6% | 18,4% |
| Mặt hàng, cộng 10 cửa hàng | 18,5% | 19,7% | **17,2%** | **34,6%** | 42,2% | 36,9% |
| Mặt hàng × cửa hàng | 30,8% | 38,2% | 30,8% | 78,0% | 91,5% | **77,6%** |

![Sai số theo cấp](hinh/sai_so_theo_cap.png)

- **Ở cấp cửa hàng trở lên, `E08` hơn rõ.** Lợi thế lớn nhất là ở từng ngày, vì mô hình biết ngày nào đông, ngày nào vắng.
- **Ở cấp mặt hàng, `E08` không hơn MA28 nếu tính bằng WAPE.** Một phần do bản chất độ đo: WAPE có lợi cho dự báo gần trung vị, còn `E08` được huấn luyện để dự báo trung bình. Tính theo sai số bình phương (bảng 4.2), `E08` vẫn nhỉnh hơn.

### 4.4 Theo thời gian

![Tổng lượng bán theo ngày](hinh/tong_ban_theo_ngay.png)

| Fold | Thực tế (cái) | Dự báo (cái) | Độ lệch |
| :-: | :-: | :-: | :-: |
| 0 | 1.007.758 | 1.004.848 | −0,3% |
| 1 | 1.093.558 | 1.041.397 | **−4,8%** |
| 2 | 1.175.668 | 1.115.076 | **−5,2%** |
| 3 | 1.176.067 | 1.153.413 | −1,9% |
| 4 | 1.183.626 | 1.185.145 | +0,1% |

Fold 1 và 2 bị dự báo thấp đúng lúc tổng lượng bán đang tăng: +8,5% ở fold 1 và +7,5% ở fold 2, so với fold liền trước. Điều này phù hợp với hiện tượng phản ứng trễ ở mục 6.2.

| Tuần trong kỳ dự báo | WAPE từng ngày, cấp cửa hàng | WAPE từng ngày, cấp mặt hàng × cửa hàng |
| :-: | :-: | :-: |
| 1 | 6,7% | 78,3% |
| 2 | 6,7% | 77,4% |
| 3 | 8,1% | 78,2% |
| 4 | 7,9% | 78,4% |

Ở cấp mặt hàng, tuần đầu không chính xác hơn tuần cuối. Thông thường ngày gần phải dễ đoán hơn; ở đây mô hình không dùng dữ liệu của 27 ngày gần nhất nên không có lợi thế đó.

### 4.5 Theo cửa hàng, ngành hàng và mức bán

![Cửa hàng và ngành hàng](hinh/cua_hang_nganh_hang.png)

- **`E08` tốt hơn Seasonal Naive ở 29/30 ô** cửa hàng × ngành hàng, và tốt hơn MA28 ở 23/30 ô.
- **Kém nhất là `WI_2`:** HOUSEHOLD sai 8,7%, FOODS sai 8,2% và bị dự báo thấp 7,6%.
- **FOODS bị dự báo thấp ở cả 10 cửa hàng**, từ 1,2% đến 7,6%.

| Tốc độ bán 28 ngày trước đó | Tỷ trọng số chuỗi | Tỷ trọng lượng bán | WAPE tổng 28 ngày | Độ lệch |
| :-- | :-: | :-: | :-: | :-: |
| Dưới 0,5 cái/ngày | 47,4% | 10,8% | 66,8% | +6,8% |
| 0,5 đến dưới 2 | 36,8% | 28,8% | 31,2% | −1,9% |
| 2 đến dưới 10 | 14,4% | 41,7% | 25,0% | −3,5% |
| Từ 10 trở lên | 1,5% | 18,8% | 22,4% | **−6,3%** |

Hàng bán càng nhanh thì sai số phần trăm càng nhỏ, nhưng lại bị dự báo thấp nhiều hơn.

RMSSE cấp 12 có trọng số doanh thu, theo từng nhóm:

| Trục | Kết quả của `E08` |
| :-- | :-- |
| Bang | TX 1,006 · CA 1,035 · WI 1,092 |
| Ngành hàng | HOUSEHOLD 1,011 · HOBBIES 1,048 · FOODS 1,059 |
| Nhóm hàng tốt nhất và kém nhất | HOUSEHOLD_2 0,919 · FOODS_2 1,201 |
| Kiểu nhu cầu | Erratic 0,939 · Smooth 0,942 · Lumpy 1,076 · Intermittent 1,085 |
| Mặt hàng có dưới 56 ngày bán | 6,147, dự báo cao 25%; chỉ 134 cửa sổ, 0,05% doanh thu |

### 4.6 Kết quả trên tập Test

Tập Test `d_1914..d_1941` (25/04 đến 22/05/2016) được mở **một lần** ngày 25/12/2026. Cấu hình, mô hình và dự báo được khóa mã băm trước khi đọc nhãn. Mô hình cuối huấn luyện trên `d_1..d_1913` bằng CPU, 212 cây (trung vị 5 fold).

| Mô hình | WRMSSE Test | WRMSSE kiểm định (trung bình 5 fold) |
| :-- | :-: | :-: |
| **`E08`** | **0,674** | 0,668 |
| Seasonal Naive (`E00`) | 0,913 | 1,124 |
| Trung bình 28 ngày (MA28) | 1,118 | 1,188 |

- `E08` thấp hơn Seasonal Naive 26,1% và thấp hơn MA28 39,7%, tốt hơn cả hai ở đủ 12 cấp.
- Điểm Test sát trung bình kiểm định, nhưng kém fold 4 (0,550), fold gần Test nhất.
- Ở cấp 12 (RMSSE có trọng số), hiệu `E08 − E00` là −0,303 [−0,316; −0,291], `E08 − MA28` là −0,027 [−0,034; −0,021] (CI 95%, bootstrap theo mặt hàng).
- `E01` và `E10` không được chạy trên Test.

Sai số tổng 28 ngày (%):

| Cấp | `E08` | `E00` | MA28 |
| :-- | :-: | :-: | :-: |
| Toàn hệ thống | 5,0 | 7,4 | **3,9** |
| Cửa hàng | 5,8 | 7,4 | **4,2** |
| Cửa hàng × ngành hàng | 6,1 | 7,5 | **4,6** |
| Mặt hàng (cộng 10 cửa hàng) | 15,7 | 15,6 | **14,7** |
| Mặt hàng × cửa hàng | **27,5** | 34,1 | 28,0 |

- **Ở tổng 28 ngày cấp gộp, `E08` thua MA28.** `E08` dự báo thấp 5,0% so với thực bán (MA28 thấp 3,9%); 26/30 cặp cửa hàng × ngành hàng bị dự báo thấp.
- **Theo từng ngày, `E08` tốt hơn:** toàn hệ thống sai 5,5% (MA28 11,8%), từng cửa hàng 7,4% (MA28 13,8%).
- **Phản ứng trễ lặp lại như khi kiểm định:** hàng vừa tăng trên gấp đôi bị dự báo thấp 26,7%, hàng vừa giảm trên một nửa bị dự báo cao 29,9%.

Bảng gốc: `../final_E08/test_*.csv`.

---

## 5. Vì sao chọn E08

| Thí nghiệm | Mô hình | WRMSSE | Fold 4 |
| :-- | :-- | :-: | :-: |
| `E05` | LightGBM, cùng 37 đặc trưng | 0,697 ± 0,069 | 0,573 |
| `E07` | CatBoost (hàm mất mát RMSE) | 0,774 ± 0,084 | 0,622 |
| `E09` | LightGBM đã tinh chỉnh tham số | 0,681 ± 0,064 | 0,556 |
| **`E08`** | **XGBoost** | **0,668 ± 0,062** | **0,550** |
| `E10` | Ghép `E08` và `E09`, nhân hệ số theo ngành hàng | 0,665 ± 0,040 | 0,592 |

`E08` là mô hình đơn tốt nhất. `E10` có điểm trung bình thấp hơn một chút nhưng không được chọn, vì:

1. **Chưa có bằng chứng `E10` tốt hơn.** Hiệu chỉ −0,003, CI 95% [−0,052; +0,046], p = 0,51, thắng 3/5 fold.
2. **`E10` thua ở fold 4**, fold gần tập Test nhất: 0,592 so với 0,550.
3. **`E10` tốn hơn:** phải huấn luyện và bảo trì hai mô hình.

Điểm mạnh của `E10` là ổn định hơn giữa các fold (độ lệch chuẩn 0,040 so với 0,062).

## 6. Phân tích lỗi

### 6.1 Sai số đến từ đâu

Tách sai số bình phương ở cấp mặt hàng × cửa hàng:

| Thành phần | Tỷ trọng | Ý nghĩa |
| :-- | :-: | :-- |
| Nhiễu ngẫu nhiên | 53% | Dù biết đúng mức bán trung bình vẫn sai chừng này (giả định Poisson) |
| Lệch mức bán cả kỳ | 15% | Đoán sai mức chung của 28 ngày |
| Phần còn lại | 32% | Sai theo từng ngày: đợt tăng, đợt giảm, hết hàng |

Khoảng một nửa sai số khó giảm thêm. Đây là ước lượng gần đúng, vì mức bán trung bình được lấy từ chính dự báo.

### 6.2 Phản ứng trễ với thay đổi gần đây

Chia các chuỗi theo lượng bán 28 ngày gần nhất so với 28 ngày trước đó. Thông tin này đã biết trước khi dự báo.

| Xu hướng gần đây | Tỷ trọng lượng bán | Độ lệch của `E08` | Khoảng ở 5 fold |
| :-- | :-: | :-: | :-: |
| Giảm trên 50% | 3,2% | **+29,1%** | +16,0% đến +85,5% |
| Giảm 20–50% | 16,2% | +5,0% | +0,9% đến +9,4% |
| Ổn định | 55,2% | −2,3% | −6,0% đến +0,8% |
| Tăng 25–100% | 17,6% | −8,8% | −12,5% đến −6,5% |
| Tăng trên 100% | 7,8% | **−25,4%** | −30,4% đến −19,2% |

![Độ lệch theo xu hướng](hinh/do_lech_theo_xu_huong.png)

- **Đây là lỗi có hệ thống:** bốn nhóm có thay đổi đều giữ nguyên chiều lệch ở cả 5 fold.
- **Nguyên nhân:** để dự báo ngày `t`, dữ liệu bán mới nhất mà mô hình thấy là ngày `t − 28`. Với ngày đầu của kỳ dự báo, 27 ngày gần nhất bị bỏ qua dù đã có số liệu.
- **Ví dụ:** `FOODS_3_382` tại `CA_3`, fold 4 (mẫu #84). Đợt bán tăng trong tháng 3 đã kết thúc trước kỳ dự báo, nhưng dự báo lặp lại đợt tăng đó 28 ngày sau. Ngày 16/04, đặc trưng `roll_mean_7` là 53,3 trong khi thực tế bán 0.
- **Chỉ thay bằng MA28 không giải quyết được:** ở nhóm giảm trên 50%, MA28 lại lệch −44,2%. Sai số tuyệt đối của hai cách gần bằng nhau trong mọi nhóm.

Phân tích này giới hạn ở các chuỗi bán từ 28 cái trở lên trong ít nhất một trong hai giai đoạn.

Mục 6.5 thử một cách khắc phục.

### 6.3 Một trăm lỗi lớn nhất

Lấy 20 chuỗi đóng góp nhiều nhất vào WRMSSE cấp 12 ở mỗi fold. Bảng đầy đủ: [`bang/ra_soat_100_mau.csv`](bang/ra_soat_100_mau.csv) (đồng bộ với [`../stage5_error_sample_100.csv`](../stage5_error_sample_100.csv)); bảng tổng hợp số liệu: [`bang/tong_hop_ra_soat_100_mau.csv`](bang/tong_hop_ra_soat_100_mau.csv). Biểu đồ từng mẫu: Phụ lục A.

**Lỗi tập trung vào ít sản phẩm:** 100 mẫu chỉ gồm 27 mặt hàng và 43 cặp mặt hàng × cửa hàng. Bốn mặt hàng `HOBBIES_1_354` (19), `HOBBIES_1_158` (17), `FOODS_3_120` (14) và `FOODS_1_096` (13) chiếm 63 mẫu.

Hình dạng của lỗi:

| Dạng | Số mẫu | Cách nhận biết |
| :-- | :-: | :-- |
| Dao động từng ngày | 84 | Không thuộc ba dạng dưới |
| Dự báo thấp cả kỳ | 9 | Từ nửa sai số trở lên do lệch mức, thực tế cao hơn |
| Dự báo cao cả kỳ | 5 | Từ nửa sai số trở lên do lệch mức, thực tế thấp hơn |
| Một ngày đột biến | 2 | Một ngày chiếm từ nửa sai số trở lên |

> **Đã hoàn tất rà soát 100/100 mẫu** (`reviewed = True` ở cả hai file CSV), đối chiếu trực tiếp dữ liệu bán và giá 56 ngày trước + 28 ngày kiểm định cùng 10 trang biểu đồ Phụ lục A.

So sánh nhãn 5 nhóm nguyên nhân chuẩn M5 giữa **luật tự động gợi ý** và **sau rà soát thủ công** (một mẫu có thể mang nhiều nhãn; `#7` và `#31` mang đồng thời `lễ/SNAP` và `đơn mua sỉ`):

| Nguyên nhân chuẩn M5 | Luật gợi ý | Sau rà soát (100/100) | Chênh lệch | Ghi nhận chính từ rà soát |
| :-- | :-: | :-: | :-: | :-- |
| Hết hàng | 8 | **21** | +13 | Giữ 8/8; bổ sung 8/11 ca đứt bán ngắn 3–6 ngày, `#70` (13 ngày 0 bị bỏ sót do `nz=61% < 70%`), 2 ca đứt ngắn 2 ngày tốc độ cao (`#10, #43`) và 2 ca di chứng hết hàng kỳ trước (`#22, #96`) |
| Lễ hoặc SNAP | 31 | **12** | −19 | Giữ 11, thêm `#3` (tụt bán sát Giáng sinh `23–24/12`); **loại 20/31 nhãn trùng hợp** (7 ca thực chất là hết hàng rơi vào ngày SNAP/lễ, 3 ca phản ứng trễ, 1 ca đơn mua sỉ `#11`, 1 ca SKU mới `#14`, 8 ca dao động ngày thường) |
| Đơn mua sỉ | 3 | **4** | +1 | Giữ `#7, #31, #94`; bổ sung `#11` (`FOODS_3_120@TX_2` bùng `130–141` cái ngày `14–15/12`, bị luật bỏ sót do trùng `Chanukah End`) |
| Mặt hàng mới | 1 | **1** | 0 | Xác nhận `#14` (`FOODS_2_029@CA_2`, chỉ 44 ngày mở bán) |
| Giảm giá | 0 | **0** | 0 | Xác nhận 0/100 (duy nhất `#65` giảm giá `-20,1%` nhưng rơi đúng đợt hết hàng `a=0`) |
| Không thuộc 5 nhóm chuẩn | 64 | **64** | 0 | 11 mẫu chuyển vào 5 nhóm chuẩn, 11 mẫu loại nhãn `lễ/SNAP` trùng hợp chuyển ra |

Phân rã nguyên nhân thực của **64 mẫu không thuộc 5 nhóm chuẩn** (và tổng số lượt xuất hiện khi tính cả các mẫu kết hợp với 5 nhóm chuẩn):

| Nguyên nhân ngoài 5 nhóm chuẩn | Chỉ thuộc nhóm ngoài (trong 64 mẫu) | Tổng lượt xuất hiện (cả 100 mẫu) | Ví dụ điển hình |
| :-- | :-: | :-: | :-- |
| Dao động từng ngày | 34 | 34 | `#12, #44, #57, #81, #91` (tổng 28 ngày sát, nhiễu theo ngày) |
| Dự báo thấp hệ thống | 12 | 12 | `FOODS_3_511@CA_1` (`#18, #32, #54, #73`), `FOODS_3_120@CA_3` (`#29`) |
| Phản ứng trễ (`lag >= 28`) | 10 | **19** | Thuần: `#5, #36, #40, #60, #84, #86`; kèm nhóm chuẩn: `#22, #28, #95, #96, #99` |
| Đổi mức nhu cầu đột ngột | 8 | 8 | `#15` (+134%), `#71` (−68%), `#72` (+108%), `#88` (−62%), `#100` (−50%) |

- **Kiểm chứng trực tiếp giả dược lễ/SNAP:** Khi dời lịch sự kiện đi 7–21 ngày, luật vẫn gắn nhãn cho 18,6–20,9% cửa sổ (so với 22,3% ở lịch thật). Rà soát 100 mẫu xác nhận trực tiếp điều này: **20/31 (64,5%)** nhãn `lễ/SNAP` do luật gợi ý là trùng hợp; 12 ca thật chủ yếu là sóng SNAP đầu tháng tại `WI_2` (`#7, #30, #31, #49, #58, #74, #97, #99`), SuperBowl (`#56`) và tuần Giáng sinh–Tết Dương lịch (`#1, #3, #6`).
- **Kết quả kiểm tra 11 mẫu đứt bán ngắn 3–6 ngày (`#2, #8, #15, #28, #30, #37, #45, #48, #51, #59, #94`):**
  - **8/11 mẫu được xác nhận là hết hàng:** `#2` (`24–28/12`, 5 ngày, 56% SSE), `#8` (`15–18/12` & `24–29/12`, 71% SSE), `#28` (12 ngày 0, hai đợt 3 ngày, 69% SSE), `#37` (`18–21/01`, 4 ngày, kèm di chứng `#8`), `#48` (`02–04/02`, 3 ngày, 50% SSE), và đặc biệt bộ ba `#45, #51, #59` (`FOODS_3_120` tại `CA_3, CA_2, TX_3`, cùng đứt `26–28/02` — chính là 3 ngày mở đầu của đợt hết hàng toàn chuỗi `FOODS_3_120` kéo dài 16 ngày sang fold 3 ở `#65, #67, #69, #70, #80`).
  - **3/11 mẫu không phải hết hàng:** `#15` (3 ngày 0 đầu kỳ chỉ chiếm 3% SSE, 97% SSE là đổi mức nhu cầu tăng gần gấp 3), `#30` (4 ngày 0 đầu kỳ là đáy tự nhiên giữa hai sóng SNAP WI, 65% SSE là sóng SNAP `11–15/01` + lệch pha 28 ngày), và `#94` (SKU bán thưa tự nhiên `1,2` cái/ngày, `nz=34%`, lỗi chính là đột biến cuối kỳ `23–24/04`).

### 6.4 Sửa từng nguyên nhân thì được bao nhiêu

![Cận trên cải thiện](hinh/stage5_cause_ceilings.png)

Hình cho biết WRMSSE giảm tối đa bao nhiêu nếu dự báo đúng hoàn toàn từng nhóm nguyên nhân theo **luật gợi ý tự động trên toàn bộ 152.450 cửa sổ OOF** (5 fold × 30.490 chuỗi; độc lập với bảng rà soát thủ công 100 mẫu ở mục 6.3). Trong bốn nguyên nhân cụ thể ngoài lễ/SNAP, lớn nhất là đơn mua sỉ, chỉ 0,030. Con số 0,107 của lễ/SNAP quá lạc quan vì luật tự động gắn nhiều nhãn trùng hợp.

### 6.5 Thử nghiệm: mỗi tuần một mô hình (`E08-W`)

Tuần `k` của kỳ dự báo có mô hình riêng, dùng lịch sử bán trễ `7k` ngày thay vì 28 ngày. Đây là cách đội hạng 4 của cuộc thi đã làm. Đặc trưng, tham số và số cây ở mỗi fold giữ nguyên như `E08`; tuần 4 chính là `E08`. Trước khi so sánh đã kiểm tra hai điều:

- **Không rò rỉ:** đổi toàn bộ doanh số trong kỳ dự báo, đặc trưng của cả 4 độ trễ giữ nguyên.
- **Tái lập:** train lại `E08` trên máy chạy thử nghiệm cho dự báo trùng bản đã lưu (lệch trung bình 2×10⁻⁸ ở fold 4, tuần 4). Chênh lệch đo được vì thế đến từ độ trễ.

**Điểm WRMSSE**

| Mô hình | Trung bình ± độ lệch chuẩn | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Cấp 12 |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `E08` | 0,668 ± 0,062 | 0,669 | 0,696 | 0,728 | 0,697 | **0,550** | 1,043 |
| `E08-W` | 0,664 ± 0,033 | 0,665 | 0,695 | **0,692** | **0,665** | 0,602 | **1,026** |

- **WRMSSE 12 cấp chưa khác biệt:** hiệu −0,004, CI 95% theo fold [−0,048; +0,039], p (Diebold–Mariano) = 0,26, thắng 4/5 fold.
- **Cấp mặt hàng × cửa hàng tốt hơn rõ:** hiệu −0,017, CI 95% [−0,020; −0,015] (bootstrap theo mặt hàng).
- **Cấp gộp cao không tốt hơn:** cấp 1 từ 0,412 lên 0,422, cấp 2 từ 0,475 lên 0,483.
- **Fold 4 xấu đi**, chủ yếu do mô hình tuần 1: chỉ thay riêng tuần này, fold 4 đã từ 0,550 lên 0,609. Chưa rõ nguyên nhân.

**Phản ứng trễ**

| Xu hướng gần đây | Độ lệch `E08` | Độ lệch `E08-W` | WAPE `E08` | WAPE `E08-W` |
| :-- | :-: | :-: | :-: | :-: |
| Giảm trên 50% | +29,1% | **−2,4%** | 71,7% | 59,5% |
| Giảm 20–50% | +5,0% | −1,8% | 29,2% | 27,2% |
| Ổn định | −2,3% | −1,3% | 21,7% | 20,7% |
| Tăng 25–100% | −8,8% | **−0,7%** | 25,1% | 23,8% |
| Tăng trên 100% | −25,4% | **−10,9%** | 38,6% | 32,6% |

Nhóm tăng trên 100% vẫn bị dự báo thấp ở cả 5 fold, nhưng ít hơn ở từng fold.

**Sai số phần trăm, tổng 28 ngày**

| Cấp gộp | `E08` | `E08-W` | MA28 |
| :-- | :-: | :-: | :-: |
| Toàn hệ thống | 2,5% | 2,5% | 3,5% |
| Cửa hàng | 3,5% | 3,3% | 4,4% |
| Mặt hàng, cộng 10 cửa hàng | 18,5% | **16,2%** | 17,2% |
| Mặt hàng × cửa hàng | 30,8% | **28,6%** | 30,8% |

`E08-W` hơn MA28 ở cả hai cấp mặt hàng, điều `E08` không làm được (mục 4.3). Sai số từng ngày ở cấp mặt hàng × cửa hàng giảm mạnh nhất ở tuần 1 (78,3% → 73,8%), ít hơn ở tuần 2 và 3, tuần 4 giữ nguyên.

Một lưu ý khi đọc: ở hàng bán dưới 0,5 cái/ngày, độ lệch đổi từ +6,8% sang −6,2%. Vì WAPE có lợi cho dự báo thấp, một phần mức giảm WAPE của nhóm này (66,8% → 60,7%) có thể đến từ đó. Sai số bình phương trung bình mỗi chuỗi cũng giảm 1,8–2,4% ở cả 5 fold, nên cải thiện không chỉ do độ đo.

**Kết luận:** chưa thay `E08`. WRMSSE, độ đo chính, chưa khác biệt; fold gần tập Test nhất xấu đi; phải bảo trì 4 mô hình thay vì 1. Nên chọn `E08-W` nếu mục tiêu là dự báo cho từng mặt hàng tại từng cửa hàng.

### 6.6 Thử nghiệm sửa 4 điểm yếu của `E08` trên 5-fold CV (`E11–E14`, Giai đoạn C)

Để kiểm chứng các đề xuất cải thiện mà **tuyệt đối không mở lại tập Test (`d_1914..d_1941`)**, bốn thí nghiệm 1 biến/lần được chạy trên đúng 5 fold cố định `data/processed/folds.csv` (`d_1..d_1913`, `seed = 42`, mọi đặc trưng lịch sử bán `lag >= 28`, XGBoost CUDA `hist` với streaming `chunk_days = 96`). Toàn bộ dữ liệu gốc `E00–E10` trong `reports/experiments.csv` và thư mục `reports/final_E08/` được giữ nguyên tuyệt đối.

| Mã | Thay đổi duy nhất trên nền `E08` | Số ĐT | WRMSSE 5-fold (mean ± std) | Hiệu vs `E08` (CI 95% fold) | Fold thắng | p (DM) | Hiệu cấp 12 (CI 95% cụm) | Quyết định |
| :-: | :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`E08`** | Mô hình tham chiếu (37 đặc trưng) | 37 | **0,6683 ± 0,0619** | — | — | — | — | **Giữ** |
| `E11` | +3 tỷ số xu hướng `trend_ratio_{7,14,28}_56` (`lag >= 28`) | 40 | 0,6753 ± 0,0547 | +0,0070 [−0,0110; +0,0250] | 2/5 | 0,348 | **−0,0016** [−0,0027; −0,0004] | Loại |
| `E12` | +5 cờ nghi hết hàng nhân quả (`>= 3` ngày 0, `lag >= 28`) | 42 | 0,6740 ± 0,0665 | +0,0058 [−0,0093; +0,0208] | 2/5 | 0,431 | **−0,0025** [−0,0037; −0,0012] | Loại |
| `E13` | +5 tương tác `sự kiện × ngành hàng` nhân quả (`<= t − 28`) | 42 | 0,6704 ± 0,0678 | +0,0021 [−0,0239; +0,0281] | **4/5** | 0,782 | **−0,0014** [−0,0025; −0,0004] | Loại |
| `E14` | Ràng buộc đơn điệu `−1` chỉ trên 3 biến giảm giá tương đối | 37 | 0,6761 ± 0,0695 | +0,0078 [−0,0105; +0,0261] | 2/5 | 0,171 | +0,0017 [+0,0006; +0,0028] | Loại |

*Ghi chú kiểm định:* Wilcoxon theo 5 fold cho `p = 0,4375` (`E11`, `E12`) và `p = 0,6250` (`E13`, `E14`), đều trên mức tối thiểu `0,0625` của 5 fold. Vì **0/4** thí nghiệm đơn lẻ đạt `keep` trên WRMSSE 12 cấp, thí nghiệm ghép có điều kiện (`E15`) không được chạy.

Kết quả chẩn đoán chi tiết từng giả thuyết (nguồn: `../stage_c_*.csv`, `../stage_c_summary.json`):

1. **`E11` (Xu hướng nhân quả `lag >= 28`) — không khắc phục được phản ứng trễ:** Độ lệch 5 nhóm xu hướng gần như không đổi, thậm chí xấu nhẹ ở hai nhóm tăng (`Giảm >50%`: `+29,1% → +28,4%`; `Giảm 20–50%`: `+5,0% → +5,2%`; `Ổn định`: `−2,3% → −2,7%`; `Tăng 25–100%`: `−8,8% → −10,2%`; `Tăng >100%`: `−25,4% → −26,3%`). Dù cấp 12 cải thiện nhẹ (`−0,0016`), cấp gộp xấu đi ở fold 2 (`0,7283 → 0,7446`) và fold 4 (`0,5502 → 0,5774`). Điều này xác nhận kết luận từ mục 6.5: gốc rễ phản ứng trễ là khoảng trống 27 ngày gần nhất không quan sát được khi cố định `lag >= 28`, không phải do thiếu tỷ số giữa các cửa sổ quá khứ.
2. **`E12` (Cờ nghi hết hàng nhân quả `lag >= 28`) — cải thiện rõ nhất cấp 12 nhưng làm nặng thêm độ lệch âm ở `FOODS`:** Cấp 12 giảm `−0,0025` (CI `[−0,0037; −0,0012]`) và nhóm bán chậm `< 0,5` cái/ngày giảm độ lệch (`+6,8% → +5,7%`, WAPE `66,8% → 66,0%`), nhưng `FOODS` vẫn bị dự báo thấp ở **10/10 cửa hàng** (độ lệch trung bình từ `−3,23%` xuống `−3,71%`, kém nhất `WI_2` từ `−7,60%` xuống `−8,22%`), nhóm `>= 10` cái/ngày từ `−6,29%` sang `−6,48%`, và fold 2 tăng lên `0,7548`. Không có nhãn tồn kho thật, cờ hết hàng chỉ nhìn từ `<= t − 28` không phân biệt được đứt hàng đang diễn ra trong kỳ dự báo.
3. **`E13` (Tương tác `sự kiện × ngành hàng` nhân quả) — tốt hơn `E08` ở 4/5 fold và sát 13 sự kiện hơn nhưng bị fold 1 kéo xuống:** `E13` thắng ở fold 0 (`0,6609` vs `0,6695`), fold 2 (`0,7219` vs `0,7283`), fold 3 (`0,6882` vs `0,6972`) và fold 4 (`0,5452` vs `0,5502`), cải thiện cấp 12 (`−0,0014`), nhưng tăng mạnh ở fold 1 (`0,6962 → 0,7356`, `+0,0394`) khiến trung bình 5 fold tăng `+0,0021`. Trên bảng 13 sự kiện (mục 8.3), MAE giữa tỷ số dự báo và thực tế giảm từ **`0,0491` xuống `0,0444`** (`−9,6%`); riêng Giáng sinh dự báo tụt sát thực tế hơn hẳn (`0,039 → 0,006`, thực tế `0,0004`, hệ số SHAP nhóm sự kiện `0,178 → 0,054`), SuperBowl thu hẹp sai lệch (`1,036 → 1,007`, thực tế `0,911`). Do WRMSSE trung bình chưa giảm và CI `[−0,0239; +0,0281]` chứa 0, `E13` vẫn bị loại.
4. **`E14` (Ràng buộc đơn điệu chỉ trên 3 biến giảm giá tương đối) — sửa triệt để lỗi CheckList DIR nhưng vẫn phải đánh đổi WRMSSE:** Phân tích nguyên nhân gốc và bảng đối chiếu CheckList trình bày chi tiết ở mục 9. Ràng buộc hẹp chỉ trên `price_rel_to_hist`, `price_rel_to_max`, `price_momentum_7d` giảm mức phạt WRMSSE gấp **3,3 lần** so với ràng buộc cả 5 biến giá ở ablation mục 7 (`+0,0078` so với `+0,0256`), kéo tỷ lệ đạt DIR giảm giá 20% từ `52,8%` lên `94,4%` (và `100,0%` khi chỉ giảm 3 biến tương đối), nhưng vẫn làm xấu cả WRMSSE 12 cấp (`+0,0078`) lẫn cấp 12 (`+0,0017`). Vì vậy loại `E14`, giữ `E08` và giữ cảnh báo không dùng `E08` để mô phỏng khuyến mãi.

## 7. Đóng góp của từng thành phần

Huấn luyện lại một bản thu nhỏ của `E08` (1/5 số ngày thường, mọi ngày sự kiện, 250 cây), mỗi lần đổi đúng một thành phần. Bản đủ đặc trưng đạt 0,701, nên chỉ đọc phần chênh lệch.

| Thành phần | Thay đổi WRMSSE khi có | CI 95% | Fold có ích | Kết luận |
| :-- | :-: | :-: | :-: | :-- |
| Lịch sử bán (lag, rolling) | −0,191 | [−0,295; −0,088] | 5/5 | Rất quan trọng |
| Giá và SNAP | −0,029 | [−0,127; +0,069] | 3/5 | Chưa đủ bằng chứng |
| Lọc số 0 cấu trúc | −0,012 | [−0,043; +0,019] | 4/5 | Chưa đủ bằng chứng |
| Target encoding | +0,150 | [+0,033; +0,267] | 0/5 | Có hại theo cách cài hiện tại, đã loại |
| Ép dự báo không giảm khi giá giảm | +0,026 | [−0,049; +0,100] | 1/5 | Không áp dụng |

![Ablation](hinh/stage5_ablation.png)

**Về target encoding:** bản đang cài mã hóa kiểu leave-one-out trên từng dòng, kiểu này dễ làm lộ nhãn cho mô hình cây. Một phép thử phụ (1/5 số mặt hàng, fold 2 và 4, LightGBM 200 cây) cho thấy bản leave-one-out làm RMSE tăng 2,7%, còn bản lấy trung bình nhóm thì RMSE gần như không đổi (−0,2%) nhưng độ lệch xấu đi (−4,3% → −7,5%). Vậy kết quả ở bảng trên chủ yếu nói về cách cài, không phải về target encoding nói chung. Phép thử này chưa được lưu thành script trong project.

## 8. Giải thích mô hình (XAI)

Dùng SHAP trên 20.000 dòng, 4.000 dòng mỗi fold, mỗi fold dùng đúng mô hình của fold đó. SHAP cộng ở thang log, nên đọc như hệ số nhân: 1,18 nghĩa là đẩy dự báo lên 18%.

### 8.1 Mô hình dựa vào đâu

| Nhóm đặc trưng | Tỷ trọng ảnh hưởng |
| :-- | :-: |
| Lịch sử bán | 74,3% |
| Lịch (thứ, ngày, tháng, năm) | 9,0% |
| Mã định danh | 7,4% |
| Giá | 5,8% |
| SNAP | 1,8% |
| Sự kiện | 1,7% |

![SHAP summary](hinh/stage5_shap_summary.png)

- **Ba đặc trưng đứng đầu** là trung bình trượt 56, 28 và 14 ngày, chiếm 54,8%. Chúng giữ nguyên vị trí 1, 2, 3 ở cả 5 fold.
- **Khớp với mục 7:** bỏ lịch sử bán làm điểm xấu đi nhiều nhất.
- **Không thấy dấu hiệu rò rỉ:** mọi đặc trưng trong top 20 đều có ý nghĩa nghiệp vụ.

### 8.2 Đối chiếu với EDA: thứ trong tuần, SNAP, Giáng sinh

![EDA và SHAP](hinh/stage5_eda_shap.png)

| Quy luật | Dữ liệu | SHAP | Nhận xét |
| :-- | :-: | :-: | :-- |
| Thứ Bảy | 1,20 | 1,18 | Khớp |
| Chủ nhật | 1,20 | 1,17 | Khớp |
| Thứ Hai | 0,96 | 0,96 | Khớp |
| Thứ Ba đến thứ Năm | 0,88–0,89 | 0,90 | Khớp |
| Thứ Sáu | 0,98 | 1,00 | Khớp |
| SNAP, FOODS ở CA | 1,07 | 1,10 | Khớp |
| SNAP, FOODS ở TX | 1,14 | 1,11 | Khớp |
| SNAP, FOODS ở WI | 1,28 | 1,15 | Cùng chiều, SHAP thấp hơn |
| SNAP, hai ngành còn lại | 1,02–1,04 | khoảng 1,01 | Khớp, tác động nhỏ |
| Giáng sinh | gần 0 | 0,21 | Cùng chiều; đây chỉ là phần của `event_name_1` |

Ngày SNAP ở WI luôn rơi vào nửa đầu tháng, lúc sức mua vốn cao. Nếu chỉ so trong ngày 1–15 thì hệ số của dữ liệu còn 1,20, gần SHAP hơn.

### 8.3 Đối chiếu từng sự kiện

Lượng bán ngày sự kiện chia trung bình các ngày cùng thứ, không có sự kiện, trong cùng fold.

| Sự kiện | Ngày | Thực tế | `E08` dự báo | SHAP nhóm sự kiện |
| :-- | :-: | :-: | :-: | :-: |
| Chanukah End | 14/12 | 1,12 | 1,12 | 1,03 |
| Christmas | 25/12 | 0,00 | 0,04 | 0,18 |
| NewYear | 01/01 | 0,92 | 0,91 | 0,85 |
| OrthodoxChristmas | 07/01 | 1,08 | 1,02 | 0,94 |
| MartinLutherKingDay | 18/01 | 1,05 | 1,02 | 0,95 |
| SuperBowl | 07/02 | 0,91 | 1,04 | 0,94 |
| LentStart | 10/02 | 1,07 | 1,04 | 0,95 |
| ValentinesDay | 14/02 | 0,94 | 1,00 | 0,91 |
| PresidentsDay | 15/02 | 1,20 | 1,09 | 0,96 |
| LentWeek2 | 17/02 | 1,00 | 0,97 | 0,94 |
| StPatricksDay | 17/03 | 0,88 | 0,94 | 0,95 |
| Purim End | 24/03 | 0,85 | 0,92 | 0,95 |
| Easter | 27/03 | 0,89 | 0,90 | 0,94 |

![Tác động sự kiện](hinh/su_kien.png)

- **Dự báo cuối cùng khớp khá tốt:** 12/13 sự kiện có dự báo cùng phía với thực tế so với mức 1; trong đó ValentinesDay và LentWeek2 gần như bằng 1. `SuperBowl` là ngoại lệ.
- **Phần SHAP của riêng nhóm sự kiện thì khớp kém hơn.** Nó dưới 1 ở 12/13 sự kiện, kể cả bốn ngày bán cao hơn bình thường (OrthodoxChristmas, MartinLutherKingDay, LentStart, PresidentsDay). Ở những ngày này, phần tăng trong dự báo đến từ các đặc trưng khác.
- **Kết luận:** mô hình học rõ Giáng sinh, còn với sự kiện nhỏ thì chưa phân biệt tốt ngày tăng và ngày giảm. Mỗi sự kiện chỉ xuất hiện một lần trong kỳ kiểm định và chỉ có 2–3 ngày để so, nên các hệ số còn nhiễu. Khi bổ sung tương tác nhân quả `sự kiện × ngành hàng` ở `E13` (mục 6.6, `../stage_c_e13_events.csv`), MAE tỷ số trên 13 sự kiện giảm từ `0,0491` xuống `0,0444` (Giáng sinh từ `0,039` xuống `0,006` so với thực tế `0,0004`), nhưng WRMSSE 5 fold vẫn tăng `+0,0021` do fold 1 nên không giữ.

### 8.4 Chiều tác động

Trong 18 đặc trưng về lịch sử bán và giá, 17 đặc trưng có SHAP cùng chiều với tương quan thật. Ngoại lệ là `zero_rate_28`: khi xét riêng, nó nâng dự báo của chuỗi có nhiều ngày 0. Đây là bù trừ, vì các trung bình trượt đã kéo dự báo của chuỗi đó xuống rất mạnh. Tính cả nhóm lịch sử bán thì chiều đúng với dữ liệu.

### 8.5 Giải thích các ca sai nặng

| Fold | Mặt hàng | Cửa hàng | Ngày | Thực tế | Dự báo | Yếu tố đẩy mạnh nhất |
| :-: | :-- | :-: | :-: | :-: | :-: | :-- |
| 0 | `HOBBIES_1_158` | TX_3 | `d_1800` | 32 | 14,9 | `roll_mean_56` ×2,74 |
| 1 | `FOODS_1_096` | WI_2 | `d_1821` | 97 | 25,2 | `roll_mean_56` ×4,26 |
| 2 | `HOBBIES_1_354` | TX_3 | `d_1842` | 6 | 26,9 | `roll_mean_56` ×3,14 |
| 3 | `HOBBIES_1_354` | TX_2 | `d_1867` | 2 | 12,7 | `roll_mean_56` ×2,59 |
| 4 | `FOODS_3_382` | CA_3 | `d_1905` | 0 | 36,2 | `roll_mean_56` ×3,05 |

Cả năm ca đều do dự báo bám theo mức bán trung bình trong quá khứ. Ca ở fold 4 là ví dụ rõ nhất của phản ứng trễ:

![Waterfall fold 4](hinh/stage5_shap_waterfall_fold_4.png)

Bốn ca còn lại: [fold 0](hinh/stage5_shap_waterfall_fold_0.png), [fold 1](hinh/stage5_shap_waterfall_fold_1.png), [fold 2](hinh/stage5_shap_waterfall_fold_2.png), [fold 3](hinh/stage5_shap_waterfall_fold_3.png).

## 9. Kiểm thử hành vi

| Phép thử (CheckList) | `E08` (tỷ lệ đạt / tổng dự báo) | `E14` (đơn điệu 3 biến giá tương đối) | Đọc kết quả |
| :-- | :-: | :-: | :-- |
| `INV` — Đảo thứ tự dòng, dự báo giữ nguyên | 100,0% (×1,000) | 100,0% (×1,000) | Đạt tuyệt đối |
| `DIR` — Tăng lịch sử bán 1,5 lần, dự báo tăng | 92,8% (×1,436) | 92,7% (×1,434) | Tốt, ổn định |
| `MFT` — Lịch sử toàn 0, dự báo dưới 0,5 | 69,9% (×0,347) | 71,6% (×0,344) | Trong dữ liệu, nhóm này vẫn bán TB 0,53 cái/ngày |
| `DIR` — Giảm giá 20% (cả 5 biến giá), không giảm | **52,8% (×0,810)** | **94,4% (×1,124)** | `E08` không đạt (−19,0%); `E14` sửa được (+12,4%) |
| `DIR` — Giảm giá tương đối 20% (chỉ 3 biến promo) | **50,7% (×0,808)** | **100,0% (×1,141)** | `E14` đạt tuyệt đối (+14,1%), nhưng WRMSSE +0,0078 |

**Kiểm chứng nguyên nhân gốc của lỗi giảm giá (`../stage_c_price_dir_diagnosis.csv`):** Thay vì giả định chung chung, từng nhóm đặc trưng giá của `E08` được giảm riêng 20% trên cùng 20.000 mẫu kiểm định:

| Biến giá bị giảm 20% trên `E08` | Tỷ lệ đạt | Tỷ số trung vị | Tỷ số tổng dự báo | Kết luận chẩn đoán |
| :-- | :-: | :-: | :-: | :-- |
| Chỉ `sell_price` (giá tuyệt đối) | 59,4% | 1,001 | 0,992 | Gần như trung tính (−0,8%) |
| Chỉ `price_rel_to_dept` | 62,2% | 1,002 | 0,989 | Gần như trung tính (−1,1%) |
| Chỉ 3 biến giảm giá tương đối (`rel_to_hist`, `rel_to_max`, `momentum_7d`) | **50,7%** | 0,997 | **0,808** | **Gây gần như 100% mức sụt giảm (−19,2%)** |
| Cả 5 biến giá cùng lúc | 52,8% | 1,010 | 0,810 | Khớp mức sụt −19,0% |

Phân tách từng biến trong nhóm 3 biến tương đối cho thấy `price_rel_to_hist` (`×0,887`), `price_momentum_7d` (`×0,904`) và `price_rel_to_max` (`×0,951`) đều kéo dự báo xuống khi giảm giá. Vì trong dữ liệu quan sát M5 giá chỉ thay đổi `0,7–1,7%/tuần`, các lần giá tụt sâu dưới lịch sử/đỉnh của chính mặt hàng thường là **đợt xả kho cuối vòng đời (clearance markdown)** khi sức mua đã suy giảm, khiến cây không ràng buộc học tương quan ngược "giảm giá so với lịch sử → bán ít đi".

Thử nghiệm `E14` (chỉ ép đơn điệu `−1` trên 3 biến giảm giá tương đối, không ép `sell_price` tuyệt đối) chứng minh cơ chế này: tỷ lệ đạt `DIR` tăng lên `94,4%` (cả 5 biến) và `100,0%` (3 biến promo), đồng thời mức phạt WRMSSE giảm 3,3 lần so với ép cả 5 biến giá ở ablation thu nhỏ (`+0,0078` vs `+0,0256`). Tuy nhiên vì vẫn làm tăng WRMSSE trên 5-fold CV (`0,6683 → 0,6761`) và cấp 12 (`+0,0017`), `E14` bị loại; giữ `E08` làm mô hình chính và **giữ nguyên cảnh báo không dùng `E08` để mô phỏng khuyến mãi**. (Các thí nghiệm `E11–E13` đều giữ `INV = 100%`, `DIR` lịch sử bán `92,7–93,6%`, và `DIR` giảm giá 5 biến `49,3–51,2%` — chi tiết ở `../stage_c_checklist_comparison.csv`.)

## 10. Thời gian chạy

Đo trên Intel Core i9-14900K, 30,6 GB RAM, chỉ dùng CPU.

| Mục | Giá trị |
| :-- | :-: |
| Huấn luyện 5 fold | 2.297,8 giây (khoảng 38 phút) |
| RAM đỉnh khi huấn luyện | 19.621 MB |
| Nạp dữ liệu và dựng đặc trưng, một lần | khoảng 18 giây |
| Dự báo 1 mặt hàng × 28 ngày, khi đặc trưng đã sẵn | 0,13 ms (p95: 0,14 ms) |
| Dự báo toàn bộ 30.490 chuỗi × 28 ngày | 175 ms |

- Thời gian huấn luyện đạt ngưỡng 2.700 giây. RAM vượt ngưỡng 12.288 MB của Colab nhưng đạt ngưỡng 24.576 MB của máy cục bộ.
- **Giới hạn phép đo CPU của `E08`:** trong lượt đo đồng bộ trên `i9-14900K` (`30,6 GB` RAM), `E08` bị dừng hai lần do gần hết RAM rồi chạy tiếp từ fold đã lưu, nên tổng `2.297,8 s` có thể hơi cao. Bảng đo trên cùng một máy này được giữ nguyên (không ghi đè riêng `E08` bằng số đo trên CPU khác để bảo toàn so sánh công bằng với `E00, E01, E09, E10`).
- Mô hình đang dùng trong báo cáo được huấn luyện trên GPU, mất 595,6 giây. Bản huấn luyện lại bằng CPU đạt WRMSSE 0,676, hơi khác bản GPU.
- `E08-W` cần train thêm 15 mô hình (3 tuần × 5 fold), mất khoảng 18 phút trên RTX 5070 Ti.
- Mô hình cuối (`d_1..d_1913`, CPU): huấn luyện 336,4 giây, **RAM đỉnh 17.079 MB** (vượt 12.288 MB, đạt 24.576 MB), dự báo 1 mặt hàng × 28 ngày 0,21 ms (p95: 0,32 ms).
- **Tối ưu RAM đỉnh ở Giai đoạn C (`../stage_c_ram_benchmark.json`, `m5_forecasting/train.py`):** chia khối theo chuỗi (`series_chunk = 4096`) khi ép kiểu `float64 → float32` ở bước dựng đặc trưng và dùng `xgb.QuantileDMatrix` kiểu streaming theo khối 96 ngày (`chunk_days = 96`), giải phóng ngay buffer sau mỗi fold. Đo đối xứng trong các tiến trình độc lập trên cùng Fold 0 (`E08_SPEC`, RTX 4060 CUDA):

| Chế độ đo (`E08_SPEC`, CUDA) | RAM đỉnh HĐH (`os_peak_wset`) | RSS lấy mẫu đối xứng | Thời gian | WRMSSE |
| :-- | :-: | :-: | :-: | :-: |
| Nguyên khối (Monolithic), Fold 0 | 22.665,6 MB | 18.938,3 MB | 160,7 s | 0,669130 |
| Streaming (`chunk_days = 96`), Fold 0 | **16.959,5 MB (−25,2%)** | **13.348,0 MB (−29,5%)** | 211,4 s | 0,669130 |
| Streaming (`chunk_days = 96`), đủ 5 fold | 18.011,7 MB | 14.120,1 MB | 931,2 s | 0,668324 |

  Streaming giảm **`5.706,1 MB` (`−25,2%`)** đỉnh bộ nhớ HĐH và **`5.590,3 MB` (`−29,5%`)** RSS lấy mẫu mà giữ nguyên dự báo (`0,000000` ở fold 0; lệch `+4,7×10⁻⁵` ở trung bình 5 fold với cùng `best_iters = [500, 212, 256, 142, 207]`). Toàn bộ 5 fold nằm gọn trong ngưỡng máy cục bộ `24.576 MB` (`configs/local.yaml`), nhưng vẫn vượt ngưỡng Colab `12.288 MB` (`configs/base.yaml`) do bước lượng tử hóa trên CPU của C++ `QuantileDMatrix` trên ~45,5 triệu dòng. (Lượt chạy gốc của `E08` ghi `13.579,0 MB` vì không lấy mẫu RSS bên trong `DataIter.next()`.)
- Chi tiết cách đo CPU đồng bộ: [`../benchmark_local/README.md`](../benchmark_local/README.md).

## 11. Hạn chế

1. **Chỉ có một kỳ Test 28 ngày,** nên điểm Test không cho biết mức dao động giữa các kỳ.
2. **Điểm kiểm định hơi lạc quan:** số cây được chọn bằng dừng sớm trên chính fold dùng để chấm.
3. **Kỳ kiểm định chỉ từ tháng 12 đến tháng 4.** Tập Test có 22/28 ngày thuộc tháng 5, tháng không có trong 5 fold; kết quả kiểm định không đại diện cho tháng này.
4. **Phản ứng trễ** khi nhu cầu vừa thay đổi (mục 6.2). `E08-W` giảm được nhiều nhưng chưa hết (mục 6.5).
5. **Không hơn MA28 ở cấp mặt hàng nếu tính bằng WAPE** (mục 4.3).
6. **Không dùng để mô phỏng giảm giá** (mục 9).
7. **Không phân biệt được hết hàng với không có khách mua**, vì dữ liệu không có tồn kho.
8. **SHAP không phải quan hệ nhân quả.** Khớp với EDA chỉ cho thấy mô hình học được quy luật có thật, không chứng minh mô hình đúng.

## 12. Hướng cải thiện

Toàn bộ 5 đề xuất chính đã được thử nghiệm có kiểm chứng trên 5-fold CV (`d_1..d_1913`, không mở lại Test):

| Ưu tiên | Đề xuất | Trạng thái & kết quả trên 5-fold CV | Kết luận |
| :-: | :-- | :-- | :-- |
| 1 | Huấn luyện 4 mô hình theo tuần (`E08-W`, lag 7, 14, 21, 28 ngày) | **Đã thử (mục 6.5):** giảm mạnh phản ứng trễ (`−25,4% → −10,9%`, `+29,1% → −2,4%`) và WAPE cấp 12 (`30,8% → 28,6%`), nhưng WRMSSE `0,668 → 0,664` chưa đủ ý nghĩa và fold 4 xấu đi | Chưa thay `E08`; phù hợp nếu ưu tiên cấp SKU |
| 2 | Thêm tỷ số xu hướng nhân quả `lag >= 28` (`E11`) | **Đã thử (mục 6.6):** cấp 12 giảm `−0,0016`, nhưng WRMSSE 12 cấp tăng `+0,0070` (`0,6753`), độ lệch 5 nhóm xu hướng không giảm | **Loại** — gốc rễ là khoảng trống 27 ngày |
| 3 | Gắn cờ nghi hết hàng nhân quả `>= 3` ngày 0 (`E12`) | **Đã thử (mục 6.6):** cấp 12 giảm `−0,0025`, nhưng `FOODS` vẫn âm `10/10` cửa hàng (`−3,23% → −3,71%`), WRMSSE tăng `+0,0058` (`0,6740`) | **Loại** — cần dữ liệu tồn kho thật |
| 4 | Tương tác nhân quả `sự kiện × ngành hàng` (`E13`) | **Đã thử (mục 6.6):** thắng `4/5` fold, giảm MAE 13 sự kiện (`0,0491 → 0,0444`), cấp 12 `−0,0014`, nhưng fold 1 xấu đi nên WRMSSE tăng `+0,0021` (`0,6704`) | **Loại** — đáng thử lại kèm chuẩn hóa regularization |
| 5 | Ràng buộc đơn điệu chỉ trên 3 biến giảm giá tương đối (`E14`) | **Đã thử (mục 6.6 & 9):** CheckList `DIR` tăng `52,8% → 94,4%` (`50,7% → 100,0%`), phạt WRMSSE nhỏ hơn 3,3× bản ablation 5 biến, nhưng WRMSSE vẫn tăng `+0,0078` (`0,6761`) | **Loại** — giữ cảnh báo không mô phỏng giảm giá |

## 13. Việc đã hoàn tất và giới hạn sau mở Test

1. **Rà soát 100 mẫu lỗi:** đã hoàn tất **100/100** mẫu (`reviewed = True`), đồng bộ giữa `bang/ra_soat_100_mau.csv` và `../stage5_error_sample_100.csv`, bảng tổng hợp tại `bang/tong_hop_ra_soat_100_mau.csv`. Chạy lại script không làm mất phần đã điền.
2. **Demo:** đã nối với mô hình cuối; chạy bằng `python -m m5_forecasting.demo`.
3. **Thử nghiệm cải tiến trên 5-fold CV (Giai đoạn C):** đã hoàn tất cả 4 thí nghiệm 1 biến/lần (`E11–E14`, đều bị loại trên WRMSSE 12 cấp) và tối ưu RAM đỉnh bằng streaming `QuantileDMatrix` (`−25,2%` đỉnh bộ nhớ HĐH trên fold 0). **`E08` vẫn giữ vai trò mô hình đơn tốt nhất.**

Tập Test `d_1914..d_1941` đã mở duy nhất 1 lần cho `E08` (`WRMSSE = 0,6741`, `../final_E08/ket_qua_test.json`) và **không được mở lại** cho bất kỳ thí nghiệm nào ở Giai đoạn C.

---

## Phụ lục A. Biểu đồ 100 mẫu lỗi

Mỗi ô gồm 56 ngày trước kỳ dự báo, thực tế và dự báo.

| Fold | Mẫu | Biểu đồ |
| :-: | :-: | :-- |
| 0 | 1–20 | [1–10](hinh/ra_soat_fold0_a.png) · [11–20](hinh/ra_soat_fold0_b.png) |
| 1 | 21–40 | [21–30](hinh/ra_soat_fold1_a.png) · [31–40](hinh/ra_soat_fold1_b.png) |
| 2 | 41–60 | [41–50](hinh/ra_soat_fold2_a.png) · [51–60](hinh/ra_soat_fold2_b.png) |
| 3 | 61–80 | [61–70](hinh/ra_soat_fold3_a.png) · [71–80](hinh/ra_soat_fold3_b.png) |
| 4 | 81–100 | [81–90](hinh/ra_soat_fold4_a.png) · [91–100](hinh/ra_soat_fold4_b.png) |

## Phụ lục B. Nguồn số liệu và cách tạo lại

```bash
python -m m5_forecasting.report_e08    # khoảng 30 giây; tạo lại thư mục bang/ và hinh/
python -m m5_forecasting.weekly        # E08-W, tự dùng GPU nếu có; khoảng 18 phút trên RTX 5070 Ti
python -m m5_forecasting.stage_c --steps ram,e11,e12,e13,e14,diagnostics  # chạy lại RAM & E11–E14 (mặc định chỉ chạy diagnostics)
python -m m5_forecasting.final_test lock   # mô hình cuối, cần khoảng 17 GB RAM; đã khóa thì từ chối
python -m m5_forecasting.final_test open   # đã mở ngày 25/12/2026, chạy lại sẽ bị từ chối
```

| Nội dung | Nguồn |
| :-- | :-- |
| Sai số phần trăm, theo fold, tuần, cửa hàng, tốc độ bán | `bang/sai_so_*.csv` |
| WRMSSE của MA28 và điểm 12 cấp | `bang/wrmsse_moc_so_sanh.csv` |
| Độ lệch theo xu hướng | `bang/do_lech_theo_xu_huong.csv` |
| Từng sự kiện | `bang/su_kien_eda_shap.csv` |
| 100 mẫu lỗi & tổng hợp rà soát | `bang/ra_soat_100_mau.csv`, `bang/tong_hop_ra_soat_100_mau.csv` |
| Kiểm định, ablation, SHAP, kiểm thử hành vi | `../stage5_*.csv` |
| Nhật ký thí nghiệm `E00–E14` | `../experiments.csv` |
| Thí nghiệm Giai đoạn C (`E11–E14`), chẩn đoán giá & RAM | `../stage_c_*.csv`, `../stage_c_*.json` |
| Đặc điểm dữ liệu | `../../notebooks/01-eda.ipynb` |
| Thời gian chạy | `../benchmark_local/` |
| So sánh `E08` và `E08-W` | `../weekly_E08/*.csv` |
| Kết quả Test và khóa cấu hình | `../final_E08/` |
