# Giải thích mô hình (XAI) và đối chiếu với EDA

Tài liệu này trả lời hai câu hỏi: mô hình `E08` dựa vào đâu để dự báo, và điều đó có khớp với dữ liệu mà EDA đã chỉ ra không.

**Kết luận**

1. `E08` dựa chủ yếu vào lịch sử bán: 13 đặc trưng nhóm này chiếm 74% tổng ảnh hưởng.
2. Các quy luật chính trong EDA (cuối tuần, SNAP, Giáng sinh) đều xuất hiện trong SHAP và cùng chiều.
3. Chỉ một đặc trưng có chiều trông như ngược là `zero_rate_28`. Đây là hiệu ứng bù trừ, xem mục 3.
4. Mô hình phản ứng sai chiều khi giảm giá. Không dùng nó để mô phỏng khuyến mãi.

## 1. Cách làm

- **Mô hình:** XGBoost `E08`, mỗi fold dùng đúng mô hình của fold đó.
- **Dữ liệu:** 4.000 dòng ngẫu nhiên mỗi fold, tổng 20.000 dòng, chỉ lấy SKU đã mở bán. Không dùng tập Test.
- **Công cụ:** SHAP tính bằng `pred_contribs` của XGBoost. Trước khi tính, chương trình kiểm tra mô hình tái tạo đúng OOF đã lưu.
- **Cách đọc:** SHAP cộng ở thang log, nên `phi` nghĩa là nhân dự báo với `exp(phi)`. Ví dụ hệ số 1,18 là đẩy dự báo lên 18%.

Tạo lại toàn bộ bảng và hình: `python -m m5_forecasting.stage5 --steps shap,figures` (khoảng 30 giây; cần chạy các bước còn lại trước nếu chưa có bảng).

## 2. Mô hình dựa vào đâu

| Nhóm đặc trưng | Tỷ trọng ảnh hưởng |
| :-- | :-: |
| Lịch sử bán (lag, rolling, tỷ lệ ngày 0) | 74,3% |
| Lịch (thứ, tháng, ngày, năm) | 9,0% |
| Mã sản phẩm, nhóm hàng, cửa hàng, bang | 7,4% |
| Giá | 5,8% |
| SNAP | 1,8% |
| Sự kiện | 1,7% |

Mười đặc trưng đứng đầu: `roll_mean_56` (30,8%), `roll_mean_28` (14,4%), `roll_mean_14` (9,6%), `wday` (5,2%), `roll_std_28` (3,9%), `zero_rate_28` (3,7%), `roll_mean_7` (3,3%), `days_since_last_sale` (3,2%), `sell_price` (2,9%), `dept_id` (2,7%).

- **Thứ hạng ổn định:** ba đặc trưng đầu giữ đúng vị trí 1, 2, 3 ở cả 5 fold.
- **Khớp với ablation:** ở bản thu nhỏ của `E08`, bỏ nhóm lag/rolling làm WRMSSE tăng 0,191, xấu hơn ở cả 5 fold.
- **Không thấy dấu hiệu rò rỉ:** mọi đặc trưng lịch sử bán đều lùi ít nhất 28 ngày, và top 20 không có đặc trưng lạ.

![20 đặc trưng ảnh hưởng nhất](../reports/figures/GD5/stage5_shap_summary.png)

## 3. Đối chiếu với EDA

![Đối chiếu EDA và SHAP](../reports/figures/GD5/stage5_eda_shap.png)

Hai cột dưới đây là hệ số nhân so với mức bình thường. Dữ liệu lấy 365 ngày cuối của `d_1..d_1913`, riêng Giáng sinh lấy mọi năm.

| Quy luật | Dữ liệu (EDA) | SHAP | Khớp? |
| :-- | :-: | :-: | :-- |
| Thứ Bảy | 1,20 | 1,18 | Có |
| Chủ nhật | 1,20 | 1,17 | Có |
| Thứ Ba đến thứ Năm | 0,88–0,89 | 0,90 | Có |
| SNAP, FOODS ở CA | 1,07 | 1,10 | Có |
| SNAP, FOODS ở TX | 1,14 | 1,11 | Có |
| SNAP, FOODS ở WI | 1,28 | 1,15 | Cùng chiều, SHAP thấp hơn |
| SNAP, HOBBIES và HOUSEHOLD | 1,02–1,04 | khoảng 1,01 | Có, tác động nhỏ |
| Giáng sinh | gần 0 | 0,21 | Cùng chiều, xem ghi chú |

- **SNAP ở WI:** ngày SNAP luôn rơi vào nửa đầu tháng, lúc sức mua vốn cao hơn. Chỉ so trong ngày 1–15 thì hệ số của WI còn 1,20, gần SHAP hơn nhưng SHAP vẫn thấp hơn.
- **Giáng sinh và 13 sự kiện kiểm định:** 0,21 chỉ là phần của `event_name_1`. Các đặc trưng khác như `month` cũng có thể góp phần kéo dự báo xuống. Khi thử bổ sung 5 tương tác nhân quả `sự kiện × ngành hàng` (`E13`, `reports/stage_c_e13_events.csv`), MAE tỷ số dự báo trên 13 sự kiện kiểm định giảm từ `0,0491` xuống `0,0444`, riêng Giáng sinh giảm từ `0,039` xuống `0,006` (thực tế `0,0004`, hệ số SHAP nhóm sự kiện từ `0,178` xuống `0,054`), nhưng `E13` vẫn bị loại do WRMSSE 5 fold tăng `+0,0021` bởi fold 1.

### Tương quan giữa lịch sử bán và lượng bán sau đó

Notebook EDA chưa phân tích điểm này, trong khi đây là nhóm quan trọng nhất trong SHAP. Bảng dưới bổ sung: tương quan Spearman giữa mức bán quá khứ và 28 ngày kiểm định, trung bình 5 fold.

| Lịch sử dùng | 1 ngày | 7 ngày | 14 ngày | 28 ngày | 56 ngày |
| :-- | :-: | :-: | :-: | :-: | :-: |
| Tương quan | 0,45 | 0,81 | 0,85 | 0,86 | 0,85 |

Lấy trung bình nhiều ngày cho tín hiệu mạnh hơn hẳn một ngày đơn lẻ. Điều này giải thích vì sao các `roll_mean` đứng trên `lag_28`. EDA cũng cho thấy 59,7% ô dữ liệu sau khi mở bán bằng 0, nên một ngày riêng lẻ rất nhiễu.

Cột "1 ngày" đo với một ngày cách đó 28 ngày; các cột còn lại đo với trung bình 28 ngày, nên một phần chênh lệch đến từ cách đo.

### Chiều tác động của từng đặc trưng

So dấu giữa hai tương quan: giá trị đặc trưng với lượng bán thật, và giá trị đặc trưng với SHAP của nó. Trong 18 đặc trưng về lịch sử bán và giá, 17 đặc trưng cùng dấu.

| Đặc trưng | Với lượng bán thật | Với SHAP | Nhận xét |
| :-- | :-: | :-: | :-- |
| `roll_mean_56` | +0,53 | +0,95 | Cùng chiều |
| `days_since_last_sale` | −0,39 | −0,84 | Cùng chiều |
| `sell_price` | −0,19 | −0,76 | Cùng chiều |
| `price_momentum_7d` | +0,02 | +0,01 | Gần như không có tín hiệu |
| `zero_rate_28` | −0,52 | **+0,95** | Trái chiều |
| `zero_rate_28`, tính SHAP cả nhóm lịch sử bán | −0,52 | −0,92 | Cùng chiều |

`zero_rate_28` trái chiều vì bù trừ: chuỗi nhiều ngày 0 đã bị các `roll_mean` kéo xuống rất mạnh, và `zero_rate_28` nâng lại một phần. Tính cả nhóm thì chuỗi càng nhiều ngày 0 vẫn càng bị kéo xuống, đúng với EDA.

### Vì sao mô hình phản ứng sai với giảm giá (kèm chứng minh Giai đoạn C)

- **EDA:** giá rất ít thay đổi, mỗi tuần chỉ 0,7–1,7% mức giá khác tuần trước. Mô hình có ít ví dụ để học.
- **SHAP:** `price_momentum_7d`, đặc trưng đo giá vừa tăng hay giảm, chỉ chiếm 0,1% ảnh hưởng.
- **CheckList trên `E08`:** giảm giá 20% trên cả 5 biến giá chỉ đạt `52,8%` và làm tổng dự báo giảm `19,0%` (`×0,810`).
- **Phân rã nguyên nhân gốc (`reports/stage_c_price_dir_diagnosis.csv`):** Giảm riêng từng nhóm biến giá 20% trên cùng 20.000 mẫu cho thấy `sell_price` tuyệt đối (`×0,992`, đạt `59,4%`) và `price_rel_to_dept` (`×0,989`, đạt `62,2%`) gần như trung tính; ngược lại, chỉ giảm **3 biến giảm giá tương đối** (`price_rel_to_hist`, `price_rel_to_max`, `price_momentum_7d`) đã gây tổng tỷ số **`×0,808` (`−19,2%`, đạt `50,7%`)** — giải thích gần như 100% lỗi ngược chiều (`price_rel_to_hist` `×0,887`, `price_momentum_7d` `×0,904`, `price_rel_to_max` `×0,951`). Trong dữ liệu quan sát M5, các đợt giá tụt sâu dưới lịch sử/đỉnh của chính SKU chủ yếu là **giảm giá xả kho cuối vòng đời (clearance markdown)** khi nhu cầu đang đi xuống, nên cây không ràng buộc học "giảm giá so với lịch sử → bán ít đi".
- **Kiểm chứng đánh đổi (`E14`, `reports/stage_c_checklist_comparison.csv`):** Ép ràng buộc đơn điệu `−1` **chỉ trên 3 biến giảm giá tương đối** (không ép `sell_price` tuyệt đối) kéo CheckList `DIR` lên **`94,4%` (`×1,124`)** trên cả 5 biến giá và **`100,0%` (`×1,141`)** trên 3 biến tương đối, đồng thời giảm mức phạt WRMSSE 3,3 lần so với ép cả 5 biến ở ablation thu nhỏ (`+0,0078` vs `+0,0256`). Tuy nhiên vì vẫn làm xấu WRMSSE 5-fold CV (`0,6683 → 0,6761`) và cấp 12 (`+0,0017`), `E14` bị loại; giữ `E08` và giữ cảnh báo không dùng mô hình để mô phỏng khuyến mãi.

## 4. Các ca dự báo sai nặng

Mỗi fold lấy chuỗi đóng góp lỗi lớn nhất, tại ngày sai nhiều nhất, không lặp chuỗi.

| Fold | Sản phẩm | Cửa hàng | Ngày | Thực tế | Dự báo | Đóng góp lớn nhất |
| :-: | :-- | :-: | :-: | :-: | :-: | :-- |
| 0 | `HOBBIES_1_158` | TX_3 | `d_1800` | 32 | 14,9 | `roll_mean_56` ×2,74 |
| 1 | `FOODS_1_096` | WI_2 | `d_1821` | 97 | 25,2 | `roll_mean_56` ×4,26 |
| 2 | `HOBBIES_1_354` | TX_3 | `d_1842` | 6 | 26,9 | `roll_mean_56` ×3,14 |
| 3 | `HOBBIES_1_354` | TX_2 | `d_1867` | 2 | 12,7 | `roll_mean_56` ×2,59 |
| 4 | `FOODS_3_382` | CA_3 | `d_1905` | 0 | 36,2 | `roll_mean_56` ×3,05 |

Cả năm ca có chung một kiểu: dự báo bám theo mức bán gần đây nên không theo kịp khi nhu cầu đổi đột ngột. Hình waterfall ở `reports/figures/GD5/stage5_shap_waterfall_fold_0.png` đến `..._fold_4.png`.

## 5. Giới hạn khi diễn giải

- **SHAP không phải quan hệ nhân quả.** Nó cho biết mô hình dùng gì, không chứng minh yếu tố đó gây ra doanh số.
- **Các `roll_mean` tương quan mạnh với nhau** nên SHAP chia ảnh hưởng giữa chúng. Nên nói "nhóm lịch sử bán", không nhấn riêng `roll_mean_56`.
- **Không so SHAP với bảng adversarial validation trong EDA.** Bảng đó đo đặc trưng nào thay đổi theo thời gian, không đo đặc trưng nào giúp dự báo.
- **Khớp với EDA không chứng minh mô hình đúng.** Nó chỉ cho thấy mô hình học các quy luật có thật trong dữ liệu.

## 6. Nguồn số liệu

| Nội dung | File trong `reports/` |
| :-- | :-- |
| Tầm quan trọng, thứ hạng từng fold | `stage5_shap_importance.csv`, `stage5_shap_stability.csv` |
| Thứ trong tuần, SNAP, Giáng sinh | `stage5_eda_shap_alignment.csv` |
| Tương quan lịch sử bán | `stage5_history_correlation.csv` |
| Chiều tác động | `stage5_shap_directions.csv` |
| Các ca sai nặng | `stage5_shap_cases.csv` |
| CheckList, ablation | `stage5_behavioral_checks.csv`, `stage5_ablation_summary.csv` |
| Chẩn đoán giá, CheckList & sự kiện Giai đoạn C (`E11–E14`) | `stage_c_price_dir_diagnosis.csv`, `stage_c_checklist_comparison.csv`, `stage_c_e13_events.csv` |
| Tỷ lệ ngày 0, tần suất đổi giá | `notebooks/01-eda.ipynb` |
