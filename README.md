# M5 Forecasting Accuracy · V4 Downstream NoTE

Dự báo doanh số 28 ngày cho **30.490 cặp mặt hàng × cửa hàng** của Walmart. Dự án đánh giá dự báo ở 12 cấp, từ tổng doanh số toàn hệ thống đến từng mặt hàng tại từng cửa hàng.

Nhánh `feat/tv2-v4-downstream-no-te` kiểm tra một câu hỏi cụ thể. Khi bỏ bốn đặc trưng mã hóa doanh số theo nhóm khỏi các mô hình sau E04, sai số và chi phí chạy thay đổi thế nào?

**Kết quả trên 5 fold validation.** Cả 9 thí nghiệm chịu ảnh hưởng đều giảm WRMSSE trung bình. E13 đạt **0,609356**, thấp nhất trong 7 ứng viên đáp ứng giới hạn local. So với E03, ứng viên đủ điều kiện tốt nhất của V4 gốc, sai số giảm **8,04%**. Riêng tác động của NoTE lên E13 tập trung ở Fold 0.

> [!IMPORTANT]
> **Final Test SEALED.** Mọi điểm số bên dưới được tính trên các cửa sổ validation kết thúc muộn nhất ở `d_1913`. Chưa chọn mô hình triển khai. Stage 4 mặc định vẫn bật LOO TE cho E05–E09. Muốn chạy NoTE, truyền rõ [cấu hình NoTE](configs/stage4_downstream_no_te.yaml).

[So sánh 16 thí nghiệm](#ket-qua) · [Phân tích E13](#e13) · [Cài đặt và chạy](#chay) · [Tài liệu và nhóm](#tai-lieu)

## 1. Thiết kế thí nghiệm

### 1.1 NoTE thay đổi gì?

Leave-one-out target encoding (LOO TE) lấy trung bình doanh số theo nhóm, loại chính dòng đang mã hóa khỏi thống kê huấn luyện. [Cấu hình ghi đè](configs/stage4_downstream_no_te.yaml) thay đổi duy nhất một giá trị boolean.

```yaml
stage4:
  downstream_features:
    use_loo_te: false
```

| Nhóm | Tác động của cấu hình |
|---|---|
| E00–E03 | Giữ nguyên các mốc cơ sở và đặc trưng lịch sử. |
| E04 | Giữ 34 đặc trưng, gồm 4 cột LOO TE, làm đối chứng. |
| E05, E06a, E06b, E07, E08, E09 | Giảm từ 41 xuống 37 đặc trưng. Loại `te_item_store`, `te_dept_store_wday`, `te_item_wday` và `te_item_event`. |
| E10 | Tính lại trọng số phối hợp từ dự báo ngoài mẫu (OOF) mới của 6 mô hình trên. |
| E11, E11-DIR | Giữ 41 đặc trưng vốn đã không dùng TE. E11 cập nhật điểm tham chiếu theo E08 mới. |
| E12, E13 | Cùng hiệu chỉnh dự báo E08 mới bằng dự báo cấp cửa hàng × nhóm hàng (L9). E13 được so sánh với E12. |

### 1.2 Thông tin được phép dùng tại thời điểm dự báo

Tại ngày chốt dữ liệu $T$, mô hình dự báo ngày $t = T + h$ với $1 \le h \le 28$. Doanh số chỉ được lấy đến hết ngày $T$. Với `lag >= 28`, ngày được tham chiếu luôn thỏa $t - \text{lag} \le T$. Ví dụ, dự báo ngày $T+1$ với độ trễ 28 ngày sử dụng doanh số ngày $T-27$.

- Dùng lịch, sự kiện, SNAP và giá niêm yết đã biết tại gốc dự báo. Các đặc trưng trượt chỉ dùng lịch sử hợp lệ.
- [Năm fold mở rộng](configs/cv_temporal.yaml) dùng chung [lịch chia dữ liệu](data/processed/folds.csv), mỗi cửa sổ validation dài 28 ngày. Cấu hình dùng seed 42.
- Dừng sớm và tìm siêu tham số trên cửa sổ bên trong tập huấn luyện (`strict_temporal_inner_val_v4`). E09 chạy 10 lượt Optuna cho mỗi fold. Các cấu hình đặc trưng và hàm mất mát được khai báo trước (`fixed_prespecified_ablation_v4`).
- E10, E12 và E13 chỉ ước lượng trọng số hoặc hệ số hiệu chỉnh từ các fold đã kết thúc trước hoặc tại ngày chốt hiện tại (`strict_past_only_temporal_v4`). Ở Fold 0, E12 và E13 dùng nguyên dự báo E08.

### 1.3 Cách đọc điểm và điều kiện local

**WRMSSE càng thấp càng tốt.** Chỉ số `m5_guide_leading_zero_v2` tính sai số sau khi cộng gộp thành 42.840 chuỗi. Mỗi cấp chiếm 1/12 tổng trọng số. Trong mỗi cấp, trọng số dựa trên doanh thu 28 ngày cuối của tập huấn luyện tương ứng. Mẫu số RMSSE bỏ đoạn số 0 trước lần bán đầu tiên.

Ngoài điểm số, mỗi ứng viên phải có dự báo hữu hạn, không âm, bằng 0 trước khi mở bán, có đủ tệp đầu ra và đạt cả ba giới hạn của [cấu hình local](configs/local.yaml).

| Điều kiện | Ngưỡng | E13 NoTE |
|---|---:|---:|
| Thời gian tái lập 5 fold, gồm các bước phụ thuộc | ≤ 2.700 giây | 1.696,43 giây |
| RAM đỉnh, gồm mô hình đầu vào | ≤ 24.576 MiB | 23.865,28 MiB |
| Tỷ lệ sai số so với E00 trên nhóm mới bán và nhóm chưa có trong tập huấn luyện | ≤ 1,25 ở cả hai nhóm | 0,870 và 0,916 |

<a id="ket-qua"></a>

## 2. Kết quả Full M5

Δ là WRMSSE của NoTE trừ V4, tính trước khi làm tròn. Giá trị âm nghĩa là sai số giảm. Cột cuối cho biết điều kiện local của **NoTE**. Trường `decision` trong CSV ghi quyết định của từng thí nghiệm, còn `model_eligibility` trong metadata cho biết ứng viên có đáp ứng các giới hạn hay không.

| ID | Mô hình hoặc thay đổi | V4 | NoTE | Δ | Điều kiện local |
|---|---|---:|---:|---:|---|
| `E00` | Lặp lại chu kỳ 7 ngày | 1,071253 | 1,071253 | 0,000000 | Mốc cơ sở |
| `E01` | LightGBM Tweedie, 17 đặc trưng | 0,795000 | 0,795000 | 0,000000 | Mốc cơ sở |
| `E02` | Lọc các ngày chưa mở bán | 0,800601 | 0,800601 | 0,000000 | Đạt |
| `E03` | Thêm độ trễ và thống kê trượt | 0,662623 | 0,662623 | 0,000000 | Đạt |
| `E04` | Thêm 4 cột LOO TE | 0,733049 | 0,733049 | 0,000000 | Đạt |
| `E05` | Giá, SNAP và sự kiện | 0,718987 | 0,659450 | −0,059537 | Quá thời gian |
| `E06a` | LightGBM Tweedie, p = 1,2 | 0,711687 | 0,660962 | −0,050725 | Quá thời gian |
| `E06b` | LightGBM Poisson | 0,733800 | 0,703002 | −0,030798 | Quá thời gian |
| `E07` | CatBoost GPU | 0,767186 | 0,722063 | −0,045123 | Đạt |
| `E08` | XGBoost CUDA | 0,696320 | 0,639612 | −0,056708 | Đạt |
| `E09` | LightGBM với Optuna | 0,708387 | 0,652576 | −0,055810 | Quá thời gian |
| `E10` | Phối hợp 6 dự báo ngoài mẫu | 0,684452 | 0,651003 | −0,033449 | Quá thời gian |
| `E11` | XGBoost với xu hướng và lịch | 0,635095 | 0,635095 | 0,000000 | Quá RAM |
| `E11-DIR` | E11 với ràng buộc đơn điệu | 0,644967 | 0,644967 | 0,000000 | Quá RAM |
| `E12` | Hiệu chỉnh E08 bằng LightGBM L9 | 0,666236 | 0,626895 | −0,039340 | Đạt |
| `E13` | Hiệu chỉnh E08 bằng MLP L9 | 0,648982 | **0,609356** | −0,039626 | Đạt |

E08 giảm RAM đỉnh từ 25.118,48 xuống 23.865,28 MiB. Nhờ đó E08, E12 và E13 cùng đạt giới hạn RAM. E11 có điểm thấp nhất trong nhóm mô hình đơn nhưng dùng 25.224,68 MiB. E05 và E06a giảm sai số song vượt giới hạn thời gian sau khi bỏ TE.

<a id="e13"></a>

### Vì sao cần xem từng fold của E13?

E13 dùng mạng MLP với embedding để dự báo 70 chuỗi cửa hàng × nhóm hàng. Các dự báo này điều chỉnh kết quả XGBoost của E08 ở cấp mặt hàng × cửa hàng (L12). Dự báo L9 thô của E13 trùng khớp giữa hai lượt. Phần thay đổi nằm ở E08 và hệ số hiệu chỉnh.

| Fold | Cửa sổ validation | E08 NoTE | E13 V4 | E13 NoTE | Δ E13 |
|---:|---|---:|---:|---:|---:|
| 0 | `d_1774…d_1801` | 0,627682 | 0,820486 | 0,627682 | −0,192804 |
| 1 | `d_1802…d_1829` | 0,702352 | 0,619345 | 0,631668 | +0,012323 |
| 2 | `d_1830…d_1857` | 0,700850 | 0,674214 | 0,672905 | −0,001310 |
| 3 | `d_1858…d_1885` | 0,642402 | 0,606983 | 0,610043 | +0,003060 |
| 4 | `d_1886…d_1913` | 0,524772 | 0,523881 | 0,504482 | −0,019400 |

- **So với E13 V4**, E13 NoTE giảm 6,11% trên 5 fold. Fold 0 đóng góp 97,31% tổng mức giảm ròng. Nếu chỉ xem Fold 1–4 để kiểm tra độ nhạy, WRMSSE trung bình giảm từ 0,606106 xuống 0,604774, tương đương 0,22%.
- **So với E08 NoTE**, E13 bằng điểm ở Fold 0 và tốt hơn ở cả bốn fold có hiệu chỉnh. So với E03, E13 NoTE tốt hơn trên cả 5 fold.

Điểm báo cáo trong bảng vẫn là trung bình của đủ 5 fold. Sáu mô hình trực tiếp bỏ TE giảm sai số ở 28/30 cặp fold. Ba thí nghiệm còn lại dùng lại dự báo của các mô hình này, nên kết quả của 9 thí nghiệm có liên hệ với nhau.

<a id="chay"></a>

## 3. Cài đặt và chạy validation

### Môi trường

Lượt Full M5 sử dụng Python 3.12 trên Windows, RAM 32 GB và RTX 4060 Laptop 8 GB. [requirements.txt](requirements.txt) cố định các thư viện lõi. Nhóm phụ thuộc `dev` bổ sung công cụ kiểm thử, còn `dl` cài PyTorch cho E13. Để chạy E13 trên GPU, cần bản PyTorch tương thích với CUDA của máy.

```powershell
git clone --branch feat/tv2-v4-downstream-no-te --single-branch https://github.com/ducanh223019/m5-forecasting-accuracy.git m5-note
cd m5-note
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -e ".[dev,dl]"
```

Có thể kiểm tra riêng công tắc NoTE, danh sách 41/37 đặc trưng và quy tắc sử dụng cache bằng [bộ kiểm thử NoTE](tests/test_stage4_downstream_no_te.py) trên dữ liệu tổng hợp.

```powershell
python -m pytest -q tests/test_stage4_downstream_no_te.py
```

### Chuẩn bị dữ liệu trong bản sao riêng

Dùng thư mục làm việc mới, tách khỏi nơi lưu Final Test. [Bộ nạp dữ liệu](m5_forecasting/dataset.py) kiểm tra sự hiện diện của 5 tên tệp bằng `validate_raw_data_layout()`. Hàm `load_stage2_raw_tables()` chỉ đọc ba bảng đầu tiên trong cấu trúc dưới đây.

```text
data_raw/
├── calendar.csv                Lịch, sự kiện và SNAP
├── sell_prices.csv             Giá theo tuần, cửa hàng và mặt hàng
├── sales_train_validation.csv  Doanh số d_1 đến d_1913
├── sample_submission.csv       Tệp giữ chỗ rỗng, 0 byte
└── sales_train_evaluation.csv  Tệp giữ chỗ rỗng, 0 byte
```

Chỉ tạo hai tệp giữ chỗ trong bản sao mới. Giữ dữ liệu Test thật ngoài thư mục này, không liên kết tới bản gốc. [Cấu hình thời gian](configs/cv_temporal.yaml) dùng 5 fold, horizon 28 ngày, embargo 0 ngày và cửa sổ trọng số 28 ngày.

### Chạy từng giai đoạn

Các lệnh dưới đây lần lượt kiểm tra lịch chia fold, huấn luyện E00–E01, chạy E02–E13 với NoTE và tạo biểu đồ. Chỉ thực hiện khi đã chuẩn bị xong thư mục validation riêng.

```powershell
python -m m5_forecasting --stage data
python -m m5_forecasting --stage train --config configs/local.yaml
python -m m5_forecasting.train --mode stage4 --config configs/stage4_downstream_no_te.yaml
python -m m5_forecasting.train --mode figures --config configs/stage4_downstream_no_te.yaml
```

> [!WARNING]
> Dừng ở bước tạo biểu đồ. Lệnh `python -m m5_forecasting` khi thiếu `--stage` mặc định đi tiếp tới bước đánh giá. Final Test vẫn niêm phong.

Để tái lập đối chứng V4, dùng **một bản sao riêng** và thay tệp cấu hình của hai lệnh cuối bằng [configs/stage4.yaml](configs/stage4.yaml). Stage 4 nạp lần lượt `base.yaml`, `cv_temporal.yaml`, `baseline.yaml`, `local.yaml`, `stage4.yaml` rồi mới gộp cấu hình truyền vào. NoTE chỉ thay cờ `use_loo_te`, nên hai biến thể dùng chung đường dẫn đầu ra mặc định nếu chạy trong cùng một thư mục.

| Đầu ra mặc định của CLI | Nội dung cần kiểm tra |
|---|---|
| `data/processed/folds.csv` | Lịch chia tập cố định, ngày cuối của Fold 4 là `d_1913`. |
| `models/v4_temporal_selection_clean/` | Model, dự báo OOF và metadata. Xem `feature_spec`, `model_eligibility`, `runtime_breakdown` và `ram_breakdown`. |
| `reports/v4_temporal_selection_clean/experiments.csv` | 16 ID, 12 cột khi chạy đủ các bước. Thời gian và RAM riêng từng bước có thể thấp hơn chi phí CV gồm các mô hình đầu vào. |
| `reports/v4_temporal_selection_clean/figures/` | 9 biểu đồ của giai đoạn 3 và 4. |

### Phạm vi tái lập

Điểm trong README đến từ hai lượt Full M5 local với cùng lịch validation. Mã đối chứng ở [`c97e337`](https://github.com/ducanh223019/m5-forecasting-accuracy/commit/c97e337fbc301b825cf6df9c80086c0a5ca306a4) và mã NoTE ở [`8e211f5`](https://github.com/ducanh223019/m5-forecasting-accuracy/commit/8e211f5356fdb8273170e3cf747f419df5bc65c7). Bộ điều phối đo tài nguyên và hồ sơ kiểm toán của hai lượt được lưu ngoài repo. CLI trên chạy quy trình mô hình trong repo.

- Lượt NoTE kế thừa 7 ID đã xác minh, tính lại 9 ID và hoàn thành 3 bước hậu kiểm. Kiểm tra cuối ghi nhận 19 tệp OOF, 9 hình và CSV không đổi khi đối soát lần hai.
- E09 dùng lại các fold đã hoàn tất sau gián đoạn. Khi so sánh chi phí, dùng thời gian CV 10.589,44 giây cho E09. Thời gian của lần tiếp tục cuối chỉ bao gồm phần việc còn lại.
- E08 dùng XGBoost CUDA với `chunk_rows=5000000`. Tại đỉnh, GPU chỉ còn khoảng 11 MiB trống. Tải nền và phần cứng có thể làm thay đổi mức dùng tài nguyên và trạng thái đủ điều kiện.

## 4. Giới hạn và kết quả lịch sử

Doanh số M5 thưa và có nhiều chuỗi bán gián đoạn. Khoảng 68,2% ô doanh số bằng 0 trong phân tích ban đầu. [Notebook EDA](notebooks/01-eda.ipynb) trình bày phân bố và ảnh hưởng của lịch, SNAP và giá bán.

- Quy tắc `lag >= 28` bảo vệ cửa sổ dự báo nhưng hạn chế khả năng phản ứng với biến động mới. Không có tồn kho thực tế nên chuỗi ngày không bán được hàng chỉ là tín hiệu nghi ngờ hết hàng (`stockout`).
- Giá và doanh số là dữ liệu quan sát. Không dùng chênh lệch dự báo để kết luận tác động nhân quả của khuyến mãi.
- Khả năng tổng quát hóa sau `d_1913` chưa được đánh giá.

<details>
<summary><strong>Bảng Tổng Kết Thí Nghiệm Lịch Sử · v1 và v2</strong></summary>

Các bảng [v1](reports/experiments.csv) và [v2](reports/v2_m5_guide_wrmsse/experiments.csv) dùng giao thức cũ. Các bước dừng sớm, tinh chỉnh và phối hợp OOF khi đó có thể dùng thông tin từ cửa sổ được chấm điểm hoặc fold tương lai. Vì vậy, chỉ so sánh các điểm dưới đây trong đúng phiên bản.

| ID | WRMSSE v1 | WRMSSE v2 |
|---|---:|---:|
| `E00` | 1,1235 | 1,0713 |
| `E01` | 0,8496 | 0,8043 |
| `E02` | 0,8435 | 0,7964 |
| `E03` | 0,7014 | 0,6619 |
| `E04` | 0,7855 | 0,7446 |
| `E05` | 0,6968 | 0,6573 |
| `E06a` | 0,6981 | 0,6586 |
| `E06b` | 0,7418 | 0,7018 |
| `E07` | 0,7736 | 0,7327 |
| `E08` | 0,6683 | 0,6284 |
| `E09` | 0,6807 | 0,6413 |
| `E10` | 0,6650 | 0,6254 |
| `E11` | 0,6745 | 0,6347 |
| `E11-DIR` | 0,6750 | 0,6352 |
| `E12` | 0,6594 | 0,6195 |
| `E13` | 0,6381 | 0,5984 |

Ở v2, E10 cần 2.966,4 giây khi tính cả các bước phụ thuộc. Thử nghiệm giảm giá dẫn đến quyết định `keep_monotone=False`. Phân tích sai số ghi nhận dự báo thấp ở nhóm `FOODS`. Các quan sát này thuộc lượt lịch sử. [README tại mốc trước khi cập nhật](https://github.com/ducanh223019/m5-forecasting-accuracy/blob/8e211f5356fdb8273170e3cf747f419df5bc65c7/README.md) lưu bảng chi tiết.

</details>

<a id="tai-lieu"></a>

## 5. Tài liệu và nhóm thực hiện

| Thành viên | Phụ trách | Mã nguồn và tài liệu |
|---|---|---|
| TV1 · Lê Nguyễn Đức Anh · 2451060001 | Dữ liệu, EDA và phòng tránh rò rỉ | [Dataset](m5_forecasting/dataset.py) · [Đặc trưng](m5_forecasting/features.py) · [Hồ sơ dữ liệu](references/DATASHEET.md) |
| TV2 · Phạm Minh Thiện · 2451062037 | Mô hình, thí nghiệm, tinh chỉnh và đối chiếu OOF | [Huấn luyện](m5_forecasting/train.py) · [Kiểm tra thời gian](m5_forecasting/temporal_integrity.py) · [Cấu hình](configs/) |
| TV3 · Đinh Huy Hoàng · 2451062013 | Đánh giá, giải thích mô hình và demo | [Chỉ số](m5_forecasting/evaluate.py) · [Phân tích sai số](notebooks/02-error-analysis.ipynb) · [Thẻ mô hình](models/MODEL_CARD.md) |

[Kế hoạch triển khai](docs/IMPLEMENTATION_PLAN.md) · [Phân công và tiêu chí chấm điểm](docs/RUBRIC_AND_TEAM_PLAN.md) · [Cấu hình nền](configs/base.yaml) (ngưỡng RAM Colab 51.200 MiB)
