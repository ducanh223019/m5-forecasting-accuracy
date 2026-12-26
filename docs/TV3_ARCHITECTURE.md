# Kiến trúc phần việc TV3 — Evaluation, XAI & Demo

Phạm vi: `T06` (Giai đoạn 5), `T07` (Giai đoạn 6) và phần TV3 của `T08` (Giai đoạn 7) trong
[`RUBRIC_AND_TEAM_PLAN.md`](RUBRIC_AND_TEAM_PLAN.md).

## 1. Luồng dữ liệu

```mermaid
flowchart TD
    subgraph IN["Đầu vào (TV1, TV2)"]
        RAW["data_raw/*.csv"]
        FOLDS["data/processed/folds.csv"]
        OOF["models/oof_*.npy<br/>(5, 30490, 28)"]
        META["models/*_meta.json<br/>trọng số blend, best_iter"]
        MODELS["models/e08_xgboost_fold_k.ubj<br/>models/e09_lgbm_fold_k.txt"]
    end

    RAW --> LOAD
    FOLDS --> LOAD
    OOF --> LOAD
    LOAD["S3 · Nạp và kiểm tra artefact<br/>tính lại WRMSSE, phải khớp experiments.csv"]

    LOAD --> STAT["S1 · Thống kê<br/>so sánh fold, cluster bootstrap, Diebold-Mariano"]
    LOAD --> ERR["S2 · Phân tích lỗi<br/>100 mẫu, 5 nguyên nhân"]
    LOAD --> ABL["S4 · Ablation và rã nhóm"]
    MODELS --> SHAP["S5 · SHAP<br/>summary và waterfall"]
    ERR -->|"4-6 ca điển hình"| SHAP

    STAT --> LOCK
    ABL --> LOCK
    SHAP --> LOCK
    LOCK{"S6 · Khóa cấu hình<br/>Cổng 5"}
    META --> LOCK
    LOCK --> TEST["Mở Test d_1914..d_1941<br/>đúng 1 lần"]

    MODELS --> DEMO["S7 · demo.py Gradio offline"]
    SHAP --> DEMO
    TEST --> DOC["S8 · MODEL_CARD, báo cáo mục 6-9, slide 10-14"]
    DEMO --> DOC
```

Mọi bước từ S1 đến S5 chỉ dùng OOF trên `d_1774..d_1913`. Chỉ S6 được đọc `d_1914..d_1941`.

## 2. Các bước

| Bước | Việc | File | Cần gì | Xong khi |
| :-: | :-- | :-- | :-- | :-- |
| **S0** | Môi trường, mốc test, kiến trúc | tài liệu này | — | Test gốc pass |
| **S1** | Kiểm định thống kê | `evaluate.py`, `test_behavior.py` | — | Test giải tích pass |
| **S2** | Chọn 100 mẫu lỗi, gắn nhãn gợi ý 5 nguyên nhân, cận trên cải thiện | `evaluate.py`, `test_behavior.py` | — | Mỗi nguyên nhân có ca tổng hợp được nhận đúng |
| **S3** | Nạp artefact, tính lại điểm | `stage5.py` (mới) | Code TV2, dữ liệu, OOF | WRMSSE tính lại lệch `<= 1e-4` so với `experiments.csv` |
| **S4** | Bảng ablation, rã nhóm theo bang, ngành hàng, SBC, cold-start | `stage5.py`, notebook 02 | S3 | Có bảng và hình trong `reports/` |
| **S5** | SHAP cho XGBoost `E08`, 4–6 waterfall | `stage5.py`, notebook 02 | S3, mô hình fold | Tổng SHAP khớp margin; top-20 không có biến lạ |
| **S6** | Khóa cấu hình, huấn luyện lại đến `d_1913`, mở Test | `stage5.py`, `run_evaluation()` | S1–S5, cả nhóm đồng ý | Có file khóa và kết quả; lần chạy thứ hai bị từ chối |
| **S7** | Demo: chọn SKU, lịch sử, dự báo, baseline, waterfall | `demo.py`, `test_behavior.py` | S3, S5 | Chạy được khi tắt mạng |
| **S8** | `MODEL_CARD.md`, báo cáo, slide, Task Log | docs | S4–S7 | Mọi con số truy được về file trong `reports/` |

**S3 đã xong:** `python -m m5_forecasting.stage5` chấm lại đủ 12 thí nghiệm gốc `E00–E10` (và mở rộng lên đủ **16 thí nghiệm** khi bổ sung `E11–E14` ở Giai đoạn C); lệch lớn nhất
so với số đã ghi khoảng `6e-10`, tính cả từng fold và từng cấp. Kết quả ở
`reports/stage5_oof_rescore.csv`; lệnh trả mã thoát `1` nếu có thí nghiệm lệch quá `1e-4`.

**S1–S8 đã hoàn tất trên dữ liệu thật.** Trừ ablation, lệnh `python -m m5_forecasting.stage5` tạo lại các bảng `reports/stage5_*.csv` và hình
`reports/figures/GD5/` trong khoảng 1 phút; notebook 02 trình bày kết quả. Các mốc hoàn tất chính:

- **Rà soát 100/100 mẫu lỗi (đã hoàn tất, `reviewed = True`):** đã đối chiếu đầy đủ 100/100 mẫu đồng bộ giữa
  `reports/stage5_error_sample_100.csv` và `reports/bao_cao_E08/bang/ra_soat_100_mau.csv` (bảng tổng hợp ở
  `reports/bao_cao_E08/bang/tong_hop_ra_soat_100_mau.csv`). Chạy lại `stage5.py` hay `report_e08.py` không ghi đè các dòng đã rà soát.
- **S6–S7 (đã hoàn tất):** đã chốt `E08`, mở Test `d_1914..d_1941` duy nhất 1 lần ngày 25/12/2026 (`WRMSSE = 0.6741`, khóa tại `reports/final_E08/`), và hoàn thiện demo offline `demo.py`.
- **Ablation** (`--steps ablation`, khoảng 40 phút trên CPU) huấn luyện lại bản thu nhỏ của `E08` rồi bỏ từng nhóm
  đặc trưng theo plan §5.2. Mẫu ngày Train phải giữ mọi ngày sự kiện: bản thử lấy cách đều 5 ngày bỏ sót cả bốn
  ngày Giáng sinh và làm WRMSSE fold 0 tăng lên 1,19.
- **Luật gợi ý đã sửa một lần sau khi xem kết quả:** đơn mua sỉ cần từ 10 cái trở lên, vì bản đầu gắn nhãn cả
  chuỗi chỉ bán 1 cái. Nhãn lễ/SNAP giữ nguyên nhưng phải đọc cùng `stage5_holiday_placebo.csv`.

## 3. Hợp đồng artefact với TV2

Lấy từ `m5_forecasting/train.py` (đã gộp từ `stage4.py` lịch sử của `feat/tv2-stage3-baseline`):

- OOF: `models/oof_{exp}_{model}.npy`, `float32`, shape `(5, 30490, 28)`, trục là fold, chuỗi, ngày.
  Thứ tự chuỗi theo `sales_train_validation.csv`.
- Metadata: `models/{exp}_{model}_meta.json`. File của `E10` có `consensus_weights`,
  `consensus_cat_scales`, `lofo_weights_per_fold`, `lofo_cat_scales_per_fold`.
- Val của fold: `0: 1774–1801`, `1: 1802–1829`, `2: 1830–1857`, `3: 1858–1885`, `4: 1886–1913`.

Từ commit `52ecf80`, OOF, metadata và mô hình từng fold đã có trong Git. Dữ liệu thô vẫn phải tải từ
Kaggle theo `data_raw/README.md`. `oof_path` trong metadata là đường dẫn trên máy TV2, nên
`load_oof_artifact()` suy ra tên tệp từ `exp_id` và `model_name`.

## 4. Quyết định phương pháp

**4.1. Không dùng `p < 0.05` của Wilcoxon trên 5 fold.** Với `n = 5`, p-value hai phía nhỏ nhất có thể
đạt là `2/2^5 = 0.0625`, kể cả khi mô hình thắng cả 5 fold. Thay bằng ba góc nhìn:

| Câu hỏi | Công cụ | Đơn vị |
| :-- | :-- | :-- |
| Chênh lệch có ổn định theo thời gian? | Hiệu từng fold, số fold thắng, t-CI 95% | 5 fold |
| Có phụ thuộc vào một ít sản phẩm? | Cluster bootstrap theo `item_id` ở cấp 12 | 3.049 item |
| Sai số ngày có khác khi tính tự tương quan? | Diebold–Mariano, HAC, hiệu chỉnh mẫu nhỏ HLN | 140 ngày |

Bootstrap theo cụm vì một item bán ở 10 cửa hàng có sai số tương quan; coi 30.490 chuỗi là độc lập
sẽ cho CI quá hẹp. Mô phỏng 200 cụm × 10 chuỗi (300 lần lặp): CI theo cụm phủ 96%, CI coi độc lập chỉ
phủ 58%, so với mục tiêu 95%.

Giới hạn của Diebold–Mariano: với 140 ngày và tự tương quan kéo dài 28 ngày, mô phỏng cho thấy kiểm định
bác bỏ sai khoảng 14% thay vì 5%. Coi p-value trong khoảng `0.01–0.05` là chưa đủ kết luận.

**4.2. Không dùng 5×2cv F-test cho kết quả chính.** Kiểm định này cần 5 lần chia đôi ngẫu nhiên, trái
với expanding-origin CV. Hàm vẫn giữ trong code, báo cáo nêu lý do không áp dụng.

**4.3. Chọn mẫu lỗi theo đóng góp WRMSSE.** `generate_error_analysis_template()` hiện lấy mẫu ngẫu
nhiên, trong khi plan §5.1 yêu cầu lỗi tác động lớn nhất. Nhãn do luật sinh ra chỉ là **gợi ý**; người
rà soát phải xác nhận từng dòng trước khi đưa vào báo cáo là "đã phân loại".

**4.4. SHAP trên XGBoost `E08`.** `E08` chiếm `0.856` trọng số blend. Dùng `pred_contribs=True` có sẵn
của XGBoost. Với Tweedie, SHAP cộng tính ở thang log: đóng góp `phi` nghĩa là nhân dự báo với `exp(phi)`.

**4.5. Mở Test một lần bằng cơ chế, không bằng lời hứa.** S6 ghi file khóa chứa cấu hình đã chốt, hash
artefact và commit trước khi đọc nhãn Test. Đã có file khóa thì từ chối chạy lại.

## 5. Quyết định chọn mô hình trước S6 (Đã chốt `E08` & mở Test 1 lần ngày 25/12/2026)

1. **`E10` hay `E08`?** Theo `experiments.csv`, `E10` chỉ hơn `E08` trung bình `0.0033`, và thua ở 2/5
   fold, gồm fold 4 gần Test nhất:

   | Fold | 0 | 1 | 2 | 3 | 4 | Trung bình |
   | :-- | :-: | :-: | :-: | :-: | :-: | :-: |
   | `E08` | 0.6695 | 0.6962 | 0.7283 | 0.6972 | 0.5502 | 0.6683 |
   | `E10` | 0.7049 | 0.6574 | 0.6902 | 0.6800 | 0.5923 | 0.6650 |
   | `E10 − E08` | +0.0354 | −0.0388 | −0.0381 | −0.0172 | +0.0421 | −0.0033 |

   CI 95% của hiệu là [−0,052; +0,046], Diebold–Mariano p = 0,51: chưa chứng minh được `E10` tốt hơn. Hệ số
   nhân của `E10` bù cho mức dự báo thấp khoảng 5% ở fold 1–2, nhưng làm fold 4 dự báo cao 3,5%. TV3 đề xuất
   `E08` vì đơn giản hơn, rẻ hơn và tốt hơn ở fold gần Test nhất. Phải chọn và ghi lý do trước khi mở Test.

2. **Ngưỡng Satisficing của `E10`.** Dòng `E10` ghi `106.9 s` và `1,675 MB`, chỉ tính bước blend. Tính cả
   hai mô hình thành phần thì thời gian là `595.6 + 2263.9 + 106.9 = 2966.4 s`, vượt `2700 s`; RAM đỉnh là
   `13,579 MB` của `E08`, vượt `12,288 MB` trong `configs/base.yaml`. Báo cáo cần ghi số đầu-cuối.
