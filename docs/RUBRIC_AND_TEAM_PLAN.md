# Kế Hoạch Đáp Ứng Phiếu Chấm Điểm, Phân Công 3 Thành Viên & Chuẩn Bị Bảo Vệ

> Tài liệu này ánh xạ trực tiếp **100% từng dòng tiêu chí và quy định** từ biểu mẫu chính thức **`Phieu_Cham_Diem_Do_An_ML.docx.pdf`** (*PHIẾU CHẤM ĐIỂM ĐỒ ÁN CUỐI KỲ — MÔN HỌC: HỌC MÁY*) sang cấu trúc sản phẩm, phân công nhân sự (`TV1`, `TV2`, `TV3`), nhật ký minh chứng và ngân hàng câu hỏi vấn đáp của đồ án **M5 Forecasting Accuracy**.

---

## I. Ánh Xạ Chi Tiết Bảng Tiêu Chí Chấm Điểm Tổng Của Nhóm (Thang Điểm 10)

Theo Phiếu chấm điểm chính thức, tổng quỹ điểm của nhóm tối đa là **24.0 điểm** (cho nhóm **3 thành viên**: tối đa `8.0 điểm nhóm / thành viên`, cộng thêm tối đa `2.0 điểm vấn đáp cá nhân / thành viên`).

| STT | Hạng mục (Tỷ trọng) | Tiêu chí chi tiết trong Phiếu chấm điểm | Điểm tối đa | Minh chứng cụ thể của đồ án M5 Forecasting | Thành viên chủ trì |
| :---: | :--- | :--- | :---: | :--- | :---: |
| **1** | **Hình thức (10%)** | **Báo cáo & Slide:** Trình bày sạch đẹp, đúng chuẩn học thuật, không lỗi chính tả, trích dẫn nguồn dữ liệu/tài liệu rõ ràng. | **0.5** | Báo cáo 10 phần chuẩn REFORMS (2024), Slide súc tích, trích dẫn đầy đủ Makridakis et al. (M5), Kapoor & Narayanan (2023), Gebru et al. (2021), Mitchell et al. (2019), Raschka (2018). | Cả 3 thành viên (TV3 biên tập tổng) |
| | | **Biểu đồ & Mã nguồn:** Biểu đồ có tiêu đề, nhãn trục rõ ràng; thư mục code gọn gàng, rõ ràng, có chú thích, bố cục hợp lý, có `README.md` và `requirements.txt`. Có thể tái lập lại được. | **0.5** | Cấu trúc phẳng chuẩn **CCDS v2** (`m5_forecasting/`, `configs/`, `tests/`, `docs/`), biểu đồ lưu chuẩn DPI cao tại `reports/figures/`, `README.md` có Project Charter + lệnh chạy, `requirements.txt` + `pyproject.toml`, `seed_everything(42)`. | TV1 & TV2 (hạ tầng), TV3 (biểu đồ) |
| **2** | **Nội dung (50%)** | **Bài toán & Dữ liệu:** Xác định rõ mục tiêu; EDA có phân tích sâu; tiền xử lý hợp lý (missing, outliers, mất cân bằng lớp); không xảy ra data leakage. | **1.5** | Đặc tả `Input → Output` & ràng buộc suy luận; `notebooks/01-eda.ipynb` phân tích 50+ dòng thô, zero-inflation/SBC, số 0 cấu trúc, Adversarial Validation; kiểm toán đủ **8 loại Data Leakage (`L1.1`–`L3.3`)**, `CausalLagRollingTransformer` (`lag >= 28`), `InFoldTargetEncoder` (LOO), Pandera `test_data.py`, `references/DATASHEET.md`. | **TV1** |
| | | **Mô hình & Thực nghiệm:** Có mô hình nền (baseline) để so sánh; thử nghiệm nhiều thuật toán/hướng tiếp cận; tinh chỉnh siêu tham số có cơ sở. | **2.0** | Baseline 2 tầng (`SeasonalNaiveBaseline` 7d/28d + `LightGBM Tweedie`); 3 Sanity Checks; đa dạng họ mô hình (`LightGBM`, `CatBoost`, `XGBoost`, `Ridge`); Optuna tuning có giới hạn ngân sách; OOF Blending; Nhật ký thí nghiệm 1-biến/lần (`E00..En`, giữ cả thử nghiệm thất bại) trong `reports/experiments.csv`. | **TV2** |
| | | **Đánh giá & Phân tích lỗi:** Chọn đúng độ đo (metric); kiểm thử chuẩn (cross-validation/split hợp lý); có phân tích lỗi (error analysis) và hướng cải thiện. | **1.5** | `1 Optimizing (WRMSSE 12 levels)` + `3 Satisficing Metrics`; `folds.csv` 5-fold Expanding Origin CV không chồng lấn; `notebooks/02-error-analysis.ipynb` thống kê **100 mẫu lỗi** theo 5 nguyên nhân M5 + cận trên cải thiện; Ablation Study; Bootstrap 95% CI & Wilcoxon/5×2cv F-test; CheckList + SHAP + mở Test `d_1914..d_1941` đúng 1 lần. | **TV3** |
| **3** | **Báo cáo (20%)** | **Kỹ năng trình bày:** Tự tin, mạch lạc, đúng thời gian quy định, phân bổ vai trò thuyết trình hợp lý giữa các thành viên. Trả lời được các câu hỏi liên quan. | **1.0** | Phân bổ thời lượng thuyết trình cân đối (`TV1`: 4 phút Bài toán & Dữ liệu; `TV2`: 4 phút Mô hình & Thực nghiệm; `TV3`: 4 phút Đánh giá, XAI & Demo; 3–5 phút Q&A). | Cả 3 thành viên |
| | | **Demo sản phẩm:** Chạy demo trực tiếp mượt mà (Notebook, Streamlit, Gradio hoặc Web/API), chứng minh mô hình hoạt động thực tế. | **1.0** | Chạy trực tiếp **Gradio cục bộ (`launch_demo()`) hoặc Notebook Demo** offline gọi `predict_single_series()` dự báo 28 ngày theo SKU + hiển thị SHAP Waterfall/so sánh Baseline, kèm kịch bản dự phòng offline đầy đủ. | **TV3** (chính) & **TV2** (hỗ trợ model) |
| **TỔNG ĐIỂM NHÓM** | | **TỔNG QUỸ ĐIỂM CỦA NHÓM (CHO 3 THÀNH VIÊN)** | **Max: 24.0** | `Tổng điểm nhóm = (Điểm thang 8.0 tổng kết trên 3 mục 1–3) × 3` | — |
| **4** | **Vấn đáp (điểm cá nhân — 20%)** | **Hiểu bản chất ML:** Giải thích được lý do chọn thuật toán, độ đo, kỹ thuật tiền xử lý và hiểu nguyên lý hoạt động của mô hình. | **2.0 / SV** | Mỗi thành viên trả lời vấn đáp độc lập về kiến thức ML nền tảng + chi tiết code/pipeline phần mình phụ trách (Ngân hàng câu hỏi ở Mục V bên dưới). | **Cá nhân từng SV** |

---

## II. Bảng Phân Chia Điểm Thành Viên & Quy Định Kèm Theo

### 2.1 Nguyên tắc bắt buộc từ Phiếu chấm điểm (Mục II & III)
1. **Tổng quỹ điểm nhóm:** $\sum_{k=1}^{3} \text{Điểm nhóm được chia}_k \le \text{Điểm tổng của nhóm (tối đa 24.0)}$, trong đó mỗi thành viên nhận tối đa **8.0 điểm nhóm**.
2. **Trần điểm cá nhân (`<= 10.0`):** $\text{Tổng điểm}_k = \text{Điểm nhóm được chia}_k + \text{Điểm vấn đáp cá nhân}_k \le 10.0$. Trường hợp quỹ điểm còn dư sau khi có thành viên chạm trần `10.0`, **phần dư không được cộng vượt trần**.
3. **Minh chứng khi chênh lệch lớn (`> 2.0` điểm):** Nếu $\max(\text{Tổng điểm}) - \min(\text{Tổng điểm}) > 2.0$, nhóm **bắt buộc đính kèm** **Bảng phân công công việc (Task Log)** và **Lịch sử Commit GitHub** (Mục III dưới đây) để giảng viên đối chiếu.
4. **Quyền điều chỉnh của giảng viên:** Giảng viên có quyền **trừ điểm trực tiếp cá nhân** nếu trong buổi vấn đáp thành viên đó không giải thích được phần code/mô hình do mình phụ trách.
5. **Xác nhận đồng thuận:** Bảng chia điểm chỉ có hiệu lực khi có **đầy đủ chữ ký xác nhận của tất cả 3/3 thành viên** trước khi nộp phiếu.

### 2.2 Biểu mẫu Bảng Phân Chia Điểm (Điền khi hoàn tất đồ án)

> **Điểm tổng của nhóm (GV chấm):** `........ / 24.0` &nbsp;|&nbsp; **Số thành viên:** `3`

| STT | Họ và tên | MSSV | Nhiệm vụ phụ trách chính | Đóng góp (%) | Điểm nhóm được chia (Tối đa 8.0) | Điểm cá nhân vấn đáp (Tối đa 2.0) | Tổng điểm (Tối đa 10.0) | Chữ ký xác nhận |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | **Lê Nguyễn Đức Anh** | `2451060001` | Data Engineering, EDA, Leakage Audit & Features (`dataset.py`, `features.py`, `01-eda.ipynb`, `DATASHEET.md`, `test_data.py`) | *~33.3%* | *.../8.0* | *.../2.0* | *.../10.0* | |
| **2** | **Phạm Minh Thiện** | `2451062037` | Modeling, CV Experimentation & HPO (`train.py`, `configs/`, `test_pipeline.py`, Stage 3–4 Log) | *~33.3%* | *.../8.0* | *.../2.0* | *.../10.0* | |
| **3** | **Đinh Huy Hoàng** | `2451062013` | Evaluation, Error Analysis, XAI, Demo & Docs (`evaluate.py`, `demo.py`, `02-error-analysis.ipynb`, `MODEL_CARD.md`, `test_behavior.py`) | *~33.3%* | *.../8.0* | *.../2.0* | *.../10.0* | |
| **TỔNG** | | | **Tổng hợp 3 thành viên** | **100%** | **$\le$ Quỹ điểm** | — | — | **Đủ 3/3 chữ ký** |

---

## III. Phân Công Chi Tiết 3 Thành Viên & Biểu Mẫu Task Log / Minh Chứng Git Commit

### 3.1 Ma trận Sở hữu Chi tiết (`TV1` — `TV2` — `TV3`)

| Thành viên | Vai trò chuyên môn | File / Module sở hữu trực tiếp | Giai đoạn chủ trì | Phần Slide & Thuyết trình |
| :--- | :--- | :--- | :--- | :--- |
| **TV1** | **Data Engineering, EDA & Anti-Leakage Lead** | `m5_forecasting/dataset.py`, `m5_forecasting/features.py`, `tests/test_data.py`, `notebooks/01-eda.ipynb`, `references/DATASHEET.md` | Giai đoạn 0, 2, 3 (khởi tạo `folds.csv`, kiểm toán 8 Leakage, Adversarial Validation) | Slide 1–5: Bài toán, Metric, EDA 5 câu hỏi, Chiến lược chống 8 loại Leakage & `folds.csv` |
| **TV2** | **Modeling, Experimentation & Tuning Lead** | `m5_forecasting/train.py`, `configs/*.yaml`, `tests/test_pipeline.py`, `reports/experiments.csv`, `pyproject.toml` / `requirements.txt` | Giai đoạn 1, 3, 4 (Baseline 2 tầng, 3 Sanity Checks, LightGBM/CatBoost/XGBoost, Optuna, OOF Blending) | Slide 6–9: Baseline Tầng 1–2, Sanity Checks, Nhật ký thí nghiệm 1-biến (`E00..E10`), Tuning & OOF Blend |
| **TV3** | **Evaluation, XAI & Demo Lead** | `m5_forecasting/evaluate.py`, `m5_forecasting/demo.py`, `tests/test_behavior.py`, `notebooks/02-error-analysis.ipynb`, `models/MODEL_CARD.md` | Giai đoạn 5, 6, 7 (WRMSSE 12 cấp, Error Analysis 100 mẫu, Ablation, CI/Stat tests, SHAP, Demo trực tiếp Gradio/Notebook) | Slide 10–14: Kết quả chính + Test 1 lần, Error Analysis, Ablation, SHAP & Demo trực tiếp |

### 3.2 Bảng Task Log & Đối Chiếu Lịch Sử Commit GitHub (Minh chứng bắt buộc nếu chênh lệch $> 2.0$ điểm)

| Mã Task | Giai đoạn | Mô tả công việc cụ thể | Người thực hiện | Trạng thái | Git Commit Hash (`git log --oneline`) | Minh chứng / File đầu ra |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- |
| `T01` | GĐ 0–1 | Khởi tạo khung CCDS v2, `pyproject.toml`, `requirements.txt`, `configs/*.yaml` | TV2 (+ TV1/TV3) | **Hoàn tất (Gate 0–1 PASS)** | `299b0e5` (`e942668`) | `README.md`, `configs/`, `m5_forecasting/config.py` |
| `T02` | GĐ 2 | Thực thi EDA 5 câu hỏi, kiểm tra 50+ dòng thô, SBC, Adversarial Validation & 8 Leakage Audit | TV1 (Lê Nguyễn Đức Anh) | **Hoàn tất (Gate 2 PASS)** | `e66704e` | `notebooks/01-eda.ipynb`, `references/DATASHEET.md`, `reports/figures/eda_*.png` |
| `T03` | GĐ 3 | Sinh `folds.csv` cố định, hoàn thiện `CausalLagRollingTransformer`, `InFoldTargetEncoder`, `StructuralZeroTransformer` & `test_data.py` | TV1 (Lê Nguyễn Đức Anh) | **Hoàn tất sẵn sàng Stage 3 (`folds.csv`, `dataset.py`, `features.py`, `test_data.py`)** | `e66704e` | `data/processed/folds.csv`, `dataset.py`, `features.py`, `tests/test_data.py` |
| `T04` | GĐ 3 | Chạy Baseline Tầng 1 (`SeasonalNaive`) & Tầng 2 (`LightGBM Tweedie`) + 3 Sanity Checks + `test_pipeline.py` | TV2 | **Hoàn tất (Gate 3 PASS)** | `6d4c8fa` | `train.py`, `configs/local.yaml`, `reports/experiments.csv` (`E00–E01`), `reports/stage3_sanity_checks.json`, `tests/test_pipeline.py` |
| `T05` | GĐ 4 | Chạy vòng lặp 1-biến FE nhân quả, hàm mất mát, đa dạng mô hình (LGBM/CatBoost/XGB), Optuna & Nested LOFO OOF Blend (`E02..E10`) | TV2 | **Hoàn tất (Gate 4 PASS)** | `695b7cc` (`284ca2c`) | `train.py`, `configs/stage4.yaml`, `models/oof_*.npy`, `models/e09_optuna_study.json`, `reports/experiments.csv` (`E02..E10`), `tests/test_pipeline.py` |
| `T06` | GĐ 5 | Error Analysis 100 mẫu, Ablation Study, Bootstrap 95% CI, Wilcoxon/5×2cv, CheckList, SHAP & Test mở 1 lần | TV3 | **Hoàn tất** (đã rà soát 100/100 mẫu & mở Test 1 lần ngày 25/12/2026: `E08 = 0.6741`) | `5d889ee` | `stage5.py`, `evaluate.py`, `report_e08.py`, `final_test.py`, `notebooks/02-error-analysis.ipynb`, `reports/stage5_*.csv`, `reports/bao_cao_E08/`, `reports/final_E08/`, `models/MODEL_CARD.md` |
| `T07` | GĐ 6 | Hoàn thiện 3 lớp `pytest` & Demo trực tiếp cục bộ (`Gradio` / Notebook) nạp mô hình thật | TV3 + TV2 | **Hoàn tất** (Gradio offline `demo.py` + `tests/test_behavior.py` pass 100%) | `5d889ee` (`c298f8c`) | `demo.py`, `tests/test_behavior.py` |
| `T08` | GĐ 7 | Viết Báo cáo 10 phần, `MODEL_CARD.md`, Slide thuyết trình & tập duyệt phản biện | Cả 3 TV | **Đã đồng bộ báo cáo & hoàn tất kiểm chứng GĐ C (`E11–E14`, `BAO_CAO_TV3.pdf`)**; đã điền đầy đủ `Họ tên, MSSV` 3 TV; còn hoàn thiện Slide | *[Cập nhật khi nộp]* | `models/MODEL_CARD.md`, `reports/bao_cao_tv3/BAO_CAO_TV3.md`, `reports/bao_cao_tv3/BAO_CAO_TV3.pdf`, `reports/bao_cao_E08/BAO_CAO.md`, Slide |

> **Ghi chú chuyển tiếp Giai đoạn 4–6 & kiểm chứng Giai đoạn C (Đã hoàn tất nghiệm thu):** Hạng mục `T05` (GĐ 4 — vòng lặp 1-biến `E02..E10`: lọc số 0 cấu trúc `E02`, `CausalLagRolling` `E03`, kiểm định & loại bỏ LOO TE `E04`, tương tác giá/SNAP `E05`, so sánh `Tweedie p=1.1/1.2` vs `Poisson` `E06a/b`, đa dạng họ mô hình `CatBoost GPU` `E07` & `XGBoost CUDA` `E08` = `0.6683 ± 0.0619`, `Optuna TPESampler(seed=42)` LightGBM `E09` = `0.6807 ± 0.0639`, và `E10` = `0.6650 ± 0.0395`) đã được TV3 đánh giá đầy đủ ở `T06–T07`. Sau kiểm định thống kê & Ablation (`E10 − E08 = -0.0033`, `p = 0.51`, `E10` vượt ngưỡng thời gian `2.966 s` đầu-cuối và thua fold 4 `0.592` vs `0.550`), nhóm chốt **`E08`** làm mô hình cuối, hoàn tất rà soát **100/100** mẫu lỗi, mở tập Test `d_1914..d_1941` **duy nhất 1 lần** ngày 25/12/2026 (`E08 WRMSSE = 0.6741`, khóa tại `reports/final_E08/`) và hoàn thiện demo Gradio cục bộ (`demo.py`). Tiếp theo ở Giai đoạn C (`stage_c.py`), nhóm đã tối ưu Peak RAM bằng `QuantileDMatrix` streaming (`−5.706,1 MB` / `−25,2%` OS peak ở fold 0) và thử nghiệm 4 giả thuyết 1-biến **`E11–E14`** chỉ trên 5-fold CV `d_1..d_1913` (cả 4 đều `discard` trên WRMSSE 12 cấp; không mở lại Test; `E08` tiếp tục là mô hình đơn tốt nhất).

---

## IV. Kế Hoạch Demo Sản Phẩm Trực Tiếp (Tiêu Chí 1.0 Điểm Báo Cáo)

Mục tiêu: Chứng minh **mô hình hoạt động thực tế mượt mà** (*Gradio cục bộ hoặc Notebook Demo*) trong **3 phút** ngay tại buổi bảo vệ, chạy 100% offline không cần Web Server phức tạp hay mạng Internet.

### 4.1 Kịch bản Trình diễn Trực tiếp (Live Demo Script)
1. **Bước 1 — Demo Mô Hình Trực Tiếp trên Gradio cục bộ / Notebook Demo (2 phút):**
   - Khởi chạy `python -c "from m5_forecasting.demo import launch_demo; launch_demo()"` (mở tại `http://127.0.0.1:7860`) hoặc mở trực tiếp Notebook Demo gọi `predict_single_series()`.
   - Chọn trực tiếp 2 ví dụ đối lập: *(a) SKU nhóm `FOODS` bán đều* và *(b) SKU nhóm `HOBBIES` có độ thưa/zero-inflation cao*.
   - Hiển thị chuỗi 28 ngày lịch sử nối tiếp 28 ngày dự báo không âm, đối chiếu trực tiếp với sàn `SeasonalNaiveBaseline` và biểu đồ giải thích cục bộ **SHAP Waterfall**.
   - Nhập thử 1 đầu vào sai định dạng (vd: `horizon = 35` hoặc doanh số âm) $\rightarrow$ chứng minh `Pydantic` (`ForecastRequest`) chặn lỗi ngay lập tức.
2. **Bước 2 — Kiểm thử Tự động & Khả năng Tái lập (45 giây):**
   - Mở terminal chạy nhanh `pytest -q` để chứng minh cả 3 lớp test (`test_data.py`, `test_pipeline.py`, `test_behavior.py` — Data Contract, Anti-Leakage, WRMSSE, CheckList MFT/INV/DIR, Demo Contract) pass 100% trong vài giây.

### 4.2 Kịch bản Dự phòng (Offline Fallback Plan)
- Toàn bộ checkpoint nhẹ / dự đoán mẫu và giao diện Gradio/Notebook chạy hoàn toàn **local (offline)** trong `.venv`, không phụ thuộc Internet hay API bên ngoài.
- Nếu môi trường Python trực tiếp trên máy chiếu gặp sự cố bất khả kháng, chạy lại trên máy thành viên dự phòng đã cài sẵn `.venv` và có video quay màn hình thao tác demo chuẩn 1080p làm phương án dự phòng cuối cùng.

---

## V. Ngân Hàng Câu Hỏi Vấn Đáp Cá Nhân (Tiêu Chí 2.0 Điểm / Sinh Viên)

> **Lưu ý từ Phiếu chấm điểm:** Điểm Vấn đáp đánh giá khả năng *"Giải thích được lý do chọn thuật toán, độ đo, kỹ thuật tiền xử lý và hiểu nguyên lý hoạt động của mô hình"*. Giảng viên có quyền trừ điểm cá nhân nếu thành viên không giải thích được phần code mình phụ trách.

### 5.1 Câu hỏi Nền tảng Chung (Mọi thành viên bắt buộc nắm vững)
1. **Vì sao không dùng RMSE hay MAPE truyền thống mà phải dùng WRMSSE 12 cấp cho M5?**
   - *Gợi ý trả lời:* MAPE bị chia cho `0` (*undefined/infinite*) trên hàng nghìn chuỗi có nhiều ngày doanh số bằng `0` (*zero-inflation*). RMSE thông thường bị thống trị bởi các mặt hàng giá rẻ bán số lượng lớn mà bỏ qua tỷ trọng doanh thu. WRMSSE chuẩn hóa sai số bình phương bằng sai phân bậc 1 của lịch sử huấn luyện (tính bất biến thang đo — *scale-free*), đồng thời đánh trọng số theo doanh thu đô-la (`sales * sell_price`) và đo lường đồng thời trên cả **12 cấp độ phân cấp** (chia đều $1/12$ cho mỗi cấp).
2. **Tại sao chọn LightGBM với hàm mất mát Tweedie thay vì hồi quy MSE hoặc Random Forest?**
   - *Gợi ý trả lời:* Doanh số bán lẻ M5 mang bản chất dữ liệu đếm không âm với tỷ lệ điểm `0` lớn (*Compound Poisson–Gamma*). Hàm mất mát **Tweedie** với tham số $p \in (1, 2)$ (vd: $p = 1.1$) mô hình hóa trực tiếp khối xác suất tại `0` kết hợp đuôi lệch phải dương, giúp dự báo tự nhiên $\hat{y} \ge 0$ và không bị kéo lệch bởi ngày ngoại lai như MSE. LightGBM nhanh hơn Random Forest và XGBoost truyền thống ở quy mô hàng chục triệu dòng nhờ histogram-based splitting và Leaf-wise growth.
3. **Thế nào là rò rỉ dữ liệu (`Data Leakage`) và dự án đã chặn những loại rò rỉ nào?**
   - *Gợi ý trả lời:* Dẫn chiếu khung 8 loại của Kapoor & Narayanan (2023): khóa cứng `d_1914..d_1941` (`L1.1`), tách trước rồi mới `fit` trong `Pipeline` + Leave-One-Out `InFoldTargetEncoder` (`L1.2`), tính trọng số đô-la WRMSSE chỉ trên Train fold (`L2`), dùng Expanding Origin CV + bắt buộc `lag >= 28` cho dự báo trực tiếp 28 ngày (`L3.1`), `groupby("id")` khi tạo lag/rolling (`L3.2`).

### 5.2 Câu hỏi Sâu cho TV1 (Data Engineering, EDA & Anti-Leakage)
1. *Giải thích cơ chế hoạt động của `build_temporal_folds()` trong `dataset.py`. Vì sao dùng Expanding Origin thay vì `KFold(shuffle=True)` hay Rolling Window cố định?*
   - Trả lời về thứ tự nhân quả thời gian (`max(train_d) + embargo_days < min(val_d)`), 5 khối 28 ngày không giao nhau sát `d_1913` giúp mô hình tận dụng tối đa lịch sử mùa vụ nhiều năm (ưu thế của Expanding Origin cho bài toán dài hạn 5 năm).
2. *Sự khác biệt giữa "số 0 cấu trúc" (structural zeros) và "số 0 nhu cầu" (demand zeros) trong M5 là gì? Xử lý nhầm hai loại này gây hại gì?*
   - Trước tuần `wm_yr_wk` đầu tiên có `sell_price`, sản phẩm chưa được bày bán; nếu giữ làm nhãn `0` khi huấn luyện sẽ làm mô hình học sai tương quan giá/lịch và kéo tụt dự báo trung bình của sản phẩm mới mở bán.
3. *`InFoldTargetEncoder` tính toán khác nhau như thế nào giữa `.fit_transform(X_train)` và `.transform(X_val)`?*
   - Trong `.fit_transform` dùng công thức **Leave-One-Out (LOO)** trừ đi chính $y_i$ của dòng hiện tại `(group_sum - y_i + smoothing * global_mean_) / (group_count - 1 + smoothing)` để tránh mục tiêu tự dự đoán chính nó; trong `.transform` dùng thống kê đầy đủ đã học từ Train fold và gán `global_mean_` cho nhóm chưa từng thấy.
4. *Vì sao `CausalLagRollingTransformer` phải ném `ValueError` nếu `min(lags) < 28`?*
   - Khi dự báo đồng loạt 28 ngày tương lai $[t_0+1, t_0+28]$ không chạy đệ quy, ngày thứ 28 ($t_0+28$) không hề có dữ liệu thực của ngày $t_0+27$ (`lag_1`) lúc suy luận; dùng `lag < 28` ở giai đoạn tạo bảng đặc trưng đồng nghĩa rò rỉ dữ liệu tương lai (`L3.1`).

### 5.3 Câu hỏi Sâu cho TV2 (Modeling, Experimentation & Tuning)
1. *Giải thích nguyên lý hoạt động của thuật toán GBDT (LightGBM) và sự khác biệt giữa Leaf-wise (LightGBM) với Depth-wise (XGBoost) và Oblivious Trees (CatBoost).*
   - Trình bày cơ chế boosting phần dư / gradient bậc 1 & bậc 2 (Hessian), cắt nhánh theo histogram, rủi ro overfit của Leaf-wise khi `num_leaves` lớn và cách kiểm soát bằng `min_child_samples`, `max_depth`, `reg_lambda`.
2. *3 Sanity Checks trong Giai đoạn 3 giải quyết bài toán gì? Nếu mô hình fail Check 2 (Input-Independent Baseline) thì chứng tỏ điều gì?*
   - Bắt bệnh "chết âm thầm"; nếu mô hình thật không thắng mô hình đầu vào toàn `0`, chứng tỏ các đặc trưng `X` không mang thông tin hữu ích hoặc pipeline ánh xạ nhãn/đặc trưng bị lệch hàng.
3. *Vì sao trong Experiment Log chỉ được phép thay đổi 1 biến mỗi lần và vì sao không được chạm vào `d_1914..d_1941` khi tune Optuna hay tìm trọng số Blend?*
   - Để cô lập quan hệ nhân quả giữa thay đổi và mức tăng/giảm WRMSSE; chạm vào Test lặp đi lặp lại biến Test thành tập Validation ẩn (*Selection Bias* / *Test Overfitting*).
4. *Giải thích công thức chẩn đoán trực giao (Orthogonalization) giữa Bias, Variance và Shift khi đọc cặp số Train WRMSSE vs Val WRMSSE.*

### 5.4 Câu hỏi Sâu cho TV3 (Evaluation, XAI & Demo)
1. *Giải thích chi tiết cách `compute_m5_hierarchy_weights()` tính trọng số cho 12 cấp mà không gây Leakage `L2`.*
   - Chỉ lấy `sales * sell_price` trên 28 ngày cuối của tập **Train** (tuyệt đối không lấy của kỳ Validation/Test), cộng tổng theo 12 cấp trong `M5_HIERARCHY_LEVEL_COLS`, chuẩn hóa mỗi cấp sao cho tổng bằng `1/12` để tổng 12 cấp bằng `1.0`.
2. *Ablation Study khác gì với Feature Importance? Kết quả 100-sample Error Analysis giúp quyết định cải tiến tiếp theo như thế nào?*
   - Feature importance đo tần suất/gain chia nhánh bên trong mô hình, còn Ablation Study đo trực tiếp chênh lệch metric $\Delta \text{WRMSSE}$ trên CV khi loại bỏ từng thành phần hệ thống; Error Analysis định lượng cận trên ROI của từng nhóm lỗi (`stockout`, `promo`, `holiday`, `cold_start`, `outlier`).
3. *CheckList MFT/INV/DIR và biểu đồ SHAP giúp phát hiện những lỗi nào mà chỉ số WRMSSE trung bình không thấy được?*
   - Phát hiện lỗi logic cục bộ (đơn điệu ngược chiều giá/lịch sử, phụ thuộc thứ tự dòng) và phát hiện **Shortcut Learning / rò rỉ `L2` ẩn** qua SHAP Summary/Waterfall.
4. *Giải thích cách `demo.py` bảo đảm nhất quán đặc trưng (chống Training-Serving Skew) và vì sao bài toán M5 dễ gặp Stockout Feedback Loop nếu áp dụng thực tế?*
   - Dùng chung `Pipeline` từ `features.py` giữa huấn luyện và dự báo demo, kiểm tra đầu vào chặt qua Pydantic (`ForecastRequest`, chặn ngày sai/giá âm/`NaN`), ép dự báo $\ge 0$; nếu đưa vào thực tế cần nhận diện các chuỗi `0` do hết hàng (*stockout*) trước khi tái huấn luyện để tránh vòng xoáy dự báo giảm dần.
