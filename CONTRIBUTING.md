# Contributing & 3-Member Git Workflow

Kế hoạch và mã nguồn trong repository này tuân theo quy trình phối hợp 3 thành viên (**TV1 / TV2 / TV3**, chia đều chính xác **`33.3% / 33.3% / 33.3%`** — `39.0h` / thành viên) trong sprint 14 ngày trên **Google Colab**.

## 1. Cấu trúc nhánh Git (Branching Model — 3 Nhánh Thành Viên → `main`)

| Nhánh | Chủ sở hữu | Vai trò & Quy tắc merge |
| :--- | :---: | :--- |
| **`main`** | Cả nhóm (Protected) | Nhánh chính bảo vệ — chỉ kéo/merge qua **Pull Request** từ 3 nhánh thành viên khi CI xanh + `>= 1` peer review (tag `gate-0`, `gate-1`, `gate-2`, `gate-3-final`). Cấm push trực tiếp. |
| **`feat/tv1-data-fe`** | **TV1** | Nhánh làm việc riêng cho Data, Polars ETL, Causal FE, Colab Bootstrap & EDA (`CA_1..CA_3`). Push hằng ngày lên `origin/feat/tv1-data-fe`, mở PR kéo về `main`. |
| **`feat/tv2-modeling`** | **TV2** | Nhánh làm việc riêng cho Temporal CV, Baselines, PA 3 LightGBM & M4 (`CA_4, TX_1..TX_3`). Push hằng ngày lên `origin/feat/tv2-modeling`, mở PR kéo về `main`. |
| **`feat/tv3-eval-qa`** | **TV3** | Nhánh làm việc riêng cho WRMSSE Engine, Pytest/QA, SHAP, Inventory & Integration (`WI_1..WI_3`). Push hằng ngày lên `origin/feat/tv3-eval-qa`, mở PR kéo về `main`. |

> **Quy tắc đồng bộ hằng ngày:** Trước khi bắt đầu việc mới hoặc mở PR kéo lên `main`, mỗi thành viên đồng bộ nhánh của mình với `main`:
> ```bash
> git fetch origin
> git checkout feat/tv<X>-...
> git merge origin/main
> ```

## 2. Quy ước Commit (Conventional Commits)

- `feat(data): ...` / `feat(features): ...` / `feat(models): ...` / `feat(metrics): ...`
- `fix(leakage): ...` / `fix(inventory): ...`
- `exp(tweedie): ...`
- `docs(plan): ...` / `docs(adr): ...`
- `test(smoke): ...` / `test(wrmsse): ...`
- `chore(ci): ...`

## 3. Tiêu chuẩn bắt buộc trước khi mở PR

1. **Ranh giới Notebook vs `src/m5_forecasting/`:** Toàn bộ logic xử lý dữ liệu, tạo đặc trưng, tính WRMSSE, huấn luyện, SHAP và mô phỏng tồn kho phải nằm trong `src/m5_forecasting/` có unit test đi kèm. Notebook trong `notebooks/` chỉ là lớp điều phối mỏng và **bắt buộc xóa output** trước khi commit (`nbstripout`).
2. **Tuân thủ Data & API Contracts:**
   - Dùng Polars `.unpivot()` (cấm `.melt()`).
   - Mã hóa phân loại sang `Int16`/`Int8` qua `category_maps.json` (cấm truyền `pl.Categorical` vào LightGBM `4.x`, cấm `float16`).
   - Luôn dùng `callbacks=[...]` và `boost_from_average: true` với LightGBM `4.x`, `num_threads: -1`, `observed=True` trên Pandas.
   - Không lưu CSV/Parquet/weights/`kaggle.json`/`.env` vào Git.
3. **Kiểm tra cục bộ nhanh:**
   ```bash
   ruff check .
   ruff format --check .
   pytest -q
   ```

## 4. Nhịp đồng bộ hằng ngày

- **Daily Sync (`21:00`, 10 phút):** (1) PR đã merge hôm nay? (2) Giao diện/artifact bàn giao ngày mai? (3) Có blocker về RAM/timeout Colab không?
- **Gate Review (`21:30` các ngày N2, N5, N9, N13 — 30 phút):** Kiểm tra đủ checklist Gate và tag trên `main`.
