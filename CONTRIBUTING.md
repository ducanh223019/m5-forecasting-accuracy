# Contributing & 3-Member Git Workflow

Kế hoạch và mã nguồn trong repository này tuân theo quy trình phối hợp 3 thành viên (**TV1 / TV2 / TV3**, tỷ trọng `32.8% / 34.1% / 33.2%`) trong sprint 14 ngày trên **Google Colab**.

## 1. Cấu trúc nhánh Git (Branching Model)

| Nhánh | Vai trò | Quy tắc merge |
| :--- | :--- | :--- |
| **`main`** | Nhánh ổn định, bảo vệ — chỉ chứa các mốc đã qua kiểm định. | Chỉ merge từ `dev` tại **4 mốc Quality Gate** (`tag: gate-0`, `gate-1`, `gate-2`, `gate-3-final`). Cấm push trực tiếp. |
| **`dev`** | Nhánh tích hợp hằng ngày của cả 3 thành viên. | Merge qua PR (yêu cầu CI xanh + `>= 1` peer review). Dùng **Squash & Merge** từ nhánh `feat/*`. |
| **`feat/tv1-*`, `feat/tv2-*`, `feat/tv3-*`** | Nhánh tính năng cá nhân (vòng đời `1–2` ngày). | Mỗi người chỉ sửa các tệp thuộc quyền sở hữu của mình (xem Bảng Sở hữu File trong tài liệu Plan). |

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
