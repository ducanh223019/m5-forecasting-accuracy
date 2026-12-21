"""Bộ kiểm thử tổng hợp 3 lớp (trong bộ nhớ) cho gói `m5_forecasting`.

Kiến trúc DAG: `data -> train -> evaluate` (kế hoạch 8 giai đoạn).
Phụ trách chung 3 thành viên:
- `test_data.py`: TV1 (`Data Engineering, EDA & Anti-Leakage`, `L1.1–L3.3`).
- `test_pipeline.py`: TV2 (`Modeling, Experimentation & Tuning`, `L1.2`, `L3.1–L3.2`).
- `test_behavior.py`: TV3 (`Evaluation, XAI & Serving`, `L2`, `CheckList MFT/INV/DIR`).
"""
