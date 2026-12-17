# Dữ liệu Thô Kaggle M5 (Bỏ qua trên Git)

Tải bộ dữ liệu cuộc thi **M5 Forecasting – Accuracy** về thư mục này (hoặc thư mục Google Drive dùng chung) và giải nén:

```bash
kaggle competitions download -c m5-forecasting-accuracy -p data_raw
```

## 3 Tệp CSV Bắt buộc (`~325 MB` tổng)

1. `sales_train_evaluation.csv` (`30,490` dòng $\times$ `1,947` cột: `d_1..d_1941`) — **DÙNG TỆP NÀY**, KHÔNG dùng `sales_train_validation.csv` (thiếu 28 ngày Locked Test `d_1914..d_1941`).
2. `calendar.csv` (`1,969` dòng $\times$ `14` cột).
3. `sell_prices.csv` (`6,841,121` dòng $\times$ `4` cột).
