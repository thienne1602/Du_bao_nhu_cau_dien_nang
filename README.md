# Web dự báo nhu cầu điện năng theo giờ (PJM)

Ứng dụng web sử dụng dữ liệu **PJM Hourly Energy Consumption** để dự báo nhu cầu điện theo giờ cho khu vực **PJMW**.

## 1) Cài đặt

```bash
pip install -r requirements.txt
```

## 2) Chạy ứng dụng

```bash
streamlit run app.py
```

## 3) Cách dùng

1. Mở app và kiểm tra đường dẫn dữ liệu (`data/PJMW_hourly.csv`).
2. Bấm **Huấn luyện lại mô hình** nếu muốn train model mới.
3. Chọn thời điểm bắt đầu và số giờ dự báo.
4. Bấm **Chạy dự báo** để xem bảng, biểu đồ và tải CSV.

## 4) Mô hình

- Thuật toán: `HistGradientBoostingRegressor` (scikit-learn)
- Đặc trưng:
  - Thời gian: giờ, thứ, tháng, ngày trong năm
  - Chu kỳ sin/cos theo giờ và thứ
  - Trễ: `lag_1`, `lag_24`, `lag_168`
  - Trung bình trượt: 24 giờ, 168 giờ
