from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.forecast import forecast_hourly, load_artifact
from src.train_model import DEFAULT_DATA_PATH, DEFAULT_MODEL_PATH, train_and_save

st.set_page_config(page_title="Dự báo nhu cầu điện theo giờ", layout="wide")
st.title("Dự báo nhu cầu điện năng theo giờ (PJM - PJMW)")
st.caption("Sử dụng dữ liệu PJM Hourly Energy Consumption để huấn luyện và dự báo theo giờ.")

DATA_PATH = Path(DEFAULT_DATA_PATH)
MODEL_PATH = Path(DEFAULT_MODEL_PATH)

with st.sidebar:
    st.header("Thiết lập")
    data_file = st.text_input("Đường dẫn dữ liệu", value=str(DATA_PATH))
    model_file = st.text_input("Đường dẫn model", value=str(MODEL_PATH))
    retrain = st.button("Huấn luyện lại mô hình")


def ensure_model(data_path: Path, model_path: Path, force_retrain: bool = False):
    if force_retrain or (not model_path.exists()):
        with st.spinner("Đang huấn luyện mô hình, vui lòng chờ..."):
            metrics = train_and_save(data_path=data_path, model_path=model_path)
        st.success("Huấn luyện mô hình thành công")
        return metrics
    artifact = load_artifact(model_path)
    return artifact.get("metrics", {})


def build_explanation(
    forecast_df: pd.DataFrame,
    history: pd.DataFrame,
    metrics_dict: dict,
    gap_hours: int,
) -> str:
    def _safe_time_label(value) -> str:
        dt = pd.to_datetime(value, errors="coerce")
        if pd.isna(dt):
            return "N/A"
        return dt.strftime("%Y-%m-%d %H:%M")

    avg_forecast = float(forecast_df["Forecast_MW"].mean())
    first_value = float(forecast_df["Forecast_MW"].iloc[0])
    last_value = float(forecast_df["Forecast_MW"].iloc[-1])
    change_pct = ((last_value - first_value) / first_value * 100) if abs(first_value) > 1e-9 else 0.0

    max_row = forecast_df.loc[forecast_df["Forecast_MW"].idxmax()]
    min_row = forecast_df.loc[forecast_df["Forecast_MW"].idxmin()]

    recent_24h_avg = float(history["load_mw"].tail(24).mean())
    delta_vs_recent = avg_forecast - recent_24h_avg
    delta_vs_recent_pct = (delta_vs_recent / recent_24h_avg * 100) if abs(recent_24h_avg) > 1e-9 else 0.0

    if change_pct > 2:
        trend_text = "xu hướng tăng"
    elif change_pct < -2:
        trend_text = "xu hướng giảm"
    else:
        trend_text = "xu hướng tương đối ổn định"

    rmse = float(metrics_dict.get("rmse", 0.0))
    rmse_pct = (rmse / avg_forecast * 100) if avg_forecast > 1e-9 else 0.0
    if rmse_pct <= 3:
        confidence_text = "độ tin cậy khá tốt"
    elif rmse_pct <= 7:
        confidence_text = "độ tin cậy ở mức trung bình"
    else:
        confidence_text = "độ tin cậy chưa cao"

    gap_note = ""
    if gap_hours > 0:
        gap_note = (
            f"- Bạn đang dự báo bắt đầu cách mốc dữ liệu lịch sử {gap_hours} giờ, "
            "nên kết quả càng xa hiện tại càng cần tham khảo thận trọng.\n"
        )

    explanation = (
        f"- Trung bình trong giai đoạn dự báo: **{avg_forecast:,.1f} MW**.\n"
        f"- So với trung bình 24 giờ gần nhất của dữ liệu lịch sử, mức dự báo **{'cao hơn' if delta_vs_recent >= 0 else 'thấp hơn'}** "
        f"khoảng **{abs(delta_vs_recent):,.1f} MW** ({abs(delta_vs_recent_pct):.2f}%).\n"
        f"- Toàn giai đoạn có **{trend_text}** ({change_pct:+.2f}% từ giờ đầu đến giờ cuối).\n"
        f"- Giờ cao điểm dự kiến: **{_safe_time_label(max_row['Datetime'])}** với **{max_row['Forecast_MW']:,.1f} MW**.\n"
        f"- Giờ thấp điểm dự kiến: **{_safe_time_label(min_row['Datetime'])}** với **{min_row['Forecast_MW']:,.1f} MW**.\n"
        f"- Sai số RMSE khi kiểm thử: **{rmse:,.1f} MW** (~{rmse_pct:.2f}% so với mức tải trung bình dự báo), {confidence_text}.\n"
        f"{gap_note}"
    )
    return explanation


data_path = Path(data_file)
model_path = Path(model_file)

if not data_path.exists():
    st.error(f"Không tìm thấy file dữ liệu: {data_path}")
    st.stop()

metrics = ensure_model(data_path, model_path, retrain)
artifact = load_artifact(model_path)
history_df = artifact["history"].copy()
history_df["Datetime"] = pd.to_datetime(history_df["Datetime"])

last_time = history_df["Datetime"].max()
next_hour = last_time + pd.Timedelta(hours=1)

col_a, col_b, col_c = st.columns(3)
col_a.metric("Thời điểm dữ liệu gần nhất", str(last_time))
col_b.metric("Giá trị gần nhất (MW)", f"{history_df['load_mw'].iloc[-1]:,.2f}")
if metrics:
    col_c.metric("RMSE", f"{metrics.get('rmse', 0):,.2f}")

st.subheader("Cấu hình dự báo")
left, right = st.columns([1, 1])
start_input = left.datetime_input("Thời điểm bắt đầu dự báo", value=next_hour.to_pydatetime())
hours = right.slider("Số giờ dự báo", min_value=1, max_value=336, value=24, step=1)

if start_input is None:
    start_time = next_hour
else:
    start_time = pd.Timestamp(start_input)

if start_time < next_hour:
    st.warning("Thời điểm bắt đầu nhỏ hơn mốc dữ liệu mới nhất. Hệ thống sẽ bắt đầu từ giờ kế tiếp dữ liệu.")
    start_time = next_hour

if st.button("Chạy dự báo", type="primary"):
    base_start = next_hour
    gap_hours = int((start_time - base_start).total_seconds() // 3600)
    total_hours = gap_hours + hours

    if total_hours <= 0:
        st.error("Khoảng thời gian dự báo không hợp lệ.")
        st.stop()

    history_values = history_df["load_mw"].astype(float).tolist()
    full_forecast = forecast_hourly(
        artifact=artifact,
        start_time=base_start,
        hours=total_hours,
        history_values=history_values,
    )

    output = full_forecast.tail(hours).reset_index(drop=True)
    st.subheader("Kết quả dự báo")
    st.dataframe(output, use_container_width=True)

    st.subheader("Giải thích kết quả (dễ hiểu)")
    st.markdown(build_explanation(output, history_df, metrics, gap_hours))

    peak_col, low_col = st.columns(2)
    top_peaks = output.nlargest(3, "Forecast_MW")[["Datetime", "Forecast_MW"]].reset_index(drop=True)
    top_lows = output.nsmallest(3, "Forecast_MW")[["Datetime", "Forecast_MW"]].reset_index(drop=True)

    with peak_col:
        st.markdown("**Top 3 giờ cao điểm dự kiến**")
        st.dataframe(top_peaks, use_container_width=True)

    with low_col:
        st.markdown("**Top 3 giờ thấp điểm dự kiến**")
        st.dataframe(top_lows, use_container_width=True)

    chart_hist = history_df.tail(24 * 7)[["Datetime", "load_mw"]].rename(columns={"load_mw": "Actual_MW"})
    chart_df = output.rename(columns={"Forecast_MW": "Dự báo_MW"})

    st.subheader("Biểu đồ (7 ngày gần nhất + dự báo)")
    st.line_chart(
        {
            "Thực tế (7 ngày gần nhất)": chart_hist.set_index("Datetime")["Actual_MW"],
            "Dự báo": chart_df.set_index("Datetime")["Dự báo_MW"],
        }
    )

    csv_bytes = output.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Tải kết quả CSV",
        data=csv_bytes,
        file_name="pjmw_hourly_forecast.csv",
        mime="text/csv",
    )

st.markdown("---")
st.write("Mẹo: Nếu thay file dữ liệu, bấm **Huấn luyện lại mô hình** để cập nhật model.")
