from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

NUM = ["temp", "hum", "windspeed"]
CAT = ["season", "yr", "mnth", "hr", "holiday", "weekday", "workingday", "weathersit"]
WEATHER = {1: "Quang, ít mây", 2: "Sương mù, nhiều mây", 3: "Mưa/tuyết nhẹ", 4: "Thời tiết xấu"}

st.set_page_config(page_title="BikeInsight", page_icon="🚲", layout="wide")

st.markdown("""<style>
.stApp{background:#121416;color:#e8ecea}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:#1b1f22;border-right:1px solid #2c3236}
[data-testid="stSidebar"] h2{color:#2dd4a7}
[data-testid="stSidebar"] [role="radiogroup"] label{width:100%;padding:12px;border-left:4px solid transparent;margin:0}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#262c30;border-left-color:#2dd4a7}
[data-testid="stSidebar"] p,[data-testid="stWidgetLabel"] p{color:#e8ecea}
.bar{background:#1b1f22;padding:16px 22px;border-radius:12px;font-size:18px;margin-bottom:18px}
.card{background:#1f2427;border-radius:12px;padding:18px;display:flex;gap:14px;align-items:center;margin-bottom:14px}
.ico{width:48px;height:48px;border-radius:50%;background:#2dd4a7;display:flex;align-items:center;justify-content:center;font-size:22px}
.card b{display:block;color:#2dd4a7;font-size:26px}.card span{color:#9aa5a1;font-size:13px}
</style>
<div class="bar">🚲 Thời tiết, ngày nghỉ lễ và nhu cầu thuê xe đạp công cộng</div>""", unsafe_allow_html=True)

@st.cache_data
def load(src):
    df = pd.read_csv(src, parse_dates=["dteday"])
    return df.sort_values(["dteday", "hr"]).reset_index(drop=True)

@st.cache_resource(show_spinner="Đang huấn luyện 4 mô hình...")
def train(df):
    old = df.dteday < "2012-08-07"
    tr, te = df[old], df[~old]
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=150, max_depth=20, min_samples_leaf=2, random_state=42, n_jobs=2),
        "XGBoost": XGBRegressor(n_estimators=250, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=42, n_jobs=2),
    }
    rows, pipes = [], {}
    for name, m in models.items():
        pre = ColumnTransformer([("num", StandardScaler(), NUM), ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT)])
        pipes[name] = Pipeline([("pre", pre), ("model", m)]).fit(tr[NUM + CAT], tr.cnt)
        p = pipes[name].predict(te[NUM + CAT])
        rows.append([name, mean_absolute_error(te.cnt, p), np.sqrt(mean_squared_error(te.cnt, p)), r2_score(te.cnt, p)])
    scores = pd.DataFrame(rows, columns=["Mô hình", "MAE", "RMSE", "R²"])
    xgb = pipes["XGBoost"]
    imp = permutation_importance(xgb, te[NUM + CAT], te.cnt, scoring="neg_mean_absolute_error", n_repeats=3, random_state=42)
    imp = pd.Series(imp.importances_mean, index=NUM + CAT).sort_values(ascending=False)
    compare = pd.DataFrame({"Thực tế": te.cnt.values, "Dự đoán": xgb.predict(te[NUM + CAT])})
    return xgb, scores, imp, compare

st.sidebar.header("BikeInsight")
page = st.sidebar.radio("Menu", ["Dashboard", "Dự báo một giờ", "Dự báo hàng loạt", "Đánh giá mô hình", "Giới thiệu hệ thống"], label_visibility="collapsed")

local = Path(__file__).with_name("hour.csv")
src = local if local.exists() else st.file_uploader("Tải lên hour.csv", type="csv")
if src is None:
    st.info("Hãy tải lên tệp hour.csv ở ô phía trên.")
    st.stop()
df = load(src)

if page == "Dashboard":
    st.subheader("Tổng quan dữ liệu 2011–2012")
    hourly = df.groupby("hr").cnt.mean()
    cards = [("📊", f"{df.cnt.sum():,}", "Tổng lượt thuê"), ("🕒", f"{len(df):,}", "Bản ghi theo giờ"), ("📈", f"{df.cnt.mean():.2f}", "Lượt thuê TB mỗi giờ"),
             ("⏰", f"{hourly.idxmax()} giờ", "Giờ cao điểm"), ("🎉", f"{df[df.holiday == 1].cnt.mean():.2f}", "TB giờ ngày lễ"), ("📅", f"{df[df.holiday == 0].cnt.mean():.2f}", "TB giờ không lễ")]
    cols = st.columns(3)
    for i, (icon, value, label) in enumerate(cards):
        cols[i % 3].markdown(f'<div class="card"><div class="ico">{icon}</div><div><b>{value}</b><span>{label}</span></div></div>', unsafe_allow_html=True)
    st.subheader("Lượt thuê trung bình theo giờ")
    lines = df.pivot_table(index="hr", columns="workingday", values="cnt").rename(columns={0: "Cuối tuần / ngày lễ", 1: "Ngày làm việc"})
    st.line_chart(lines, color=["#f5b942", "#2dd4a7"], height=380)
    a, b = st.columns(2)
    a.subheader("Theo thời tiết")
    a.bar_chart(df.groupby("weathersit").cnt.mean().rename(index=WEATHER), color="#2dd4a7")
    b.subheader("Theo tháng")
    b.area_chart(df.groupby("mnth").cnt.mean(), color="#a78bfa")
elif page == "Giới thiệu hệ thống":
    st.title("Giới thiệu hệ thống")
    st.info("Đánh giá tác động của thời tiết và ngày nghỉ lễ đến nhu cầu thuê xe đạp công cộng tại đô thị bằng mô hình hồi quy và học máy.")
    st.markdown("""
### Quy trình xử lý
1. Đọc dữ liệu UCI Bike Sharing (Washington D.C., 2011–2012).
2. Mã hóa One-Hot, chuẩn hóa biến số.
3. Chia dữ liệu theo thời gian.
4. Huấn luyện và so sánh 4 mô hình; dùng XGBoost để dự báo.

### Công nghệ
Python, Pandas, scikit-learn, XGBoost, Streamlit.

*Ứng dụng mang tính minh họa, không phải dự báo cho hiện tại.*""")
else:
    model, scores, imp, compare = train(df)
    if page == "Đánh giá mô hình":
        st.title("Đánh giá mô hình")
        st.dataframe(scores.round(4), hide_index=True)
        st.subheader("Yếu tố đóng góp (mức tăng MAE)")
        st.bar_chart(imp, horizontal=True)
        st.subheader("Thực tế và dự đoán (XGBoost)")
        st.scatter_chart(compare, x="Thực tế", y="Dự đoán")
    elif page == "Dự báo một giờ":
        st.title("Dự báo lượt thuê trong một giờ")
        a, b = st.columns(2)
        year = a.selectbox("Năm (theo dữ liệu)", [2011, 2012], index=1)
        month = a.slider("Tháng", 1, 12, 9)
        season = a.selectbox("Mùa", [1, 2, 3, 4], index=2, format_func=lambda x: ["Đông", "Xuân", "Hè", "Thu"][x - 1])
        weekday = a.selectbox("Thứ", range(7), index=1, format_func=lambda x: ["Chủ nhật", "Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7"][x])
        hour = a.slider("Giờ", 0, 23, 17)
        holiday = a.checkbox("Ngày nghỉ lễ")
        weather = b.selectbox("Thời tiết", list(WEATHER), format_func=WEATHER.get)
        temp = b.slider("Nhiệt độ (°C)", -8, 39, 25)
        hum = b.slider("Độ ẩm (%)", 0, 100, 60)
        wind = b.slider("Tốc độ gió", 0, 57, 12)
        if st.button("Dự báo", type="primary"):
            row = dict(temp=(temp + 8) / 47, hum=hum / 100, windspeed=wind / 67, season=season, yr=year - 2011, mnth=month, hr=hour,
                       holiday=int(holiday), weekday=weekday, workingday=int(weekday not in (0, 6) and not holiday), weathersit=weather)
            y = max(0, float(model.predict(pd.DataFrame([row]))[0]))
            st.metric("Lượt thuê dự báo", f"{y:.0f} lượt/giờ")
            st.session_state.setdefault("history", []).append({"Giờ": hour, "Tháng": month, "Thời tiết": WEATHER[weather], "Nhiệt độ": temp, "Ngày lễ": holiday, "Dự báo": round(y)})
        if "history" in st.session_state:
            st.subheader("Lịch sử dự báo")
            st.dataframe(pd.DataFrame(st.session_state.history), hide_index=True)
    else:
        st.title("Dự báo hàng loạt")
        st.caption("CSV cần các cột giống hour.csv: " + ", ".join(NUM + CAT))
        file = st.file_uploader("Tệp cần dự báo", type="csv", key="batch")
        if file:
            data = pd.read_csv(file)
            missing = [c for c in NUM + CAT if c not in data.columns]
            if missing:
                st.error("Thiếu cột: " + ", ".join(missing))
            elif data[NUM + CAT].isna().any().any():
                st.error("Tệp có ô trống, hãy bổ sung trước khi dự báo.")
            else:
                data["du_bao"] = model.predict(data[NUM + CAT]).clip(0).round()
                st.dataframe(data)
                st.download_button("Tải kết quả", data.to_csv(index=False).encode("utf-8-sig"), "du_bao.csv")
