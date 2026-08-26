import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Electricity Consumption Prediction",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# LOAD MODEL AND PREPROCESSOR
# ============================================================
import sklearn.compose._column_transformer as _ct

if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass

    _ct._RemainderColsList = _RemainderColsList
@st.cache_resource
def load_model():
    return joblib.load("xgboost_electricity_model.pkl")

@st.cache_resource
def load_preprocessor():
    return joblib.load("xgboost_preprocessor.pkl")

try:
    model = load_model()
    preprocessor = load_preprocessor()
except Exception as e:
    st.error("Unable to load the XGBoost model or preprocessor.")
    st.code(str(e))
    st.stop()

# ============================================================
# SESSION STATE
# ============================================================

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# ============================================================
# PROFESSIONAL UI
# ============================================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0b1220 0%, #111827 55%, #172554 100%);
    color: #f8fafc;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #020617 0%, #0f172a 100%);
    border-right: 1px solid rgba(255,255,255,0.08);
}

section[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

h1, h2, h3 {
    color: #f8fafc !important;
}

.dashboard-card {
    background: rgba(255,255,255,0.065);
    border: 1px solid rgba(255,255,255,0.10);
    border-radius: 18px;
    padding: 22px;
    min-height: 125px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.20);
    backdrop-filter: blur(10px);
}

.card-icon {
    font-size: 28px;
    margin-bottom: 8px;
}

.card-title {
    color: #94a3b8;
    font-size: 14px;
}

.card-value {
    color: #f8fafc;
    font-size: 27px;
    font-weight: 750;
    margin-top: 4px;
}

.prediction-box {
    background: linear-gradient(
        135deg,
        rgba(14,165,233,0.18),
        rgba(59,130,246,0.12)
    );
    border: 1px solid rgba(56,189,248,0.35);
    border-radius: 22px;
    padding: 30px;
    text-align: center;
    margin: 20px 0 25px 0;
}

.prediction-title {
    color: #94a3b8;
    font-size: 16px;
}

.prediction-value {
    color: #38bdf8;
    font-size: 44px;
    font-weight: 800;
    margin-top: 8px;
}

.info-card {
    background: rgba(255,255,255,0.045);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 16px;
    padding: 20px;
}

.stButton > button {
    width: 100%;
    border-radius: 12px;
    min-height: 45px;
    font-weight: 700;
}

[data-testid="stMetric"] {
    background: rgba(255,255,255,0.055);
    border: 1px solid rgba(255,255,255,0.08);
    padding: 15px;
    border-radius: 14px;
}

[data-testid="stDataFrame"] {
    border-radius: 14px;
    overflow: hidden;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding:8px 0 18px 0;">
        <div style="font-size:48px;">⚡</div>
        <h2 style="margin:0; color:#38bdf8;">Electricity AI</h2>
        <p style="color:#94a3b8; margin-top:5px;">
            Consumption Prediction
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "🤖 XGBoost Prediction",
            "📊 Analytics",
            "🔮 Forecast",
            "🧠 Model Insights",
            "🚨 Smart Alerts",
            "📋 Prediction History"
        ]
    )

    st.divider()
    st.caption("⚡ AI-powered electricity monitoring")

# ============================================================
# DASHBOARD
# ============================================================

if page == "🏠 Dashboard":

    st.title("⚡ Electricity Consumption Dashboard")
    st.markdown(
        "<p style='color:#94a3b8;font-size:17px;'>"
        "AI-powered electricity consumption monitoring and prediction."
        "</p>",
        unsafe_allow_html=True
    )

    st.divider()

    col1, col2, col3, col4 = st.columns(4)

    cards = [
        ("🤖", "Prediction Model", "XGBoost"),
        ("⚡", "Prediction", "Ready"),
        ("📊", "Analytics", "Active"),
        ("🚨", "Smart Alerts", "Active")
    ]

    for col, (icon, title, value) in zip(
        [col1, col2, col3, col4], cards
    ):
        with col:
            st.markdown(
                f"""
                <div class="dashboard-card">
                    <div class="card-icon">{icon}</div>
                    <div class="card-title">{title}</div>
                    <div class="card-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.divider()

    st.subheader("🚀 Quick Start")

    q1, q2 = st.columns(2)

    with q1:
        st.info(
            "Go to **XGBoost Prediction** to enter conditions "
            "and generate an electricity-consumption prediction."
        )

    with q2:
        st.info(
            "Use **Analytics**, **Forecast**, and **Prediction History** "
            "to understand your prediction results."
        )

    st.divider()

    st.subheader("💡 System Overview")

    o1, o2 = st.columns(2)

    with o1:
        st.markdown("""
        <div class="info-card">
            <h3>⚡ What this system does</h3>
            <p style="color:#cbd5e1;">
            The application uses an XGBoost regression model to estimate
            electricity consumption from environmental, occupancy,
            time and calendar-related inputs.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with o2:
        st.markdown("""
        <div class="info-card">
            <h3>📈 Available Features</h3>
            <p style="color:#cbd5e1;">
            Prediction • Analytics • Forecast • Model Insights •
            Smart Alerts • Prediction History
            </p>
        </div>
        """, unsafe_allow_html=True)

# ============================================================
# XGBOOST PREDICTION
# ============================================================

elif page == "🤖 XGBoost Prediction":

    st.title("🤖 XGBoost Electricity Prediction")
    st.write("Enter the required conditions to predict electricity consumption.")
    st.divider()

    st.subheader("📝 Input Details")

    col1, col2 = st.columns(2)

    with col1:
        temperature = st.number_input(
            "🌡️ Temperature (°C)",
            value=25.0
        )

        humidity = st.number_input(
            "💧 Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=60.0
        )

        occupancy = st.number_input(
            "🏠 Occupancy (%)",
            min_value=0.0,
            max_value=100.0,
            value=50.0
        )

        hour = st.number_input(
            "🕐 Hour",
            min_value=0,
            max_value=23,
            value=12
        )

        day = st.number_input(
            "📅 Day",
            min_value=1,
            max_value=31,
            value=1
        )

    with col2:
        month = st.number_input(
            "📆 Month",
            min_value=1,
            max_value=12,
            value=1
        )

        day_of_week = st.number_input(
            "Day of Week (0 = Monday, 6 = Sunday)",
            min_value=0,
            max_value=6,
            value=3
        )

        is_weekend = st.selectbox(
            "📅 Is Weekend?",
            ["No", "Yes"]
        )

        is_peak_hour = st.selectbox(
            "⏰ Is Peak Hour?",
            ["No", "Yes"]
        )

        season = st.selectbox(
            "🌤️ Season",
            ["Winter", "Spring", "Summer", "Autumn"]
        )

    weekend_value = 1 if is_weekend == "Yes" else 0
    peak_value = 1 if is_peak_hour == "Yes" else 0

    st.divider()

    if st.button(
        "⚡ Predict Electricity Consumption",
        use_container_width=True
    ):

        input_data = pd.DataFrame({
            "temperature_c": [temperature],
            "humidity_percent": [humidity],
            "occupancy_percent": [occupancy],
            "hour": [hour],
            "day": [day],
            "month": [month],
            "day_of_week": [day_of_week],
            "is_weekend": [weekend_value],
            "season": [season],
            "is_peak_hour": [peak_value]
        })

        try:
            processed_input = preprocessor.transform(input_data)
            prediction = model.predict(processed_input)[0]
            prediction = float(prediction)

            st.session_state.prediction_history.append({
                "Temperature": temperature,
                "Humidity": humidity,
                "Occupancy": occupancy,
                "Hour": hour,
                "Day": day,
                "Month": month,
                "Day of Week": day_of_week,
                "Weekend": is_weekend,
                "Peak Hour": is_peak_hour,
                "Season": season,
                "Prediction (kWh)": round(prediction, 2)
            })

            if prediction < 5:
                status = "🟢 Low Consumption"
                message = "The predicted consumption is relatively low."
            elif prediction < 8:
                status = "🟡 Moderate Consumption"
                message = "The predicted consumption is in a moderate range."
            else:
                status = "🔴 High Consumption"
                message = "The predicted consumption is relatively high."

            st.success("Prediction completed successfully!")

            st.markdown(
                f"""
                <div class="prediction-box">
                    <div class="prediction-title">
                        ⚡ Predicted Electricity Consumption
                    </div>
                    <div class="prediction-value">
                        {prediction:.2f} kWh
                    </div>
                    <div style="margin-top:12px;font-size:18px;color:#cbd5e1;">
                        {status}
                    </div>
                    <div style="margin-top:8px;color:#94a3b8;">
                        {message}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            chart_df = pd.DataFrame({
                "Category": ["Predicted Consumption"],
                "Consumption": [prediction]
            })

            fig = px.bar(
                chart_df,
                x="Category",
                y="Consumption",
                title="Current Predicted Consumption"
            )

            fig.update_layout(
                template="plotly_dark",
                height=350,
                xaxis_title="",
                yaxis_title="Consumption (kWh)",
                showlegend=False
            )

            st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error("Prediction could not be completed.")
            st.code(str(e))

# ============================================================
# ANALYTICS
# ============================================================

elif page == "📊 Analytics":

    st.title("📊 Prediction Analytics")
    st.write("Analyze your electricity-consumption predictions.")
    st.divider()

    if len(st.session_state.prediction_history) == 0:

        st.info("No prediction data available yet.")

        st.write(
            "Go to **🤖 XGBoost Prediction** and make a prediction "
            "to activate analytics."
        )

    else:

        history_df = pd.DataFrame(
            st.session_state.prediction_history
        )

        st.subheader("⚡ Consumption Overview")

        total_predictions = len(history_df)
        average_consumption = history_df["Prediction (kWh)"].mean()
        highest_consumption = history_df["Prediction (kWh)"].max()
        lowest_consumption = history_df["Prediction (kWh)"].min()

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.metric("Predictions", total_predictions)

        with c2:
            st.metric("Average", f"{average_consumption:.2f} kWh")

        with c3:
            st.metric("Highest", f"{highest_consumption:.2f} kWh")

        with c4:
            st.metric("Lowest", f"{lowest_consumption:.2f} kWh")

        st.divider()

        st.subheader("📈 Consumption Trend")

        trend_df = history_df.copy()
        trend_df["Prediction Number"] = range(
            1, len(trend_df) + 1
        )

        fig = px.line(
            trend_df,
            x="Prediction Number",
            y="Prediction (kWh)",
            markers=True,
            title="Prediction History Trend"
        )

        fig.update_layout(
            template="plotly_dark",
            height=400,
            xaxis_title="Prediction Number",
            yaxis_title="Consumption (kWh)"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        st.subheader("🔍 Latest Prediction")

        latest = history_df.iloc[-1]
        latest_consumption = float(
            latest["Prediction (kWh)"]
        )

        if latest_consumption < 5:
            status = "🟢 Low Consumption"
        elif latest_consumption < 8:
            status = "🟡 Moderate Consumption"
        else:
            status = "🔴 High Consumption"

        a1, a2 = st.columns(2)

        with a1:
            st.metric(
                "Predicted Consumption",
                f"{latest_consumption:.2f} kWh"
            )

        with a2:
            st.metric("Status", status)

        st.divider()

        st.subheader("📝 Latest Input Conditions")

        i1, i2, i3, i4 = st.columns(4)

        with i1:
            st.metric(
                "🌡️ Temperature",
                f"{latest['Temperature']} °C"
            )

        with i2:
            st.metric(
                "💧 Humidity",
                f"{latest['Humidity']} %"
            )

        with i3:
            st.metric(
                "🏠 Occupancy",
                f"{latest['Occupancy']} %"
            )

        with i4:
            st.metric(
                "🕐 Hour",
                int(latest["Hour"])
            )

        st.divider()

        st.subheader("📋 Recent Predictions")

        display_df = history_df[
            [
                "Temperature",
                "Humidity",
                "Occupancy",
                "Hour",
                "Weekend",
                "Peak Hour",
                "Season",
                "Prediction (kWh)"
            ]
        ]

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

# ============================================================
# FORECAST
# ============================================================

elif page == "🔮 Forecast":

    st.title("🔮 Electricity Forecast")
    st.write("Estimate electricity consumption for upcoming hours.")
    st.divider()

    st.subheader("⚙️ Forecast Settings")

    col1, col2 = st.columns(2)

    with col1:

        temperature = st.number_input(
            "🌡️ Temperature (°C)",
            value=25.0,
            key="forecast_temperature"
        )

        humidity = st.number_input(
            "💧 Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=60.0,
            key="forecast_humidity"
        )

        occupancy = st.number_input(
            "🏠 Occupancy (%)",
            min_value=0.0,
            max_value=100.0,
            value=50.0,
            key="forecast_occupancy"
        )

        starting_hour = st.slider(
            "🕐 Starting Hour",
            min_value=0,
            max_value=23,
            value=12
        )

    with col2:

        forecast_hours = st.slider(
            "⏱️ Hours to Forecast",
            min_value=1,
            max_value=12,
            value=6
        )

        day = st.number_input(
            "📅 Day of Month",
            min_value=1,
            max_value=31,
            value=15,
            key="forecast_day"
        )

        month = st.number_input(
            "📆 Month",
            min_value=1,
            max_value=12,
            value=6,
            key="forecast_month"
        )

        season = st.selectbox(
            "🌤️ Season",
            ["Winter", "Spring", "Summer", "Autumn"],
            key="forecast_season"
        )

    c1, c2 = st.columns(2)

    with c1:
        is_weekend = st.selectbox(
            "Weekend?",
            ["No", "Yes"],
            key="forecast_weekend"
        )

    with c2:
        is_peak_hour = st.selectbox(
            "Peak Hour?",
            ["No", "Yes"],
            key="forecast_peak"
        )

    weekend_value = 1 if is_weekend == "Yes" else 0
    peak_value = 1 if is_peak_hour == "Yes" else 0

    st.divider()

    if st.button(
        "🔮 Generate Forecast",
        use_container_width=True
    ):

        forecast_results = []

        for i in range(forecast_hours):

            future_hour = (starting_hour + i) % 24

            # Keep the same day-of-week behavior as the
            # original application.
            future_day_of_week = 0

            input_data = pd.DataFrame({
                "temperature_c": [temperature],
                "humidity_percent": [humidity],
                "occupancy_percent": [occupancy],
                "hour": [future_hour],
                "day": [day],
                "month": [month],
                "day_of_week": [future_day_of_week],
                "is_weekend": [weekend_value],
                "season": [season],
                "is_peak_hour": [peak_value]
            })

            try:
                processed_input = preprocessor.transform(
                    input_data
                )

                prediction = model.predict(
                    processed_input
                )[0]

                forecast_results.append({
                    "Hour": f"{future_hour:02d}:00",
                    "Predicted Consumption (kWh)": round(
                        float(prediction), 2
                    )
                })

            except Exception as e:
                st.error("Forecast could not be generated.")
                st.code(str(e))
                forecast_results = []
                break

        if forecast_results:

            forecast_df = pd.DataFrame(
                forecast_results
            )

            st.subheader("📊 Forecast Summary")

            average_forecast = forecast_df[
                "Predicted Consumption (kWh)"
            ].mean()

            highest_forecast = forecast_df[
                "Predicted Consumption (kWh)"
            ].max()

            lowest_forecast = forecast_df[
                "Predicted Consumption (kWh)"
            ].min()

            f1, f2, f3 = st.columns(3)

            with f1:
                st.metric(
                    "Average",
                    f"{average_forecast:.2f} kWh"
                )

            with f2:
                st.metric(
                    "Highest",
                    f"{highest_forecast:.2f} kWh"
                )

            with f3:
                st.metric(
                    "Lowest",
                    f"{lowest_forecast:.2f} kWh"
                )

            st.divider()

            st.subheader("📈 Forecast Trend")

            fig = px.line(
                forecast_df,
                x="Hour",
                y="Predicted Consumption (kWh)",
                markers=True,
                title="Upcoming Electricity Consumption"
            )

            fig.update_layout(
                template="plotly_dark",
                height=400,
                xaxis_title="Hour",
                yaxis_title="Consumption (kWh)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.subheader("📋 Future Consumption")

            st.dataframe(
                forecast_df,
                use_container_width=True,
                hide_index=True
            )

            st.subheader("💡 Forecast Analysis")

            if highest_forecast >= 8:
                st.warning(
                    "Some upcoming hours show relatively high "
                    "predicted electricity consumption."
                )
            elif average_forecast < 5:
                st.success(
                    "The forecast shows relatively low "
                    "electricity consumption."
                )
            else:
                st.info(
                    "The forecast shows moderate "
                    "electricity consumption."
                )

# ============================================================
# MODEL INSIGHTS
# ============================================================

elif page == "🧠 Model Insights":

    st.title("🧠 Model Insights")
    st.write(
        "Understand the XGBoost model and the features used "
        "for electricity-consumption prediction."
    )
    st.divider()

    st.subheader("🤖 Model Overview")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Model", "XGBoost")

    with c2:
        st.metric("Task", "Regression")

    with c3:
        st.metric(
            "Prediction",
            "Electricity Consumption"
        )

    st.divider()

    st.subheader("📊 Feature Importance")

    try:

        importance = model.feature_importances_

        feature_names = [
            "Temperature",
            "Humidity",
            "Occupancy",
            "Hour",
            "Day",
            "Month",
            "Day of Week",
            "Weekend",
            "Season",
            "Peak Hour"
        ]

        if len(importance) == len(feature_names):

            importance_df = pd.DataFrame({
                "Feature": feature_names,
                "Importance": importance
            }).sort_values(
                "Importance",
                ascending=False
            )

            fig = px.bar(
                importance_df,
                x="Importance",
                y="Feature",
                orientation="h",
                title="XGBoost Feature Importance"
            )

            fig.update_layout(
                template="plotly_dark",
                height=500,
                yaxis={"categoryorder": "total ascending"}
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.dataframe(
                importance_df,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.warning(
                "Feature importance is available, but the number "
                "of model features does not match the displayed names."
            )

    except Exception as e:
        st.warning(
            f"Unable to display feature importance: {e}"
        )

    st.divider()

    st.subheader("💡 How XGBoost Predicts")

    st.markdown("""
    <div class="info-card">
    <p style="color:#cbd5e1;">
    XGBoost is a machine-learning algorithm based on decision trees. It builds multiple trees sequentially, with each new tree helping improve the errors made by previous trees.
    </p>
    <p style="color:#cbd5e1;">
    In this application, the model uses conditions such as temperature, humidity, occupancy, time and calendar information to estimate electricity consumption.
    </p>
    </div>
    """, unsafe_allow_html=True)

# ============================================================
# SMART ALERTS
# ============================================================

elif page == "🚨 Smart Alerts":

    st.title("🚨 Smart Alerts")
    st.write(
        "Monitor predicted electricity consumption and identify "
        "high or unusual prediction levels."
    )
    st.divider()

    if len(st.session_state.prediction_history) == 0:

        st.info("No prediction data available yet.")

        st.write(
            "Go to **🤖 XGBoost Prediction** and make a prediction "
            "to activate smart alerts."
        )

    else:

        history_df = pd.DataFrame(
            st.session_state.prediction_history
        )

        latest = history_df.iloc[-1]

        latest_consumption = float(
            latest["Prediction (kWh)"]
        )
        HIGH_CONSUMPTION_THRESHOLD = 8.0 
        
        st.subheader("⚡ Current Consumption Status")

        if latest_consumption >= HIGH_CONSUMPTION_THRESHOLD:

            st.error(
                f"🔴 HIGH CONSUMPTION — "
                f"{latest_consumption:.2f} kWh"
            )

            st.write(
                "The latest prediction is above the high-consumption threshold."
            )

        elif latest_consumption >= 5:

            st.warning(
                f"🟡 MODERATE CONSUMPTION — "
                f"{latest_consumption:.2f} kWh"
            )

            st.write(
                "The latest prediction is within a moderate range."
            )

        else:

            st.success(
                f"🟢 LOW CONSUMPTION — "
                f"{latest_consumption:.2f} kWh"
            )

            st.write(
                "The latest prediction is relatively low."
            )

        st.divider()

        st.subheader("🚨 Alert Summary")

        high_count = len(
            history_df[
                history_df["Prediction (kWh)"] >= 8
            ]
        )

        moderate_count = len(
            history_df[
                (history_df["Prediction (kWh)"] >= 5)
                &
                (history_df["Prediction (kWh)"] < 8)
            ]
        )

        low_count = len(
            history_df[
                history_df["Prediction (kWh)"] < 5
            ]
        )

        a1, a2, a3 = st.columns(3)

        with a1:
            st.metric("🔴 High", high_count)

        with a2:
            st.metric("🟡 Moderate", moderate_count)

        with a3:
            st.metric("🟢 Low", low_count)

        st.divider()

        st.subheader("💡 Recommendation")

        if latest_consumption >= 8:

            st.warning(
                "Consider reducing unnecessary electricity usage "
                "during this period and monitor high-power appliances."
            )

        elif latest_consumption >= 5:

            st.info(
                "Electricity consumption is moderate. "
                "Continue monitoring usage during peak hours."
            )

        else:
             st.success(
                "Electricity consumption is currently low."
            )
        st.divider()

 
        tariff = st.number_input(
           "Enter electricity tariff (₹ per kWh)",
            min_value=0.0,
            value=7.0,
            step=0.5
            )

        estimated_bill = latest_consumption * tariff

        st.metric(
            "Estimated Electricity Bill",
            f"₹{estimated_bill:.2f}"
            )
        st.subheader("🌱 Energy-Saving Recommendations")

        if latest_consumption >= 8:
         st.warning(
          "⚡ High consumption detected. Reduce usage of heavy appliances "
          "and avoid unnecessary electricity use during peak hours."
          )
        elif latest_consumption >= 5:
          st.info(
           "💡 Consumption is moderate. Switch off unused appliances and "
           "use energy-efficient devices where possible."
          )
        else:
          st.success(
           "🌱 Great! Electricity consumption is low. Continue following "
           "energy-saving practices."
          )
    
        st.subheader("📥 Download Report")

        report_df = history_df.copy()

        report_csv = report_df.to_csv(index=False)

        st.download_button(
           label="📥 Download Electricity Report",
           data=report_csv,
           file_name="electricity_consumption_report.csv",
           mime="text/csv"
        )
        
#==============================================================
# PREDICTION HISTORY
# ============================================================

if page == "📋 Prediction History":
    st.title("📋 Prediction History")
    st.write("View your previous electricity-consumption predictions.")
    st.divider()

    if len(st.session_state.prediction_history) == 0:

        st.info("No prediction history available yet.")

        st.write(
            "Go to **🤖 XGBoost Prediction** and make a prediction "
            "to see it here."
        )

    else:

        history_df = pd.DataFrame(
            st.session_state.prediction_history
        )

        st.subheader("⚡ Consumption Overview")

        total_predictions = len(history_df)

        average_consumption = history_df[
            "Prediction (kWh)"
        ].mean()

        highest_consumption = history_df[
            "Prediction (kWh)"
        ].max()

        lowest_consumption = history_df[
            "Prediction (kWh)"
        ].min()

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.metric(
                "Predictions",
                total_predictions
            )

        with c2:
            st.metric(
                "Average",
                f"{average_consumption:.2f} kWh"
            )

        with c3:
            st.metric(
                "Highest",
                f"{highest_consumption:.2f} kWh"
            )

        with c4:
            st.metric(
                "Lowest",
                f"{lowest_consumption:.2f} kWh"
            )

        st.divider()

        st.subheader("📋 Recent Predictions")

        display_df = history_df[
            [
                "Temperature",
                "Humidity",
                "Occupancy",
                "Hour",
                "Weekend",
                "Peak Hour",
                "Season",
                "Prediction (kWh)"
            ]
        ]

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        if st.button(
            "🗑️ Clear Prediction History",
            use_container_width=True
        ):

            st.session_state.prediction_history = []

            st.success(
                "Prediction history cleared successfully."
            )

            st.rerun()
