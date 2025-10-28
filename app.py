# =====================================
# app.py - Predictive Delivery Optimizer (Dark Interactive Edition)
# =====================================

import streamlit as st
import pandas as pd
import plotly.express as px
from logic import (
    load_data,
    load_models,
    predict_delay,
    predict_fuel_cost,
    simulate_fuel_hike,
    get_kpis,
    rank_routes
)

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Predictive Delivery Optimizer 🚚",
    page_icon="📦",
    layout="wide",
)

# -------------------------------
# DARK MODE STYLING
# -------------------------------
st.markdown("""
    <style>
        .block-container {
            padding: 2.5rem 3rem;
            background-color: #0e1117;
            color: #e5e7eb;
        }
        h1, h2, h3, h4 {
            color: #e2e8f0;
            font-weight: 600;
        }
        .stMetric {
            background: rgba(28, 32, 38, 0.8);
            border-radius: 10px;
            padding: 15px;
            box-shadow: 0 0 10px rgba(80, 180, 255, 0.1);
        }
        section[data-testid="stSidebar"] {
            background-color: #111418 !important;
        }
        footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)
st.markdown("""
<div style='text-align:center; margin-top:-10px;'>
    <a href='https://github.com/supramm' target='_blank' style='text-decoration:none; margin-right:15px;'>
        <img src='https://cdn.jsdelivr.net/gh/devicons/devicon/icons/github/github-original.svg' width='28' style='vertical-align:middle; margin-right:5px;'/>
        <span style='color:#9ca3af; font-size:16px;'>GitHub</span>
    </a>
    <a href='https://www.linkedin.com/in/supram' target='_blank' style='text-decoration:none;'>
        <img src='https://cdn.jsdelivr.net/gh/devicons/devicon/icons/linkedin/linkedin-original.svg' width='28' style='vertical-align:middle; margin-right:5px;'/>
        <span style='color:#9ca3af; font-size:16px;'>LinkedIn</span>
    </a>
</div>
""", unsafe_allow_html=True)
# -------------------------------
# HEADER
# -------------------------------
st.markdown("<h1 style='text-align:center;'>📦 Predictive Delivery Optimizer</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#9ca3af;'>AI-driven logistics cost and delay analytics</p>", unsafe_allow_html=True)
st.markdown("---")

# -------------------------------
# LOAD DATA + MODELS
# -------------------------------
with st.spinner("Loading data and models..."):
    df = load_data()
    delay_model, fuel_model, eff_model = load_models()

if df.empty:
    st.error("🚨 No dataset found. Please ensure `clean_train_data.csv` exists.")
    st.stop()

# -------------------------------
# TAB SETUP
# -------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Dashboard",
    "🧭 Predict Delay",
    "⛽ Fuel Cost Simulator",
    "🚛 Route Optimization",
    "🏬 Warehouse Performance"
])

# -------------------------------
# TAB 1 — DASHBOARD
# -------------------------------
with tab1:
    st.header("📈 Key Performance Indicators")

    avg_fuel_cost, avg_delay, avg_eff = get_kpis(df)
    c1, c2, c3 = st.columns(3)
    c1.metric("⛽ Avg Fuel Cost per km", f"₹ {avg_fuel_cost:.2f}", "-10–15% Target")
    c2.metric("⏱️ Avg Delay per Order", f"{avg_delay:.2f} days", "-20% Target")
    c3.metric("⚡ Avg Efficiency Score", f"{avg_eff:.2f}", "↑ Higher is Better")

    st.markdown("---")

    # Cost vs Delay Visualization
    st.markdown("#### Predicted Fuel Cost vs Delivery Delay")
    fig = px.scatter(
        df,
        x="Predicted_Fuel_Cost",
        y="Predicted_Delay",
        color="Route" if "Route" in df.columns else None,
        color_discrete_sequence=px.colors.qualitative.Set3,
        template="plotly_dark",
        title="Fuel Cost vs Delivery Delay"
    )
    fig.update_layout(
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        font_color="#E5E7EB",
        height=480,
    )
    st.plotly_chart(fig, use_container_width=True)

# -------------------------------
# TAB 2 — PREDICT DELAY
# -------------------------------
with tab2:
    st.header("🧭 Predict Delivery Delay")
    st.caption("Enter route and cost parameters to predict expected delivery delay")

    c1, c2, c3 = st.columns(3)
    distance = c1.number_input("Distance (KM)", 0, 2000, 500)
    fuel = c2.number_input("Fuel Consumption (L)", 0.0, 500.0, 50.0)
    toll = c3.number_input("Toll Charges (INR)", 0, 1000, 200)

    c4, c5, c6 = st.columns(3)
    traffic = c4.slider("Traffic Delay (Minutes)", 0, 180, 20)
    weather = c5.selectbox("Weather Impact", ["None (0)", "Light Rain (1)", "Heavy Rain (2)"], index=0)
    order_value = c6.number_input("Order Value (INR)", 100, 100000, 5000)

    weather_val = int(weather.split("(")[-1].replace(")", ""))

    if st.button("🔮 Predict Delay", use_container_width=True):
        pred = predict_delay(distance, fuel, toll, traffic, weather_val, order_value, delay_model)
        st.success(f"Predicted Delivery Delay: {pred:.2f} days")

# -------------------------------
# TAB 3 — FUEL COST SIMULATOR
# -------------------------------
with tab3:
    st.header("⛽ Fuel Cost Impact Simulator")
    st.caption("Simulate 'what-if' scenarios such as a fuel price hike")

    hike = st.slider("Fuel Price Change (%)", -20, 50, 10)
    delta, sim_df = simulate_fuel_hike(df, hike)
    st.metric("💹 Average Cost Change per Order", f"{delta:.2f}%")

    st.markdown("#### Simulated Total Cost Distribution")
    fig = px.histogram(
        sim_df,
        x="New_Total_Cost",
        nbins=30,
        color_discrete_sequence=["#FFB84C"],
        template="plotly_dark",
        title=f"Simulated Total Costs After {hike}% Fuel Hike"
    )
    fig.update_layout(
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        font_color="#E5E7EB",
        height=460
    )
    st.plotly_chart(fig, use_container_width=True)

# -------------------------------
# TAB 4 — ROUTE OPTIMIZATION
# -------------------------------
with tab4:
    st.header("🚛 Route Optimization Insights")

    routes = rank_routes(df)
    st.dataframe(routes.head(10), use_container_width=True)

    st.markdown("#### Top 10 Routes by Cost-Delay Index")
    fig = px.bar(
        routes.head(10),
        x="Cost_Delay_Index",
        y="Route",
        orientation="h",
        color="Cost_Delay_Index",
        color_continuous_scale="tealrose",
        template="plotly_dark",
        title="Top 10 Routes by Combined Efficiency"
    )
    fig.update_layout(
        paper_bgcolor="#0e1117",
        plot_bgcolor="#0e1117",
        font_color="#E5E7EB",
        height=480
    )
    st.plotly_chart(fig, use_container_width=True)

# -------------------------------
# TAB 5 — WAREHOUSE PERFORMANCE
# -------------------------------
with tab5:
    st.header("🏬 Warehouse Performance Overview")

    if "Location" in df.columns:
        wh_summary = (
            df.groupby("Location")
              .agg({
                  "Current_Stock_Units": "mean",
                  "Reorder_Level": "mean",
                  "Predicted_Delay": "mean"
              })
              .reset_index()
        )
        wh_summary["Utilization (%)"] = (
            wh_summary["Current_Stock_Units"] / (wh_summary["Reorder_Level"] + 1e-5) * 100
        )

        st.dataframe(
            wh_summary.sort_values("Utilization (%)", ascending=False),
            use_container_width=True
        )

        fig = px.bar(
            wh_summary,
            x="Location",
            y="Utilization (%)",
            color="Utilization (%)",
            color_continuous_scale="Viridis",
            template="plotly_dark",
            title="Warehouse Utilization by Location"
        )
        fig.update_layout(
            paper_bgcolor="#0e1117",
            plot_bgcolor="#0e1117",
            font_color="#E5E7EB",
            height=460
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("ℹ️ Warehouse data not found in dataset.")

st.markdown("---")
st.caption("Built by Supram Kumar | AI-Driven Logistics Intelligence Platform 🚀")
