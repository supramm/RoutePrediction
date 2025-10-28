# =====================================
# app.py - Predictive Delivery Optimizer (Dark UI Edition)
# =====================================

import streamlit as st
import pandas as pd
import plotly.express as px
from logic import load_data, load_models, predict_delay, predict_fuel_cost, simulate_fuel_hike, get_kpis, rank_routes

# =========================
# PAGE CONFIGURATION
# =========================
st.set_page_config(
    page_title="Predictive Delivery Optimizer 🚚",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================
# DARK MODE STYLING
# =========================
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
        .metric-card {
            background-color: rgba(30, 35, 40, 0.85);
            border-radius: 12px;
            padding: 25px;
            text-align: center;
            box-shadow: 0 2px 8px rgba(0,0,0,0.4);
        }
        .stPlotlyChart {
            background-color: transparent !important;
        }
        .sidebar .sidebar-content {
            background-color: #111418 !important;
        }
        .css-1d391kg {
            background-color: #111418 !important;
        }
        footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# =========================
# HEADER
# =========================
st.markdown("<h1 style='text-align:center;'>📦 Predictive Delivery Optimizer</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center; color:#9ca3af;'>AI-driven logistics cost and delay analytics</p>", unsafe_allow_html=True)
st.markdown("---")

# =========================
# LOAD DATA + MODELS
# =========================
with st.spinner("Loading data and models..."):
    df = load_data()
    delay_model, fuel_model, eff_model = load_models()

if df.empty:
    st.error("🚨 No dataset found. Please ensure `clean_train_data.csv` exists.")
    st.stop()

# =========================
# SIDEBAR CONTROLS
# =========================
st.sidebar.header("⚙️ Simulation Controls")
st.sidebar.markdown("---")
hike = st.sidebar.slider("Fuel Price Hike (%)", 0, 100, 10, step=5)
show_risk = st.sidebar.toggle("Show Route Risk Levels", True)
st.sidebar.markdown("---")

# =========================
# KPI CARDS
# =========================
st.subheader("📊 Key Performance Indicators")
avg_fuel_cost, avg_delay, avg_eff = get_kpis(df)

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("⛽ Avg Fuel Cost per KM", f"{avg_fuel_cost:.3f}")
with col2:
    st.metric("⏱️ Avg Delivery Delay (Days)", f"{avg_delay:.2f}")
with col3:
    st.metric("⚡ Avg Route Efficiency", f"{avg_eff:.2f} km/L")

st.markdown("---")

# =========================
# RANKED ROUTES
# =========================
st.subheader("🚀 Top 10 Optimized Routes")
ranked = rank_routes(df)
if not ranked.empty:
    fig1 = px.bar(
        ranked.head(10),
        x='Route',
        y='Cost_Delay_Index',
        color='Risk_Level' if show_risk and 'Risk_Level' in ranked.columns else None,
        color_discrete_sequence=['#00FFFF', '#FF6B6B', '#F5B700'],
        title="Top Routes by Combined Cost-Delay Index"
    )
    fig1.update_layout(
        height=420,
        template="plotly_dark",
        paper_bgcolor='#0e1117',
        plot_bgcolor='#0e1117',
        font_color="#E5E7EB",
        margin=dict(l=20, r=20, t=60, b=20)
    )
    st.plotly_chart(fig1, use_container_width=True)
else:
    st.warning("⚠️ No ranked routes found in dataset.")

# =========================
# COST vs DELAY SCATTER
# =========================
st.subheader("📈 Cost vs Delay Relationship")
sample_df = df.sample(min(300, len(df)))
fig2 = px.scatter(
    sample_df,
    x='Predicted_Delay',
    y='Predicted_Fuel_Cost',
    color='Risk_Level' if show_risk and 'Risk_Level' in df.columns else None,
    size='Total_Cost' if 'Total_Cost' in df.columns else None,
    hover_data=['Route', 'Distance_KM'],
    color_discrete_sequence=['#00FFFF', '#FF6B6B', '#F5B700'],
    title="Predicted Delay vs Predicted Fuel Cost"
)
fig2.update_layout(
    height=460,
    template="plotly_dark",
    paper_bgcolor='#0e1117',
    plot_bgcolor='#0e1117',
    font_color="#E5E7EB"
)
st.plotly_chart(fig2, use_container_width=True)

# =========================
# FUEL COST SIMULATION
# =========================
st.subheader("⛽ Fuel Price Hike Simulator")
delta, sim_df = simulate_fuel_hike(df, hike)
col1, col2 = st.columns([1, 2])
with col1:
    st.metric("💹 Projected Total Cost Increase", f"{delta}%")
with col2:
    fig3 = px.bar(
        sim_df.head(15),
        x='Route',
        y='New_Total_Cost',
        color='Risk_Level' if show_risk and 'Risk_Level' in df.columns else None,
        color_discrete_sequence=['#00FFFF', '#FF6B6B', '#F5B700'],
        title=f"Projected Costs After {hike}% Fuel Hike"
    )
    fig3.update_layout(
        height=420,
        template="plotly_dark",
        paper_bgcolor='#0e1117',
        plot_bgcolor='#0e1117',
        font_color="#E5E7EB"
    )
    st.plotly_chart(fig3, use_container_width=True)

st.markdown("---")

# =========================
# WAREHOUSE UTILIZATION
# =========================
st.subheader("🏬 Warehouse Utilization Overview")
if 'Warehouse_ID' in df.columns:
    fig4 = px.box(
        df,
        x='Warehouse_ID',
        y='Current_Stock_Units',
        color='Product_Category' if 'Product_Category' in df.columns else None,
        color_discrete_sequence=['#00FFFF', '#F5B700', '#FF6B6B'],
        title="Stock Distribution Across Warehouses"
    )
    fig4.update_layout(
        height=420,
        template="plotly_dark",
        paper_bgcolor='#0e1117',
        plot_bgcolor='#0e1117',
        font_color="#E5E7EB"
    )
    st.plotly_chart(fig4, use_container_width=True)
else:
    st.info("ℹ️ No warehouse data available.")

# =========================
# FOOTER
# =========================
st.markdown("""
    <hr style='margin-top:40px; border-color:#1f2937;'>
    <p style='text-align:center; color:#9ca3af; font-size:0.9em'>
    Made with 💻 by <b>Supram Kumar</b> | Dark Mode Predictive Dashboard
    </p>
""", unsafe_allow_html=True)
