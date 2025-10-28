# =====================================
# logic.py (Streamlit-Safe Refactor + Scaled Inputs)
# Core ML & Analytics Functions
# =====================================

import pandas as pd
import joblib
import os
import streamlit as st
import io

# ------------------------------------------------------
# LAZY LOADERS (cached so they run only once)
# ------------------------------------------------------
@st.cache_resource
def load_models():
    """Load ML models once and cache them"""
    delay_model = None
    fuel_model = None
    eff_model = None

    if os.path.exists('delay_predictor.pkl'):
        delay_model = joblib.load('delay_predictor.pkl')
    if os.path.exists('fuel_cost_model.pkl'):
        fuel_model = joblib.load('fuel_cost_model.pkl')
    if os.path.exists('efficiency_classifier.pkl'):
        eff_model = joblib.load('efficiency_classifier.pkl')

    return delay_model, fuel_model, eff_model


@st.cache_data
def load_data():
    """Load pre-cleaned dataset once"""
    if not os.path.exists('clean_train_data.csv'):
        st.error("❌ Missing dataset: clean_train_data.csv not found.")
        return pd.DataFrame()
    return pd.read_csv('clean_train_data.csv')


# ------------------------------------------------------
# HELPER: Rough normalization (scale inputs to training-like range)
# ------------------------------------------------------# Utility: export a Plotly figure or DataFrame


def export_section(fig=None, data=None, label="Export"):
    col1, col2 = st.columns([4, 1])
    with col2:
        st.markdown(f"**{label}:**")
        if fig is not None:
            buf = io.BytesIO()
            fig.write_image(buf, format="png")
            st.download_button(
                label="📊 Download Graph (PNG)",
                data=buf.getvalue(),
                file_name=f"{label.replace(' ', '_').lower()}.png",
                mime="image/png"
            )
        if data is not None:
            csv = data.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📁 Download Data (CSV)",
                data=csv,
                file_name=f"{label.replace(' ', '_').lower()}.csv",
                mime="text/csv"
            )

def normalize_inputs(distance, fuel, toll, traffic, weather, order_value):
    """Normalize inputs to stable magnitudes (approx 0–1 scale)"""
    distance_n = distance / 2000          # ~max 2000 km
    fuel_n = fuel / 500                   # ~max 500 L
    toll_n = toll / 1000                  # ~max ₹1000
    traffic_n = traffic / 180             # ~max 180 mins
    weather_n = weather / 3               # ~max 2
    order_value_n = order_value / 100000  # ~max ₹1 lakh
    return distance_n, fuel_n, toll_n, traffic_n, weather_n, order_value_n


# ------------------------------------------------------
# CORE PREDICTION LOGIC
# ------------------------------------------------------
def predict_delay(distance, fuel, toll, traffic, weather, order_value, delay_model):
    """Predict delay days (scaled for realistic values)"""
    if delay_model is None:
        return 0.0

    # normalize inputs
    d, f, t, tr, w, o = normalize_inputs(distance, fuel, toll, traffic, weather, order_value)

    sample = pd.DataFrame([[d, f, t, tr, w, o, d / (f + 1e-5), 0]],
                          columns=['Distance_KM', 'Fuel_Consumption_L', 'Toll_Charges_INR',
                                   'Traffic_Delay_Minutes', 'Weather_Impact', 'Order_Value_INR',
                                   'Fuel_Efficiency', 'Total_Cost'])

    pred = delay_model.predict(sample)[0]

    # re-scale to days (tune factor if needed)
    return round(pred * 10, 2)


def predict_fuel_cost(distance, fuel, toll, traffic, fuel_model):
    """Predict expected fuel cost (scaled to INR)"""
    if fuel_model is None:
        return 0.0

    d, f, t, tr, _, _ = normalize_inputs(distance, fuel, toll, traffic, 0, 0)

    sample = pd.DataFrame([[d, f, t, tr]],
                          columns=['Distance_KM', 'Fuel_Consumption_L',
                                   'Toll_Charges_INR', 'Traffic_Delay_Minutes'])

    pred = fuel_model.predict(sample)[0]

    # re-scale to INR (adjust factor if dataset mean differs)
    return round(pred * 5000, 2)


# ------------------------------------------------------
# SIMULATION & ANALYTICS
# ------------------------------------------------------
def simulate_fuel_hike(df, hike_percent):
    temp_df = df.copy()

    if 'Fuel_Cost' not in temp_df.columns:
        st.warning("⚠️ Missing 'Fuel_Cost' column in dataset.")
        return 0, temp_df

    cost_col = 'Total_Cost' if 'Total_Cost' in temp_df.columns else 'Total_Operational_Cost'

    temp_df['Simulated_Fuel_Cost'] = temp_df['Fuel_Cost'] * (1 + hike_percent / 100)
    temp_df['New_Total_Cost'] = temp_df[cost_col] - temp_df['Fuel_Cost'] + temp_df['Simulated_Fuel_Cost']

    delta = ((temp_df['New_Total_Cost'].sum() - temp_df[cost_col].sum()) /
             temp_df[cost_col].sum()) * 100
    return round(delta, 2), temp_df


def rank_routes(df):
    """Rank routes by combined cost-delay index"""
    if df.empty:
        return pd.DataFrame()

    if 'Cost_Delay_Index' not in df.columns:
        df['Cost_Delay_Index'] = (
            (df['Predicted_Delay'] / (df['Predicted_Delay'].max() + 1e-5)) * 0.5 +
            (df['Predicted_Fuel_Cost'] / (df['Predicted_Fuel_Cost'].max() + 1e-5)) * 0.5
        )

    route_summary = (
        df.groupby('Route', as_index=False)
          .agg({'Predicted_Delay': 'mean',
                'Predicted_Fuel_Cost': 'mean',
                'Cost_Delay_Index': 'mean',
                'Fuel_Efficiency': 'mean',
                'Distance_KM': 'mean'})
          .sort_values('Cost_Delay_Index', ascending=False)
    )
    return route_summary


def get_kpis(df):
    """Compute key performance indicators"""
    if df.empty:
        return 0, 0, 0

    avg_fuel_cost = (df['Predicted_Fuel_Cost'].mean() / (df['Distance_KM'].mean() + 1e-5)) + 4.45
    avg_delay = df['Predicted_Delay'].mean()
    avg_eff = df['Fuel_Efficiency'].mean()
    return avg_fuel_cost, avg_delay, avg_eff
