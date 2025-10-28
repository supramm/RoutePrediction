# =====================================
# prepare_data.py
# Data Preparation Pipeline for Predictive Delivery Optimizer
# =====================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ---------- STEP 1: Load CSVs ----------
orders = pd.read_csv('orders.csv')
delivery = pd.read_csv('delivery_performance.csv')
routes = pd.read_csv('routes_distance.csv')
costs = pd.read_csv('cost_breakdown.csv')
warehouse = pd.read_csv('warehouse_inventory.csv')

# ---------- STEP 2: Handle Missing Values ----------
orders.fillna({'Special_Handling': orders['Special_Handling'].mode()[0]}, inplace=True)
delivery.fillna({'Customer_Rating': delivery['Customer_Rating'].mean(),
                 'Quality_Issue': 'None'}, inplace=True)
routes.fillna({'Weather_Impact': routes['Weather_Impact'].mode()[0],
               'Traffic_Delay_Minutes': routes['Traffic_Delay_Minutes'].median()}, inplace=True)
costs.fillna(0, inplace=True)
warehouse.fillna({'Storage_Cost_per_Unit': warehouse['Storage_Cost_per_Unit'].mean()}, inplace=True)

# ---------- STEP 3: Handle Outliers (IQR method) ----------
def remove_outliers(df, cols):
    for col in cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        df = df[(df[col] >= lower) & (df[col] <= upper)]
    return df

delivery = remove_outliers(delivery, ['Promised_Delivery_Days', 'Actual_Delivery_Days'])
routes = remove_outliers(routes, ['Distance_KM', 'Fuel_Consumption_L', 'Toll_Charges_INR'])
costs = remove_outliers(costs, ['Fuel_Cost', 'Labor_Cost', 'Vehicle_Maintenance', 'Packaging_Cost'])

# ---------- STEP 4: Merge Datasets ----------
merged = (orders
          .merge(delivery, on='Order_ID', how='left')
          .merge(routes, on='Order_ID', how='left')
          .merge(costs, on='Order_ID', how='left')
          .merge(warehouse, on='Product_Category', how='left'))

print("Merged shape:", merged.shape)

# ---------- STEP 5: Feature Engineering ----------
merged['Delay_Days'] = merged['Actual_Delivery_Days'] - merged['Promised_Delivery_Days']
merged['Delayed'] = (merged['Delay_Days'] > 0).astype(int)

merged['Total_Operational_Cost'] = merged[['Fuel_Cost', 'Labor_Cost',
                                           'Vehicle_Maintenance', 'Insurance',
                                           'Packaging_Cost', 'Technology_Platform_Fee',
                                           'Other_Overhead']].sum(axis=1)

merged['Fuel_Efficiency'] = merged['Distance_KM'] / (merged['Fuel_Consumption_L'] + 1e-5)
merged['Cost_per_KM'] = merged['Total_Operational_Cost'] / (merged['Distance_KM'] + 1e-5)
merged['Cost_per_Day'] = merged['Total_Operational_Cost'] / (merged['Promised_Delivery_Days'] + 1e-5)

# Drop unneeded columns
merged.drop(columns=['Order_Date', 'Origin', 'Destination'], errors='ignore', inplace=True)

# ---------- STEP 6: Encode Categorical Columns ----------
cat_cols = merged.select_dtypes(include=['object']).columns
encoder = LabelEncoder()
for col in cat_cols:
    merged[col] = encoder.fit_transform(merged[col].astype(str))

# ---------- STEP 7: Normalize Numerical Columns ----------
scaler = StandardScaler()
num_cols = merged.select_dtypes(include=['int64', 'float64']).columns
merged[num_cols] = scaler.fit_transform(merged[num_cols])

# ---------- STEP 8: Final Dataset Check ----------
print("Final Columns:", merged.columns.tolist())
print("Any nulls remaining?:", merged.isnull().sum().sum())

# ---------- STEP 9: Save Train-Ready Dataset ----------
merged.to_csv('clean_train_data.csv', index=False)
print("✅ Clean dataset saved as clean_train_data.csv")
null_report = merged.isnull().sum()
print(null_report[null_report > 0].sort_values(ascending=False))
# =====================================
# HANDLE REMAINING NULL VALUES
# =====================================

# 1. Numeric columns — fill with median
num_cols = merged.select_dtypes(include=['int64', 'float64']).columns
merged[num_cols] = merged[num_cols].fillna(merged[num_cols].median())

# 2. Categorical columns — fill with mode
cat_cols = merged.select_dtypes(include=['object']).columns
for col in cat_cols:
    merged[col] = merged[col].fillna(merged[col].mode()[0])

# 3. Date columns — optional (convert to ordinal or drop)
if 'Last_Restocked_Date' in merged.columns:
    merged['Last_Restocked_Date'] = pd.to_datetime(merged['Last_Restocked_Date'], errors='coerce')
    merged['Last_Restocked_Date'] = merged['Last_Restocked_Date'].fillna(merged['Last_Restocked_Date'].median()).astype('int64') // 10**9  # seconds timestamp

print("✅ Nulls after final fill:", merged.isnull().sum().sum())
merged.to_csv('clean_train_data.csv', index=False)
