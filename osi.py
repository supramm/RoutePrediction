
# SETUP
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from textblob import TextBlob
import missingno as msno

pd.set_option('display.max_columns', None)
sns.set(style='whitegrid')

# LOAD CSVs
orders = pd.read_csv('/content/orders.csv')
delivery = pd.read_csv('/content/delivery_performance.csv')
routes = pd.read_csv('/content/routes_distance.csv')
vehicles = pd.read_csv('/content/vehicle_fleet.csv')
warehouse = pd.read_csv('/content/warehouse_inventory.csv')
feedback = pd.read_csv('/content/customer_feedback.csv')
costs = pd.read_csv('/content/cost_breakdown.csv')

# EDA - MISSING VALUES OVERVIEW (ALL CSVs)
for name, df in [('orders',orders),('delivery',delivery),('routes',routes),
                 ('vehicles',vehicles),('warehouse',warehouse),
                 ('feedback',feedback),('costs',costs)]:
    print(f"\n---- {name} ----")
    print(df.shape)
    print(df.isnull().sum().sort_values(ascending=False).head(10))

# EDA - BASIC TYPE FIXES & DATETIME PARSING
for df in [orders, delivery, routes, vehicles, warehouse, feedback, costs]:
    for col in df.columns:
        if 'date' in col.lower() or 'time' in col.lower():
            try:
                df[col] = pd.to_datetime(df[col])
            except:
                pass

# EDA - OUTLIER DETECTION (IQR METHOD) FOR NUMERIC COLUMNS (PER CSV)
def iqr_outlier_summary(df):
    num = df.select_dtypes(include=[np.number])
    summary = {}
    for c in num.columns:
        q1 = num[c].quantile(0.25)
        q3 = num[c].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5*iqr
        upper = q3 + 1.5*iqr
        summary[c] = ((num[c] < lower) | (num[c] > upper)).sum()
    return pd.Series(summary).sort_values(ascending=False)

for name, df in [('orders',orders),('delivery',delivery),('routes',routes),
                 ('vehicles',vehicles),('warehouse',warehouse),
                 ('feedback',feedback),('costs',costs)]:
    print(f"\n---- {name} outliers ----")
    print(iqr_outlier_summary(df).head(10))

# EDA - OPTION: FLAG OUTLIERS (IQR) IN MAIN MERGED DF LATER
def flag_iqr_outliers(df, cols):
    flags = pd.DataFrame(index=df.index)
    for c in cols:
        q1 = df[c].quantile(0.25)
        q3 = df[c].quantile(0.75)
        iqr = q3-q1
        lower = q1 - 1.5*iqr
        upper = q3 + 1.5*iqr
        flags[c+'_outlier'] = ((df[c] < lower) | (df[c] > upper)).astype(int)
    return flags

# CHECK COLUMN NAMES OF ALL DATASETS
for name, df in [('orders', orders), ('delivery', delivery), ('routes', routes),
                 ('vehicles', vehicles), ('warehouse', warehouse),
                 ('feedback', feedback), ('costs', costs)]:
    print(f"\n{name.upper()} columns:\n{list(df.columns)}")

# =====================================
# CLEANING: HANDLE MISSING VALUES
# =====================================

# Fill missing Weather_Impact with mode
routes['Weather_Impact'] = routes['Weather_Impact'].fillna(routes['Weather_Impact'].mode()[0])

# Fill missing Special_Handling with mode
orders['Special_Handling'] = orders['Special_Handling'].fillna(orders['Special_Handling'].mode()[0])

# Verify
print("Missing after fill:")
print("Weather_Impact:", routes['Weather_Impact'].isnull().sum())
print("Special_Handling:", orders['Special_Handling'].isnull().sum())

# =====================================
# CLEANING: HANDLE OUTLIERS
# =====================================

# Promised_Delivery_Days (numeric)
q1 = delivery['Promised_Delivery_Days'].quantile(0.25)
q3 = delivery['Promised_Delivery_Days'].quantile(0.75)
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr
delivery = delivery[(delivery['Promised_Delivery_Days'] >= lower) & (delivery['Promised_Delivery_Days'] <= upper)]
print("Delivery shape after removing promised delivery outliers:", delivery.shape)

# Order_Value_INR (cap extreme values instead of removing)
q1 = orders['Order_Value_INR'].quantile(0.25)
q3 = orders['Order_Value_INR'].quantile(0.75)
iqr = q3 - q1
lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr
orders['Order_Value_INR'] = np.where(orders['Order_Value_INR'] > upper, upper,
                              np.where(orders['Order_Value_INR'] < lower, lower, orders['Order_Value_INR']))

print("Order_Value_INR outliers capped successfully")

# =====================================
# VERIFY CLEANING STATUS
# =====================================

print("\n--- Remaining Missing Values ---")
print("Orders:", orders.isnull().sum().sum())
print("Delivery:", delivery.isnull().sum().sum())
print("Routes:", routes.isnull().sum().sum())

print("\n--- Sample Statistics After Cleaning ---")
print(delivery['Promised_Delivery_Days'].describe())
print(orders['Order_Value_INR'].describe())
print(routes['Weather_Impact'].describe())

# =====================================
# MERGING: BUILD MASTER DATAFRAME
# =====================================

# Step 1: Orders + Delivery
merged = pd.merge(orders, delivery, on='Order_ID', how='left')

# Step 2: Add Routes
merged = pd.merge(merged, routes, on='Order_ID', how='left')

# Step 3: Add Costs
merged = pd.merge(merged, costs, on='Order_ID', how='left')

# Step 4: Add Feedback
merged = pd.merge(merged, feedback, on='Order_ID', how='left', suffixes=('', '_fb'))

# Step 5: Add Warehouse info — match by Product_Category
merged = pd.merge(merged, warehouse, on='Product_Category', how='left', suffixes=('', '_wh'))


print("✅ Merge complete. Shape:", merged.shape)
print("Columns:", list(merged.columns)[:20])

# =====================================
# FEATURE DERIVATION FOR ANALYSIS
# =====================================

# Delay-related
merged['Delay_Days'] = merged['Actual_Delivery_Days'] - merged['Promised_Delivery_Days']
merged['Delayed'] = (merged['Delay_Days'] > 0).astype(int)

# Cost aggregation
merged['Total_Operational_Cost'] = merged[['Fuel_Cost', 'Labor_Cost', 'Vehicle_Maintenance',
                                           'Insurance', 'Packaging_Cost',
                                           'Technology_Platform_Fee', 'Other_Overhead']].sum(axis=1)

# Derived ratios
merged['Cost_per_KM'] = merged['Fuel_Cost'] / merged['Distance_KM']
merged['Cost_per_OrderValue'] = merged['Total_Operational_Cost'] / merged['Order_Value_INR']
merged['Fuel_Efficiency_Est'] = merged['Distance_KM'] / merged['Fuel_Consumption_L']

# Sentiment analysis
merged['Sentiment'] = merged['Feedback_Text'].fillna('').apply(lambda x: TextBlob(str(x)).sentiment.polarity)

print(merged[['Order_ID', 'Delayed', 'Delay_Days', 'Total_Operational_Cost',
              'Cost_per_KM', 'Cost_per_OrderValue', 'Sentiment']].head())

# =====================================
# RELATIONSHIP ANALYSIS – 1: DELIVERY INSIGHTS
# =====================================

# Delay by Priority and Product Type
delay_priority = merged.groupby('Priority')['Delayed'].mean().sort_values(ascending=False)
delay_product = merged.groupby('Product_Category')['Delayed'].mean().sort_values(ascending=False)

print("\nAverage Delay Rate by Priority:\n", delay_priority)
print("\nAverage Delay Rate by Product Category:\n", delay_product)

sns.barplot(x=delay_priority.index, y=delay_priority.values)
plt.title("Delay Rate by Priority")
plt.show()

sns.barplot(y=delay_product.index, x=delay_product.values)
plt.title("Delay Rate by Product Category")
plt.show()

# =====================================
# RELATIONSHIP ANALYSIS – 2: COST VS DELIVERY PERFORMANCE
# =====================================

sns.boxplot(x='Delayed', y='Total_Operational_Cost', data=merged)
plt.title("Cost Distribution for Delayed vs On-Time Deliveries")
plt.show()

corr_cost_delay = merged[['Delay_Days', 'Total_Operational_Cost', 'Distance_KM', 'Fuel_Consumption_L']].corr()
print("\nCorrelation between delay & cost-related metrics:\n", corr_cost_delay)

# =====================================
# RELATIONSHIP ANALYSIS – 3: WEATHER & TRAFFIC IMPACT
# =====================================

impact_weather = merged.groupby('Weather_Impact')['Delay_Days'].mean().sort_values(ascending=False)
impact_traffic = merged.groupby('Traffic_Delay_Minutes')['Delay_Days'].mean().sort_values(ascending=False).head(10)

print("\nAverage Delay by Weather Impact:\n", impact_weather)
sns.barplot(y=impact_weather.index, x=impact_weather.values)
plt.title("Average Delay by Weather Condition")
plt.show()

# =====================================
# RELATIONSHIP ANALYSIS – 4: CUSTOMER FEEDBACK LINKED TO OPERATIONS
# =====================================

# Rating vs Delay → use violin plot for distribution clarity
sns.violinplot(x='Delayed', y='Rating', data=merged, inner='box', palette='coolwarm')
plt.title("Customer Ratings vs Delivery Status")
plt.show()

# Sentiment vs Delay → use swarm plot for spread visualization
sns.swarmplot(x='Delayed', y='Sentiment', data=merged, size=4, alpha=0.6)
plt.title("Sentiment Polarity Spread vs Delivery Status")
plt.show()

# Cost vs Sentiment correlation → use regplot for trend clarity
sns.regplot(x='Total_Operational_Cost', y='Sentiment', data=merged, scatter_kws={'alpha':0.5}, line_kws={'color':'red'})
plt.title("Operational Cost vs Customer Sentiment (Trend)")
plt.show()

corr_sent = merged[['Total_Operational_Cost', 'Delay_Days', 'Sentiment', 'Rating']].corr()
print("\nCorrelation of Operational Metrics vs Feedback Sentiment:\n", corr_sent)

# =====================================
# RELATIONSHIP ANALYSIS – 5: WAREHOUSE & COST CONTRIBUTION
# =====================================

# Replace scatter with heatmap to show cross-impact
warehouse_matrix = merged.groupby('Location').agg({
    'Delayed': 'mean',
    'Storage_Cost_per_Unit': 'mean',
    'Total_Operational_Cost': 'mean'
}).sort_values('Total_Operational_Cost', ascending=False)

sns.heatmap(warehouse_matrix, cmap='YlGnBu', annot=True, fmt=".2f")
plt.title("Warehouse Performance and Cost Heatmap")
plt.ylabel("Warehouse Location")
plt.show()

# =====================================
# RELATIONSHIP ANALYSIS – 6: CORE INSIGHT VISUALS (REVISED)
# =====================================

# Combine top relationships into visuals for summary insight

fig, axes = plt.subplots(1, 3, figsize=(18,5))

# 1️⃣ Priority vs Delay Rate — horizontal bar
merged.groupby('Priority')['Delayed'].mean().sort_values().plot.barh(ax=axes[0], color='teal')
axes[0].set_title('Delay Rate by Priority')
axes[0].set_xlabel('Average Delay Rate')

# 2️⃣ Weather vs Delay — donut chart (pie)
weather_data = merged.groupby('Weather_Impact')['Delayed'].mean().sort_values(ascending=False)
axes[1].pie(weather_data, labels=weather_data.index, autopct='%1.1f%%', startangle=120, wedgeprops={'width':0.4})
axes[1].set_title('Weather Conditions Delay Share')

# 3️⃣ Traffic vs Delay — line chart for trend
traffic_bins = pd.cut(merged['Traffic_Delay_Minutes'], bins=6)
traffic_delay = merged.groupby(traffic_bins)['Delayed'].mean()
axes[2].plot(traffic_delay.index.astype(str), traffic_delay.values, marker='o', color='crimson')
axes[2].set_title('Traffic Delay vs Late Delivery Trend')
axes[2].set_ylabel('Delay Rate')
axes[2].set_xlabel('Traffic Delay Interval')

plt.tight_layout()
plt.show()

# =====================================
# EXPORT CLEAN MERGED SNAPSHOT
# =====================================

merged.to_csv('/content/merged_logistics_master.csv', index=False)
print("✅ Clean master dataset saved as merged_logistics_master.csv")

# Sum share of each cost component
cost_breakdown = df[['Fuel_Cost','Labor_Cost','Vehicle_Maintenance','Insurance',
                     'Packaging_Cost','Technology_Platform_Fee','Other_Overhead']].mean().sort_values(ascending=False)

plt.figure(figsize=(8,5))
sns.barplot(x=cost_breakdown.values, y=cost_breakdown.index, palette='flare')
plt.title("Average Cost Breakdown per Order")
plt.xlabel("Average Cost (INR)")
plt.show()

delivery['Delay_Days'] = delivery['Actual_Delivery_Days'] - delivery['Promised_Delivery_Days']
delivery['Delayed'] = (delivery['Delay_Days'] > 0).astype(int)

perf_summary = delivery.groupby('Carrier')[['Delay_Days','Delayed','Delivery_Cost_INR','Customer_Rating']].mean()
perf_summary.sort_values('Delay_Days', ascending=False).head(10)

# Relationship between distance, traffic delay, and fuel consumption
sns.scatterplot(data=routes, x='Distance_KM', y='Fuel_Consumption_L', hue='Traffic_Delay_Minutes', palette='coolwarm')
plt.title("Route Distance vs Fuel Use (Traffic Impact)")
plt.show()

corr_route = routes[['Distance_KM','Fuel_Consumption_L','Toll_Charges_INR','Traffic_Delay_Minutes']].corr()
sns.heatmap(corr_route, annot=True, cmap='viridis')
plt.title("Route Metrics Correlation")
plt.show()

# Cost + Delay + Rating correlation
cd = pd.merge(costs, delivery[['Order_ID','Delay_Days']], on='Order_ID', how='left')
cdf = pd.merge(cd, feedback[['Order_ID','Rating']], on='Order_ID', how='left')

cdf['Threat_Score'] = (
    cdf['Fuel_Cost'].rank(pct=True)*0.4 +
    cdf['Delay_Days'].rank(pct=True)*0.4 -
    cdf['Rating'].rank(pct=True)*0.2
)

top_threats = cdf.sort_values('Threat_Score', ascending=False).head(10)
top_threats[['Order_ID','Fuel_Cost','Delay_Days','Rating','Threat_Score']]