# 🚚 Predictive Delivery Optimizer  
### AI-Driven Logistics Cost & Delay Intelligence Platform  

[![Streamlit](https://img.shields.io/badge/Made%20with-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🧠 Overview  

**Predictive Delivery Optimizer** is an interactive Streamlit dashboard that leverages machine learning and analytics to **predict delivery delays**, **simulate cost changes**, and **optimize supply chain routes**.  
It helps logistics teams visualize, analyze, and enhance their operational efficiency by tracking cost, delay, and warehouse utilization metrics.

---

## 🚀 Features  

- 📊 **Dashboard Analytics:** Real-time KPIs for cost, delay, and efficiency  
- 🧭 **Predict Delivery Delay:** ML-based regression predictions for expected delays  
- ⛽ **Fuel Cost Simulator:** Simulate different fuel price hike scenarios  
- 🚛 **Route Optimization:** Ranking routes based on cost-delay tradeoffs  
- 🏬 **Warehouse Performance:** Identify underutilized or high-performing warehouses  
- 🌙 **Dark Mode UI:** Sleek, modern dashboard powered by Plotly visualizations  

---

## 🧩 Tech Stack  

- **Frontend:** Streamlit + Plotly  
- **Backend:** Python, Pandas, scikit-learn, Joblib  
- **Data:** Logistics datasets — Orders, Routes, Warehouse, Delivery, Cost  
- **Models:** Random Forest Regressor & Classifier (trained locally)  

---

## ⚙️ Installation & Setup  

1. Clone this repository:
   ```bash
   git clone https://github.com/supramm/predictive-delivery-optimizer.git
   cd predictive-delivery-optimizer
````

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the Streamlit dashboard:

   ```bash
   streamlit run app.py
   ```

---

## 🧮 Project Structure

```
📂 Predictive-Delivery-Optimizer
│
├── app.py                 # Streamlit dashboard (UI & visualization)
├── logic.py               # ML and analytics logic
├── prepare_data.py        # Data cleaning and feature engineering
├── clean_train_data.csv   # Processed dataset for model training
├── requirements.txt       # Python dependencies
└── README.md              # Documentation
```

---

## 📈 Key Performance Indicators

| KPI                    | Description                  | Target             |
| ---------------------- | ---------------------------- | ------------------ |
| ⛽ Avg Fuel Cost per km | Efficiency of route planning | ↓ 10–15%           |
| ⏱️ Avg Delay per Order | Delivery reliability         | ↓ 20%              |
| ⚡ Avg Efficiency Score | Route-level optimization     | ↑ Higher is better |

---

## 🧠 Core Concepts

### 1. Data Engineering

* Create derived metrics like:

  * `Delay_Days = Actual_Delivery_Days - Promised_Delivery_Days`
  * `Fuel_Efficiency = Distance_KM / Fuel_Consumption_L`
  * `Total_Operational_Cost = Sum(Fuel, Labor, Maintenance, etc.)`

### 2. Predictive Models

| Model                   | Goal                                 | Type                       |
| ----------------------- | ------------------------------------ | -------------------------- |
| 🧭 Delay Predictor      | Predict delivery delay (days)        | Regression (Random Forest) |
| ⛽ Fuel Cost Model       | Predict expected fuel cost           | Regression (Random Forest) |
| ⚡ Efficiency Classifier | Classify routes as Efficient / Risky | Classification             |

### 3. Optimization

* Combined `Cost_Delay_Index` for ranking routes
* Simulate “what-if” fuel price scenarios
* Generate route and warehouse recommendations

---

## 💻 Usage

* Adjust parameters like **fuel hike %**, **traffic delay**, or **order value** to simulate outcomes
* Use tabs to switch between:

  * Dashboard KPIs
  * Delay Prediction
  * Fuel Simulator
  * Route Optimization
  * Warehouse Analytics

---

## 👨‍💻 Author

**Supram Kumar**
📍 Manipal University Jaipur | AI & ML Specialization

🔗 [GitHub](https://github.com/supramm)
🔗 [LinkedIn](https://www.linkedin.com/in/supramm)

---

## 📜 License

This project is licensed under the **MIT License** — you are free to use, modify, and distribute it.

---

> 💡 *"Turning logistics chaos into predictive clarity with AI."*

