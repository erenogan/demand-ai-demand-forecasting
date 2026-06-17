# DemandAI // Smart Inventory and Demand Forecasting System

DemandAI is an end-to-end Data Science and SaaS application that analyzes 5 years of historical retail sales data (approximately 731K rows) to deliver pinpoint demand forecasting and optimize warehouse inventory management. 

This project covers the full lifecycle of a machine learning application: from data engineering and model training (XGBoost) to serialization and production deployment via a web dashboard (Streamlit).

---

## Tech Stack and Architecture

* **Data Manipulation and Analysis:** Pandas, NumPy
* **Machine Learning Algorithm:** XGBoost Regressor (Extreme Gradient Boosting)
* **Model Deployment and UI:** Streamlit
* **Model Serialization:** Pickle

---

## Advanced Feature Engineering

To capture non-linear trends and seasonal rhythms within the time series data, the following engineering steps were implemented:

* **Temporal Feature Extraction:** Extracted year, month, day, day of week, quarter, and weekend flags (is_weekend) directly from raw timestamps.
* **Cyclic Time Transformation:** Converted month and day-of-week variables using Sine and Cosine transformations to accurately teach the model temporal proximity (for example, ensuring December and January are treated as adjacent).
* **Lag and Rolling Features:** Injected historical memory into the model by calculating lags (sales_lag_7, sales_lag_364) and 7-day rolling statistics (Rolling Mean/Std) to capture recent momentum and annual seasonality.

---

## Solving the Live Prediction (Inference Pipeline) Dilemma

A common bottleneck in production machine learning occurs when a user selects a single future date on the UI, meaning real-time historical lag or EWMA features are unavailable. 

To prevent data shape mismatches (ValueError: feature_names mismatch), a custom Inference Pipeline was designed. It dynamically injects the historical training set's median statistics as reference points into the live payload. This ensures the model receives all 24 required features in the exact expected sequence, ensuring robust, error-free deployment.

---

## UI and Logistics Decision Engine

The web application is styled as a modern SaaS control panel. Users can easily select:
1. Target Store Number (1 - 10)
2. Product SKU (1 - 50)
3. Target Planning Date

**Safety Stock Integration:** Rather than just displaying raw predictions, the application embeds a business logic engine that applies a 20% Safety Stock buffer to the model's output. This provides logistics managers with an optimized, risk-averse stock volume recommendation for warehouse replenishment.

---

## Local Installation and Setup

Follow these steps to run the application locally:

1. Clone the repository:
```bash
   git clone [https://github.com/](https://github.com/)[your-username]/[your-repo-name].git
   cd [your-repo-name]