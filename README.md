# Enterprise Sales Forecasting & Demand Intelligence System

An end-to-end data science and supply chain intelligence platform designed to forecast retail product demand, detect sales anomalies, and segment products for optimized inventory management. This project was developed as part of a Data Science Internship to solve a real-world working capital and supply chain optimization problem.

###  Live Links
* **Interactive Dashboard:** [Insert your Streamlit Live Link here]
* **Jupyter Notebook (Colab):** [Insert your Google Colab Link here]
* **Executive Summary:** [Link to summary.pdf]

---

## Project Objectives
1. **Time-Series Forecasting:** Predict future product demand over a 3-month horizon to prevent overstocking and stockouts.
2. **Anomaly Detection:** Identify irregular sales spikes or drops using machine learning and statistical thresholds.
3. **Product Segmentation:** Group sub-categories by demand velocity and volatility to recommend specific stocking strategies.
4. **Deployment:** Build a functional, interactive web application for business managers to make weekly stocking decisions.

---

## System Architecture & Features

### 1. Predictive Forecasting Engine
* **Models Built:** SARIMA, Facebook Prophet, and XGBoost (via lag-feature engineering).
* **Winning Model:** **SARIMA** outperformed other architectures on this specific dataset, achieving a **MAPE of 20.53%** and an **RMSE of ~19,950** on the validation holdout set. 
* **Capabilities:** Forecasts overall revenue, regional segments, and specific category demand pipelines.

### 2. Anomaly Detection
* Implemented **Isolation Forest** (Machine Learning) and **Rolling Z-Score** (Statistical) algorithms to flag highly irregular weekly sales volumes.
* Successfully mapped historical seasonal spikes (e.g., Q4 holiday rushes) and localized supply chain disruptions.

### 3. Product Demand Clustering
* Aggregated product sub-categories based on Volume, Volatility, and Average Order Value.
* Deployed **K-Means Clustering** (optimized via the Elbow Method) to group products into 4 actionable supply chain segments.
* Visualized structural mapping using **Principal Component Analysis (PCA)** in 2D space.

### 4. Interactive Dashboard
* Built and deployed a multi-page **Streamlit** application containing:
  * High-level Executive Sales Overview.
  * Dynamic Forecast Explorer (with adjustable time horizons and dynamic Prophet rendering).
  * Weekly Anomaly Outlier Log.
  * Interactive Product Clustering Map.

---

## Tech Stack
* **Language:** Python 3.x
* **Data Processing:** Pandas, NumPy
* **Forecasting:** Statsmodels (SARIMA), Facebook Prophet, XGBoost
* **Machine Learning:** Scikit-Learn (Isolation Forest, K-Means, PCA, Metrics)
* **Visualization:** Matplotlib, Seaborn
* **Deployment:** Streamlit, Streamlit Community Cloud

---

## 📂 Repository Structure
```text
├── charts/                  # Visualizations generated during EDA and modeling
├── analysis.ipynb           # Comprehensive Jupyter Notebook with all tasks & code
├── app.py                   # Streamlit application source code
├── requirements.txt         # Project dependencies for cloud deployment
├── summary.pdf              # 2-page Executive Business Report
├── train.csv                # Superstore Sales Dataset (Input Data)
└── README.md                # Project documentation
