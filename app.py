import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from prophet import Prophet
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="Sales Demand Intelligence", layout="wide")
st.title("Enterprise Sales Forecasting & Demand Intelligence System")

# ==========================================
# DATA LOADING (Cached for performance)
# ==========================================
@st.cache_data
def load_data():
    df = pd.read_csv('train.csv')
    df['Order Date'] = pd.to_datetime(df['Order Date'], dayfirst=True, errors='coerce')
    df.dropna(subset=['Order Date', 'Sales'], inplace=True)
    df['Year'] = df['Order Date'].dt.year
    df['Month'] = df['Order Date'].dt.month
    return df

try:
    df = load_data()
except FileNotFoundError:
    st.error("Data file 'train.csv' not found. Please ensure the dataset is in the same directory as this script.")
    st.stop()

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================
st.sidebar.title("Navigation Menu")
page = st.sidebar.radio("Select a Dashboard Module:", [
    "1. Sales Overview Dashboard", 
    "2. Forecast Explorer", 
    "3. Anomaly Report", 
    "4. Product Demand Segments"
])

# ==========================================
# PAGE 1: SALES OVERVIEW
# ==========================================
if page == "1. Sales Overview Dashboard":
    st.header("Historical Sales Overview")
    
    st.subheader("Filter Data")
    col1, col2 = st.columns(2)
    with col1:
        regions = ['All'] + list(df['Region'].unique())
        selected_region = st.selectbox("Select Region", regions)
    with col2:
        categories = ['All'] + list(df['Category'].unique())
        selected_category = st.selectbox("Select Category", categories)
        
    filtered_df = df.copy()
    if selected_region != 'All':
        filtered_df = filtered_df[filtered_df['Region'] == selected_region]
    if selected_category != 'All':
        filtered_df = filtered_df[filtered_df['Category'] == selected_category]

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.write("**Total Sales by Year**")
        yearly_sales = filtered_df.groupby('Year')['Sales'].sum()
        st.bar_chart(yearly_sales)
        
    with chart_col2:
        st.write("**Monthly Sales Trend**")
        monthly_sales = filtered_df.set_index('Order Date').resample('MS')['Sales'].sum()
        st.line_chart(monthly_sales)

# ==========================================
# PAGE 2: FORECAST EXPLORER
# ==========================================
elif page == "2. Forecast Explorer":
    st.header("Demand Forecast Explorer")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        segment_type = st.selectbox("Select Segment Type", ["Category", "Region"])
    with col2:
        segment_value = st.selectbox(f"Select {segment_type}", df[segment_type].unique())
    with col3:
        horizon = st.slider("Forecast Horizon (Months)", min_value=1, max_value=3, value=3)

    st.write("---")
    
    segment_df = df[df[segment_type] == segment_value]
    ts_data = segment_df.set_index('Order Date').resample('MS')['Sales'].sum().reset_index()
    ts_data.columns = ['ds', 'y']
    
    if len(ts_data) > 12:
        train = ts_data.iloc[:-3]
        test = ts_data.iloc[-3:]
        
        eval_model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
        eval_model.fit(train)
        future_eval = eval_model.make_future_dataframe(periods=3, freq='MS')
        forecast_eval = eval_model.predict(future_eval)
        
        mae = mean_absolute_error(test['y'], forecast_eval['yhat'].iloc[-3:])
        rmse = np.sqrt(mean_squared_error(test['y'], forecast_eval['yhat'].iloc[-3:]))
        
        metric_col1, metric_col2 = st.columns(2)
        metric_col1.metric("Model MAE (Historical)", f"${mae:,.2f}")
        metric_col2.metric("Model RMSE (Historical)", f"${rmse:,.2f}")
        
        st.write(f"**Projected Forecast for {segment_value} ({horizon} Months Ahead)**")
        prod_model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
        prod_model.fit(ts_data)
        future_prod = prod_model.make_future_dataframe(periods=horizon, freq='MS')
        forecast_prod = prod_model.predict(future_prod)
        
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(ts_data['ds'], ts_data['y'], label='Actual Sales', color='#1f77b4', marker='o')
        ax.plot(forecast_prod['ds'].iloc[-horizon:], forecast_prod['yhat'].iloc[-horizon:], 
                label='Forecast', color='#ff7f0e', marker='s', linestyle='--')
        ax.fill_between(forecast_prod['ds'].iloc[-horizon:], 
                        forecast_prod['yhat_lower'].iloc[-horizon:], 
                        forecast_prod['yhat_upper'].iloc[-horizon:], 
                        color='#ff7f0e', alpha=0.2, label='Confidence Interval')
        ax.set_title(f"Sales Forecast for {segment_value}")
        ax.legend()
        st.pyplot(fig)
        
        st.dataframe(forecast_prod[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].iloc[-horizon:].rename(
            columns={'ds': 'Date', 'yhat': 'Forecast', 'yhat_lower': 'Lower Bound', 'yhat_upper': 'Upper Bound'}
        ).style.format({"Forecast": "${:,.2f}", "Lower Bound": "${:,.2f}", "Upper Bound": "${:,.2f}"}))
        
    else:
        st.warning("Not enough historical data to generate a reliable forecast for this segment.")

# ==========================================
# PAGE 3: ANOMALY REPORT
# ==========================================
elif page == "3. Anomaly Report":
    st.header("Sales Anomaly Detection (Weekly)")
    
    weekly_sales = df.set_index('Order Date').resample('W')['Sales'].sum().reset_index()
    weekly_sales.columns = ['Date', 'Sales']
    
    iso = IsolationForest(contamination=0.05, random_state=42)
    weekly_sales['Anomaly'] = iso.fit_predict(weekly_sales[['Sales']])
    
    anomalies = weekly_sales[weekly_sales['Anomaly'] == -1]
    normal = weekly_sales[weekly_sales['Anomaly'] == 1]
    
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(weekly_sales['Date'], weekly_sales['Sales'], color='gray', alpha=0.5, label='Sales Trend')
    ax.scatter(normal['Date'], normal['Sales'], color='blue', s=10, label='Normal Week')
    ax.scatter(anomalies['Date'], anomalies['Sales'], color='red', s=100, marker='x', label='Anomaly Detected')
    ax.set_title("Weekly Sales with Detected Anomalies")
    ax.legend()
    st.pyplot(fig)
    
    st.subheader("Log of Detected Anomalies")
    st.dataframe(anomalies[['Date', 'Sales']].sort_values(by='Date', ascending=False).style.format({'Sales': '${:,.2f}'}))

# ==========================================
# PAGE 4: PRODUCT DEMAND SEGMENTS
# ==========================================
elif page == "4. Product Demand Segments":
    st.header("Product Sub-Category Clustering")
    
    sub_cat = df.groupby('Sub-Category').agg(
        Volume=('Sales', 'sum'),
        Volatility=('Sales', 'std'),
        Avg_Order=('Sales', 'mean')
    ).fillna(0)
    
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(sub_cat)
    
    kmeans = KMeans(n_clusters=4, random_state=42, init='k-means++')
    sub_cat['Cluster'] = kmeans.fit_predict(scaled_data)
    
    pca = PCA(n_components=2)
    pca_data = pca.fit_transform(scaled_data)
    sub_cat['PCA1'] = pca_data[:, 0]
    sub_cat['PCA2'] = pca_data[:, 1]
    
    cluster_means = sub_cat.groupby('Cluster')['Volume'].mean().sort_values()
    labels = {
        cluster_means.index[0]: 'Low Volume, Stable',
        cluster_means.index[1]: 'Moderate Volume',
        cluster_means.index[2]: 'High Volatility/Growth',
        cluster_means.index[3]: 'High Volume, Core Engine'
    }
    sub_cat['Segment Label'] = sub_cat['Cluster'].map(labels)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(x='PCA1', y='PCA2', hue='Segment Label', data=sub_cat, palette='Set1', s=150, ax=ax)
    
    for idx, row in sub_cat.iterrows():
        ax.text(row['PCA1'] + 0.1, row['PCA2'], idx, fontsize=9, alpha=0.7)
        
    ax.set_title("2D Projection of Product Sub-Categories")
    st.pyplot(fig)
    
    st.subheader("Sub-Category to Segment Mapping")
    st.dataframe(sub_cat[['Segment Label', 'Volume', 'Volatility', 'Avg_Order']].sort_values(by='Volume', ascending=False).style.format({
        'Volume': '${:,.2f}',
        'Volatility': '${:,.2f}',
        'Avg_Order': '${:,.2f}'
    }))
