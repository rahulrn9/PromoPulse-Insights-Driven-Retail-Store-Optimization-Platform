
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
from utils.preprocessing import load_and_merge_data, add_lag_features
from utils.eda import plot_sales_trend, plot_correlations, store_rank_table, holiday_uplift_plot
from utils.modeling import train_ml_model, evaluate_model, make_forecast
from utils.insights import promotion_effectiveness, anomaly_detection, optimization_recommendations

st.set_page_config(page_title="Integrated Retail Analytics", layout="wide")

st.title("🛍️ Integrated Retail Analytics for Store Optimization")

# Sidebar controls
with st.sidebar:
    st.header("⚙️ Controls")
    data_source = st.radio("Data Source", ["Use bundled data", "Upload my own"])
    st.markdown("---")
    model_type = st.selectbox("Model", ["LinearRegression", "RandomForest"])
    test_size = st.slider("Test size (for ML)", 0.1, 0.4, 0.2, 0.05)
    forecast_weeks = st.slider("Forecast horizon (weeks)", 4, 26, 12, 1)
    st.markdown("---")
    st.caption("Tip: Filter by store/department in EDA & Forecast tabs.")

# Data ingestion
if data_source == "Use bundled data":
    sales_path = "data/sales data-set.csv"
    feat_path  = "data/Features data set.csv"
else:
    up_sales = st.file_uploader("Upload sales data CSV", type=["csv"], key="sales")
    up_feat  = st.file_uploader("Upload features data CSV", type=["csv"], key="feat")
    if up_sales and up_feat:
        sales_path, feat_path = up_sales, up_feat
    else:
        st.info("Please upload both CSVs to proceed.")
        st.stop()

df = load_and_merge_data(sales_path, feat_path)
if df is None or df.empty:
    st.error("Loaded dataframe is empty. Please check your files.")
    st.stop()

# Persist base filters
stores = sorted(df["Store"].dropna().unique().tolist())
depts  = sorted(df["Dept"].dropna().unique().tolist()) if "Dept" in df.columns else []

tab_overview, tab_eda, tab_model, tab_forecast, tab_insights, tab_reports = st.tabs(
    ["📦 Overview", "🔍 EDA", "🤖 Modeling", "📈 Forecast", "🧠 Insights", "📝 Reports"]
)

with tab_overview:
    st.subheader("Data Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", f"{len(df):,}")
    col2.metric("Stores", f"{df['Store'].nunique():,}")
    col3.metric("Departments", f"{df['Dept'].nunique():,}")
    with st.expander("Preview merged data", expanded=False):
        st.dataframe(df.head(50))

with tab_eda:
    st.subheader("Exploratory Data Analysis")
    c1, c2 = st.columns(2)
    with c1:
        store_sel = st.selectbox("Store", options=["All"] + stores, index=0, key="eda_store")
        dept_sel = st.selectbox("Department", options=["All"] + depts, index=0, key="eda_dept")
        plot_df = df.copy()
        if store_sel != "All":
            plot_df = plot_df[plot_df["Store"] == store_sel]
        if dept_sel != "All":
            plot_df = plot_df[plot_df["Dept"] == dept_sel]
        st.plotly_chart(plot_sales_trend(plot_df), use_container_width=True)
    with c2:
        st.plotly_chart(plot_correlations(df), use_container_width=True)

    st.markdown("---")
    st.subheader("Store Benchmarking & Ranking")
    st.dataframe(store_rank_table(df))

    st.markdown("---")
    st.subheader("Holiday & Seasonal Insights")
    st.plotly_chart(holiday_uplift_plot(df), use_container_width=True)

with tab_model:
    st.subheader("Train / Evaluate ML Model (Weekly Sales)")
    target = "Weekly_Sales" if "Weekly_Sales" in df.columns else df.columns[-1]
    # Build supervised frame
    sup_df = add_lag_features(df, group_cols=["Store","Dept"], target_col=target, lags=[1,2,3,4,12,26])
    X_cols = [c for c in sup_df.columns if c not in ["Date", target]]
    model, X_test, y_test = train_ml_model(sup_df, X_cols, target, model_type=model_type, test_size=test_size, random_state=42)
    metrics = evaluate_model(model, X_test, y_test)
    st.json(metrics)

with tab_forecast:
    st.subheader("Forecasting")
    fcol1, fcol2 = st.columns(2)
    with fcol1:
        f_store = st.selectbox("Forecast Store", options=stores, key="f_store")
    with fcol2:
        f_dept = st.selectbox("Forecast Department", options=depts, key="f_dept")
    fc_fig, fc_df = make_forecast(df, model_type=model_type, store=f_store, dept=f_dept, horizon_weeks=forecast_weeks)
    st.plotly_chart(fc_fig, use_container_width=True)
    st.download_button("Download Forecast CSV", data=fc_df.to_csv(index=False), file_name=f"forecast_store{f_store}_dept{f_dept}.csv", mime="text/csv")

with tab_insights:
    st.subheader("Promotion Effectiveness")
    promo_fig, promo_tbl = promotion_effectiveness(df)
    st.plotly_chart(promo_fig, use_container_width=True)
    st.dataframe(promo_tbl)

    st.markdown("---")
    st.subheader("Anomaly Detection")
    ano_fig, ano_tbl = anomaly_detection(df)
    st.plotly_chart(ano_fig, use_container_width=True)
    st.dataframe(ano_tbl)

    st.markdown("---")
    st.subheader("Optimization Recommendations")
    recs = optimization_recommendations(df)
    for r in recs:
        st.success("• " + r)

with tab_reports:
    st.subheader("Export & Reporting")
    st.write("Download curated datasets for further analysis:")
    st.download_button("Download merged data (CSV)", data=df.to_csv(index=False), file_name="merged_data.csv", mime="text/csv")
    st.caption("Tip: Use the Insights tab to decide promotions/stock allocations.")
