
import pandas as pd
import numpy as np
import plotly.express as px

def plot_sales_trend(df):
    if "Date" not in df.columns or "Weekly_Sales" not in df.columns:
        return px.scatter(title="Weekly_Sales or Date missing")
    sdf = df.groupby("Date", as_index=False)["Weekly_Sales"].sum()
    fig = px.line(sdf, x="Date", y="Weekly_Sales", title="Sales Trend Over Time")
    fig.update_layout(margin=dict(l=10,r=10,b=10,t=30))
    return fig

def plot_correlations(df):
    num = df.select_dtypes(include=[np.number]).copy()
    if num.shape[1] == 0:
        return px.imshow([[0]], title="No numeric columns to correlate")
    corr = num.corr(numeric_only=True)
    fig = px.imshow(corr, title="Correlation Heatmap", aspect="auto", color_continuous_scale="RdBu_r", origin="lower")
    fig.update_layout(margin=dict(l=10,r=10,b=10,t=30))
    return fig

def store_rank_table(df):
    tbl = (df.groupby("Store")["Weekly_Sales"].agg(["mean","sum","std"]).rename(columns={"mean":"Avg_Weekly","sum":"Total","std":"Volatility"}))
    tbl = tbl.sort_values("Avg_Weekly", ascending=False).reset_index()
    return tbl

def holiday_uplift_plot(df):
    if "IsHoliday" not in df.columns:
        return px.scatter(title="IsHoliday column not available")
    agg = df.groupby("IsHoliday", as_index=False)["Weekly_Sales"].mean()
    agg["HolidayFlag"] = agg["IsHoliday"].map({0.0:"Non-Holiday",1.0:"Holiday"})
    fig = px.bar(agg, x="HolidayFlag", y="Weekly_Sales", title="Holiday vs Non-Holiday Average Sales")
    fig.update_layout(margin=dict(l=10,r=10,b=10,t=30))
    return fig
