
import pandas as pd
import numpy as np
import plotly.express as px

def promotion_effectiveness(df):
    # If a promotion proxy exists (e.g., MarkDown or IsHoliday), compute uplift
    cols = [c for c in df.columns if c.lower().startswith("markdown")]
    promo_col = cols[0] if cols else ("IsHoliday" if "IsHoliday" in df.columns else None)
    if promo_col is None:
        return px.scatter(title="No promotion/holiday columns found"), pd.DataFrame()

    g = df.copy()
    g[promo_col] = g[promo_col].astype(float)
    agg = g.groupby(promo_col, as_index=False)["Weekly_Sales"].mean()
    agg.columns = ["PromoFlag", "Avg_Sales"]
    if set(agg["PromoFlag"].unique()) == {0.0, 1.0}:
        uplift = (agg.loc[agg["PromoFlag"]==1.0, "Avg_Sales"].values[0] - agg.loc[agg["PromoFlag"]==0.0, "Avg_Sales"].values[0]) / max(1e-9, agg.loc[agg["PromoFlag"]==0.0, "Avg_Sales"].values[0]) * 100.0
    else:
        uplift = np.nan
    fig = px.bar(agg, x="PromoFlag", y="Avg_Sales", title=f"Promotion/Holiday Effectiveness ({promo_col})")
    tbl = agg.copy()
    tbl["Uplift_%"] = round(uplift, 2) if not np.isnan(uplift) else None
    return fig, tbl

def anomaly_detection(df):
    # Z-score-based anomaly detection per Store/Dept
    d = df.copy()
    if "Date" not in d.columns or "Weekly_Sales" not in d.columns:
        return px.scatter(title="Required columns missing"), pd.DataFrame()
    d = d.sort_values(["Store","Dept","Date"]).reset_index(drop=True)
    def zscore(x):
        mu, sd = x.mean(), x.std(ddof=0)
        return (x - mu) / (sd if sd != 0 else 1.0)
    d["z"] = d.groupby(["Store","Dept"])['Weekly_Sales'].transform(zscore)
    anom = d[abs(d["z"]) >= 3.0][["Date","Store","Dept","Weekly_Sales","z"]].copy()
    fig = px.scatter(d, x="Date", y="Weekly_Sales", color=abs(d["z"])>=3.0, title="Anomaly Detection (Z>=3)")
    fig.update_layout(margin=dict(l=10,r=10,b=10,t=30))
    return fig, anom.sort_values("Date")

def optimization_recommendations(df):
    recs = []
    # Example rules
    # 1) If holiday uplift > 10%, recommend stocking up during holidays
    if "IsHoliday" in df.columns:
        hol = df.groupby("IsHoliday")["Weekly_Sales"].mean()
        if 0.0 in hol and 1.0 in hol:
            baseline = hol.loc[0.0]
            uplift = (hol.loc[1.0] - baseline) / max(1e-9, baseline) * 100.0
            if uplift > 10:
                recs.append(f"Increase inventory by ~{int(uplift)}% during holiday weeks in top-performing stores.")
    # 2) Identify underperforming stores (lowest quartile)
    store_avg = df.groupby("Store")["Weekly_Sales"].mean()
    threshold = store_avg.quantile(0.25)
    under = store_avg[store_avg <= threshold].index.tolist()
    if under:
        recs.append(f"Focus promotions on underperforming stores: {under[:10]}{'...' if len(under)>10 else ''}.")
    # 3) Volatility management
    vol = df.groupby("Store")["Weekly_Sales"].std().sort_values(ascending=False)
    if not vol.empty:
        recs.append(f"Introduce safety stock for most volatile stores: {vol.index[:5].tolist()}.")
    return recs
