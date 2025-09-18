
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import plotly.express as px

def _get_model(model_type: str):
    if model_type == "RandomForest":
        return RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    return LinearRegression()

def train_ml_model(df, feature_cols, target_col, model_type="LinearRegression", test_size=0.2, random_state=42):
    X = df[feature_cols].select_dtypes(include=[np.number]).fillna(0.0)
    y = df[target_col].astype(float)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, shuffle=True, random_state=random_state)
    model = _get_model(model_type)
    model.fit(X_train, y_train)
    return model, X_test, y_test

def evaluate_model(model, X_test, y_test):
    preds = model.predict(X_test)
    rmse = mean_squared_error(y_test, preds, squared=False)
    r2 = r2_score(y_test, preds)
    try:
        mape = mean_absolute_percentage_error(y_test, preds)
    except Exception:
        mape = None
    return {"RMSE": float(rmse), "R2": float(r2), "MAPE": float(mape) if mape is not None else None}

def make_forecast(df, model_type="LinearRegression", store=None, dept=None, horizon_weeks=12):
    # Build a simple lag-feature model per (store, dept). Use last N rows to forecast next horizon with recursion.
    data = df.copy()
    data = data[(data["Store"] == store) & (data["Dept"] == dept)].sort_values("Date")
    if data.empty:
        return px.scatter(title="No data for selected store/department"), pd.DataFrame()

    # Create lag features
    data = data.copy()
    for lag in [1,2,3,4,12,26]:
        data[f"lag_{lag}"] = data["Weekly_Sales"].shift(lag)
    data = data.dropna().reset_index(drop=True)

    feats = [c for c in data.columns if c.startswith("lag_")] + [c for c in ["Week","Month","Year","IsHoliday"] if c in data.columns]
    if "Date" in data.columns:
        data["Week"] = data["Date"].dt.isocalendar().week.astype(int)
        data["Month"] = data["Date"].dt.month.astype(int)
        data["Year"] = data["Date"].dt.year.astype(int)

    # Train on all available
    X = data[feats].fillna(0.0)
    y = data["Weekly_Sales"].values
    model = _get_model(model_type)
    model.fit(X, y)

    # Recursive forecasting
    last_rows = data.iloc[-26:].copy()  # keep lags buffer
    hist_dates = data["Date"].tolist()
    last_date = max(hist_dates)
    freq = pd.infer_freq(pd.Series(hist_dates)) or "W"
    fc_dates = pd.date_range(start=last_date, periods=horizon_weeks+1, freq=freq)[1:]

    forecasts = []
    # Initialize lag queue from last known values
    history = list(last_rows["Weekly_Sales"].tolist())
    for dt in fc_dates:
        # Build feature vector from latest history
        lag_values = {}
        for i, lag in enumerate([1,2,3,4,12,26], start=1):
            if len(history) >= lag:
                lag_values[f"lag_{lag}"] = history[-lag]
            else:
                lag_values[f"lag_{lag}"] = history[-1] if history else 0.0
        feat_row = {**lag_values}
        feat_row["Week"] = int(pd.Timestamp(dt).isocalendar().week)
        feat_row["Month"] = int(pd.Timestamp(dt).month)
        feat_row["Year"] = int(pd.Timestamp(dt).year)
        if "IsHoliday" in data.columns:
            feat_row["IsHoliday"] = 1.0 if feat_row["Week"] in [52,1] else 0.0
        X_new = pd.DataFrame([feat_row])[feats].fillna(0.0)
        y_hat = model.predict(X_new)[0]
        forecasts.append({"Date": dt, "Forecast": y_hat})
        history.append(y_hat)

    fc_df = pd.DataFrame(forecasts)
    actual = data[["Date","Weekly_Sales"]].rename(columns={"Weekly_Sales":"Actual"})
    plot_df = pd.concat([actual, fc_df], ignore_index=True, sort=False)

    fig = px.line(plot_df, x="Date", y=["Actual","Forecast"], title=f"Forecast for Store {store} Dept {dept}")
    fig.update_layout(margin=dict(l=10,r=10,b=10,t=30), legend_title_text="Series")
    return fig, fc_df
