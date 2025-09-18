
import pandas as pd
import numpy as np

def _read_csv(path_or_buffer):
    if isinstance(path_or_buffer, str):
        return pd.read_csv(path_or_buffer)
    # Streamlit UploadedFile-like object
    return pd.read_csv(path_or_buffer)

def load_and_merge_data(sales_path, feat_path):
    try:
        sales = _read_csv(sales_path)
        feats = _read_csv(feat_path)
    except Exception as e:
        print("Error reading files:", e)
        return None

    # Standardize column names
    for df in (sales, feats):
        df.columns = [c.strip().replace(" ", "_") for c in df.columns]

    # Common assumptions
    # Expected keys: Store, Dept, Date
    # Some datasets may not have Dept in features, so merge on available keys
    key_cols = [c for c in ["Store", "Dept", "Date"] if c in sales.columns and c in feats.columns]
    if "Date" in sales.columns:
        sales["Date"] = pd.to_datetime(sales["Date"], errors="coerce")
    if "Date" in feats.columns:
        feats["Date"] = pd.to_datetime(feats["Date"], errors="coerce")

    # Merge
    if len(key_cols) >= 2:
        df = pd.merge(sales, feats, on=key_cols, how="left")
    else:
        # Fallback: merge on Store & Date if Dept missing in features
        on = [c for c in ["Store","Date"] if c in sales.columns and c in feats.columns]
        df = pd.merge(sales, feats, on=on, how="left")

    # Basic cleaning
    if "IsHoliday" in df.columns:
        df["IsHoliday"] = df["IsHoliday"].astype(float).fillna(0.0)

    # Sort chronologically
    if "Date" in df.columns:
        df = df.sort_values(["Store","Dept","Date"]).reset_index(drop=True)

    # Fill numeric NaNs
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # Ensure target column presence
    if "Weekly_Sales" not in df.columns:
        # Try common target variants
        for alt in ["WeeklySales","Sales","Target"]:
            if alt in df.columns:
                df.rename(columns={alt: "Weekly_Sales"}, inplace=True)
                break

    return df

def add_lag_features(df, group_cols, target_col="Weekly_Sales", lags=[1,2,3,4,12,26]):
    df = df.copy()
    df = df.sort_values(group_cols + ["Date"]) if "Date" in df.columns else df
    for lag in lags:
        df[f"lag_{lag}"] = df.groupby(group_cols)[target_col].shift(lag)
    # Simple time features
    if "Date" in df.columns:
        df["Week"] = df["Date"].dt.isocalendar().week.astype(int)
        df["Month"] = df["Date"].dt.month.astype(int)
        df["Year"] = df["Date"].dt.year.astype(int)
    df = df.dropna().reset_index(drop=True)
    return df
