
# Integrated Retail Analytics for Store Optimization

An interactive Streamlit app to explore sales & feature data, build predictive models, forecast demand, and generate optimization insights.

## 🔧 Features
- **Data Overview**: Load merged sales + features, quick stats and preview.
- **EDA**: Trends, correlations, store benchmarking, holiday impact.
- **Modeling**: Train Linear Regression / Random Forest on lag features; RMSE/R²/MAPE metrics.
- **Forecasting**: Per Store/Dept recursive multi-week forecast with lag model; CSV export.
- **Insights**: Promotion effectiveness, anomaly detection, prescriptive recommendations.
- **Reports**: Download merged dataset.

## 📦 Project Structure
```
Integrated-Retail-Analytics/
│── app.py
│── data/
│   ├── sales data-set.csv
│   ├── Features data set.csv
│── models/
│── utils/
│   ├── preprocessing.py
│   ├── eda.py
│   ├── modeling.py
│   ├── insights.py
│── reports/
│── assets/
│── requirements.txt
│── README.md
```

## ▶️ Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Then open the URL shown in the terminal (usually http://localhost:8501).

## 📝 Notes
- The app assumes `Store`, `Dept`, `Date`, and `Weekly_Sales` columns exist. It attempts reasonable fallbacks for common variations.
- Forecasting uses a simple lag-based ML approach (Linear Regression or Random Forest). You can extend with ARIMA/Prophet/LSTM if needed.
- For custom datasets, use the sidebar uploaders.
