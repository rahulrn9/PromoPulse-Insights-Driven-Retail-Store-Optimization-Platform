PromoPulse – Insights-Driven Retail Store Optimization Platform

An interactive Streamlit platform for retail analytics that helps businesses optimize store performance using sales forecasting, promotion effectiveness analysis, anomaly detection, and actionable insights.

🚀 Features
📦 Data Overview

Upload or use bundled Sales & Features datasets

Quick stats: rows, stores, departments

Data preview

🔍 Exploratory Data Analysis (EDA)

Sales Trends over time

Correlation Heatmap for sales vs features (CPI, unemployment, promotions, etc.)

Store Benchmarking & Ranking (top vs underperforming stores)

Holiday & Seasonal Uplift Analysis

🤖 Predictive Modeling

Train Linear Regression / Random Forest on sales & feature data

Lag feature engineering (1, 2, 4, 12, 26 weeks)

Model performance metrics (RMSE, R², MAPE)

📈 Forecasting

Store & department-level demand forecasts

Recursive multi-week forecasting (default horizon = 12 weeks)

Interactive forecast charts & CSV export

🧠 Insights & Optimization

Promotion Effectiveness: ROI of markdowns & holiday campaigns

Anomaly Detection: sudden sales spikes/drops using Z-score method

Optimization Recommendations:

Stock up during high-lift holiday weeks

Focus promotions on underperforming stores

Introduce safety stock for volatile stores

📝 Reports

Download merged dataset as CSV

Export forecast results for further analysis

📂 Project Structure
PromoPulse-Insights-Driven-Retail-Store-Optimization-Platform/
│── app.py                  # Main Streamlit app
│── data/
│   ├── sales data-set.csv
│   ├── Features data set.csv
│── models/                 # (Optional) Saved models
│── utils/
│   ├── preprocessing.py    # Data cleaning & merging
│   ├── eda.py              # Visualization functions
│   ├── modeling.py         # ML models & forecasting
│   ├── insights.py         # Business insights
│── reports/                # Generated reports
│── assets/                 # Images, screenshots
│── requirements.txt        # Dependencies
│── README.md               # Project documentation

⚡ Tech Stack

Frontend: Streamlit

Data Analysis: Pandas, NumPy

Visualization: Plotly, Matplotlib, Seaborn

Machine Learning: scikit-learn (Regression, Random Forest)

Anomaly Detection: Z-Score method

Forecasting: Lag-feature recursive forecasting

▶️ Installation & Running

Clone the repo

git clone https://github.com/rahulrn9/PromoPulse-Insights-Driven-Retail-Store-Optimization-Platform.git
cd "PromoPulse Insights-Driven Retail Store Optimization Platform"


Create virtual environment (optional but recommended)

python -m venv venv
source venv/bin/activate   # (Linux/Mac)
venv\Scripts\activate      # (Windows)


Install dependencies

pip install -r requirements.txt


Run Streamlit app

streamlit run app.py


Open the app in your browser → http://localhost:8501

📊 Example Dashboards
Sales Trend	Correlation Heatmap	Forecasting	Promotion Uplift

	
	
	

(Add screenshots inside assets/ and update filenames accordingly)

🔮 Future Enhancements

Add Prophet / ARIMA / LSTM models for advanced forecasting

What-if simulator (sliders for CPI, promotions, unemployment)

Automated PDF report generation & email alerts

Integration with Google Sheets / Firebase for live sync

✨ Author

👤 Rahul Naduvinamani
