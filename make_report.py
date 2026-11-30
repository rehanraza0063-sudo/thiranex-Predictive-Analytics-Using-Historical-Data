import pandas as pd
from docx import Document
from docx.shared import Inches
t = pd.read_csv("outputs/model_comparison.csv")
f = pd.read_csv("outputs/forecast_next_12_months.csv")
d = Document()
d.add_heading("Predictive Analytics Using Historical Data", 0)
d.add_paragraph("Rehan Raza Shaikh | Thiranex Internship, Task 3")
def section(title, *paras):
    d.add_heading(title, 1)
    for p in paras: d.add_paragraph(p)
def table(head, rows):
    tb = d.add_table(rows=1, cols=len(head)); tb.style = "Light Grid Accent 1"
    for c, h in zip(tb.rows[0].cells, head): c.text = h
    for r in rows:
        for c, v in zip(tb.add_row().cells, r): c.text = v
def pic(n): d.add_picture(f"outputs/{n}", width=Inches(6))
section("1. Objective", "Build a predictive model that forecasts monthly sales for the next 12 months from historical data.")
section("2. Dataset", "A synthetic (simulated) daily sales dataset covering January 2020 to October 2026, with data-quality problems added on purpose. The figures do not describe any real business.")
section("3. Cleaning and preprocessing", "From 2,506 raw rows: removed 30 duplicate dates; handled 60 missing values, 8 negative values, 20 missing days and 15 outliers. Bad or missing values were filled by time interpolation, then daily sales were summed into 82 complete months.")
section("4. Trend and seasonality", "Sales rise steadily over the period. October and November are the strongest months on average and February is the weakest.")
pic("1_trend.png"); pic("2_seasonality.png")
section("5. Models and evaluation", "Four approaches were compared. The model was chosen by average MAPE over three separate validation years, then scored on the final 12 months, which were not used for selection. Each 12-month prediction used only data from before that period.")
table(["Model", "Validation MAPE %", "Test MAE", "Test RMSE", "Test MAPE %", "Test R²"],
      [[r.iloc[0], f"{r.iloc[1]:.2f}", f"{r.MAE:,.0f}", f"{r.RMSE:,.0f}", f"{r['MAPE_%']:.2f}", f"{r.R2:.2f}"] for _, r in t.iterrows()])
pic("3_actual_vs_predicted.png")
section("6. Result", "The random forest on lagged year-over-year growth was selected. Its test MAPE was 4.63% against 8.03% for the seasonal naive baseline, with R² of 0.76. The gap to ridge regression is small, so the two should be treated as close.")
section("7. Forecast", "Total forecast sales for November 2026 to October 2027 are 11.7% above the previous 12 months.")
pic("4_forecast.png")
table(["Month", "Forecast", "Lower", "Upper"], [[r.month, f"{r.forecast:,.0f}", f"{r.lower:,.0f}", f"{r.upper:,.0f}"] for r in f.itertuples()])
section("8. Insights", "Build up stock and staff before the October to December peak.", "Plan promotions for January and February, when demand is lowest.", "Retrain the model each month as new actual sales arrive.")
section("9. Limitations", "The data is simulated. The model uses past sales only, not price, promotions or holidays. Monthly history is short for machine learning, and the 95% range is approximate.")
d.save("Predictive_Analytics_Report.docx")
