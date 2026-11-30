# Predictive Analytics Using Historical Data
Thiranex internship task: forecast monthly sales for the next 12 months.

**Data:** `data/sales_raw.csv` is synthetic sample data (Jan 2020 - Oct 2026) with deliberately added quality problems.

## Run
    pip install -r requirements.txt
    python generate_data.py
    python predictive_model.py              # or: python predictive_model.py your_data.csv

## Pipeline
1. Clean: duplicates, missing and negative values, missing days, outliers; aggregate to months.
2. Models: seasonal naive baseline, linear regression, ridge autoregression, random forest.
3. Select by average MAPE over three validation years; report on the last, untouched 12 months.
4. Forecast 12 months and plot. Results are in `outputs/`.
