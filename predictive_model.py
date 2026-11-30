"""Predictive Analytics Using Historical Data: monthly sales forecasting.

Usage: python predictive_model.py [path/to/data.csv]
The CSV needs a `date` column (YYYY-MM-DD) and a `sales` column (one row per day),
covering at least 4 full years.
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"
H = 12  # months in each evaluation window and in the forecast


# ---------- 1. Clean and preprocess ----------
def load_and_clean(path):
    df = pd.read_csv(path)
    log = {"raw rows": len(df)}
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["sales"] = pd.to_numeric(df["sales"], errors="coerce")
    df = df.dropna(subset=["date"])
    n = len(df)
    df = df.drop_duplicates(subset="date")
    log["duplicate dates removed"] = n - len(df)
    s = df.set_index("date")["sales"].sort_index()
    log["missing values"] = int(s.isna().sum())
    log["negative values"] = int((s < 0).sum())
    s = s.mask(s < 0)
    full = pd.date_range(s.index.min(), s.index.max(), freq="D")
    log["missing days"] = len(full) - len(s)
    s = s.reindex(full)
    med = s.rolling(31, center=True, min_periods=7).median()
    outliers = (s > 2.5 * med) | (s < 0.3 * med)
    log["outliers"] = int(outliers.sum())
    s = s.mask(outliers).interpolate(method="time", limit_direction="both")
    # keep complete months only
    days = s.resample("MS").count()
    monthly = s.resample("MS").sum()[days == days.index.days_in_month]
    log["complete months"] = len(monthly)
    return s, monthly, log


# ---------- 2. Models (each returns an h-month forecast) ----------
def calendar_X(idx, start):
    t = (idx.year - start.year) * 12 + (idx.month - start.month)
    dummies = np.eye(12)[idx.month - 1][:, 1:]
    return np.column_stack([t, dummies])


def future_index(y, h):
    return pd.date_range(y.index[-1], periods=h + 1, freq="MS")[1:]


def seasonal_naive(y, h):
    return np.resize(y.values[-12:], h)


def linear_trend_season(y, h):
    # fitted on log sales so that seasonal effects scale with the trend
    m = LinearRegression().fit(calendar_X(y.index, y.index[0]), np.log(y))
    return np.exp(m.predict(calendar_X(future_index(y, h), y.index[0])))


def lag_model(estimator):
    """Autoregressive regression on year-over-year log growth, forecast recursively."""
    def forecast(y, h):
        g = np.log(y).diff(12).dropna().values
        X = np.array([g[i - 3:i] for i in range(3, len(g))])
        estimator.fit(X, g[3:])
        hist, values = list(g), list(y.values)
        for _ in range(h):
            nxt = estimator.predict([hist[-3:]])[0]
            hist.append(nxt)
            values.append(values[-12] * np.exp(nxt))
        return np.array(values[-h:])
    return forecast


MODELS = {
    "Seasonal naive (baseline)": seasonal_naive,
    "Linear regression (trend + month)": linear_trend_season,
    "Ridge autoregression (time series)": lag_model(Ridge(alpha=0.1)),
    "Random forest (lags)": lag_model(RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=0)),
}


def metrics(actual, pred):
    return {
        "MAE": mean_absolute_error(actual, pred),
        "RMSE": np.sqrt(mean_squared_error(actual, pred)),
        "MAPE_%": np.mean(np.abs((actual - pred) / actual)) * 100,
        "R2": r2_score(actual, pred),
    }


def main():
    OUT.mkdir(exist_ok=True)
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "sales_raw.csv"
    daily, y, log = load_and_clean(path)
    if len(y) < 48:
        sys.exit("Need at least 48 complete months of data.")
    daily.rename("sales").rename_axis("date").round(2).to_csv(OUT / "sales_cleaned_daily.csv")
    print("Cleaning summary:", log)

    # ---------- 3. Evaluate: choose on validation, report on untouched test ----------
    train_val, test = y[:-H], y[-H:]
    # rolling-origin validation: up to three separate years before the test year
    folds = [(train_val[:-k * H], train_val[len(train_val) - k * H:][:H])
             for k in (3, 2, 1) if len(train_val) - k * H >= 24]
    rows, preds, val_errors = [], {}, {}
    for name, f in MODELS.items():
        fold_preds = [f(tr, H) for tr, _ in folds]
        v = np.mean([metrics(va.values, p)["MAPE_%"] for (_, va), p in zip(folds, fold_preds)])
        val_errors[name] = [np.log(va.values / p) for (_, va), p in zip(folds, fold_preds)]
        preds[name] = f(train_val, H)
        rows.append({"model": name, "validation_MAPE_%": v, **metrics(test.values, preds[name])})
    table = pd.DataFrame(rows).set_index("model")
    best = table["validation_MAPE_%"].idxmin()
    table.round(3).to_csv(OUT / "model_comparison.csv")
    print(table.round(3).to_string())
    print("Selected model (lowest validation MAPE):", best)

    # ---------- 4. Forecast the next 12 months ----------
    idx = future_index(y, H)
    fc = MODELS[best](y, H)
    # approximate range from the errors on all held-out years
    errors = np.concatenate(val_errors[best] + [np.log(test.values / preds[best])])
    margin = 1.96 * np.sqrt(np.mean(errors ** 2))
    forecast = pd.DataFrame({"month": idx.strftime("%Y-%m"), "forecast": fc,
                             "lower": fc * np.exp(-margin), "upper": fc * np.exp(margin)})
    forecast.round(0).to_csv(OUT / "forecast_next_12_months.csv", index=False)
    print(forecast.round(0).to_string(index=False))
    growth = (fc.sum() / y[-H:].sum() - 1) * 100
    print(f"Forecast vs last 12 months: {growth:+.1f}%")

    # ---------- 5. Visualise ----------
    plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": .3,
                         "axes.spines.top": False, "axes.spines.right": False})

    def save(name):
        plt.tight_layout()
        plt.savefig(OUT / name)
        plt.close()

    plt.figure(figsize=(10, 4.5))
    plt.plot(y.index, y / 1e5, label="Monthly sales")
    plt.plot(y.index, y.rolling(12).mean() / 1e5, label="12-month average (trend)")
    plt.title("Historical sales trend"); plt.ylabel("Sales (lakh)"); plt.legend()
    save("1_trend.png")

    plt.figure(figsize=(10, 4))
    by_month = y.groupby(y.index.month).mean() / 1e5
    plt.bar(pd.date_range("2000-01-01", periods=12, freq="MS").strftime("%b"), by_month)
    plt.title("Seasonality: average sales by month"); plt.ylabel("Sales (lakh)")
    save("2_seasonality.png")

    plt.figure(figsize=(10, 4.5))
    plt.plot(test.index, test / 1e5, "ko-", lw=2.5, label="Actual")
    for name, p in preds.items():
        plt.plot(test.index, p / 1e5, "--", marker=".", label=name)
    plt.title("Test period: actual vs predicted"); plt.ylabel("Sales (lakh)"); plt.legend(fontsize=8)
    save("3_actual_vs_predicted.png")

    plt.figure(figsize=(10, 4.5))
    plt.plot(y.index, y / 1e5, label="History")
    plt.plot(idx, fc / 1e5, "o-", label="Forecast")
    plt.fill_between(idx, forecast["lower"] / 1e5, forecast["upper"] / 1e5, alpha=.25, color="C1",
                     label="Approximate 95% range")
    plt.title(f"Next 12 months: {best}"); plt.ylabel("Sales (lakh)"); plt.legend()
    save("4_forecast.png")


if __name__ == "__main__":
    main()
