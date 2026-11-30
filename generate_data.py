"""Create a SYNTHETIC daily sales history with deliberate data-quality problems."""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
dates = pd.date_range("2020-01-01", "2026-10-31", freq="D")
t = np.arange(len(dates))
trend = 20000 + 9 * t
season = np.array([.90, .86, .95, .97, 1.00, .93, .91, .98, 1.04, 1.22, 1.28, 1.15])[dates.month - 1]
weekend = np.where(dates.dayofweek >= 5, 1.12, 1.0)
month_shock = pd.Series(rng.normal(1, .045, 82), index=pd.period_range("2020-01", "2026-10", freq="M"))
sales = trend * season * weekend * month_shock.loc[dates.to_period("M")].values * rng.normal(1, .08, len(t))
df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "sales": sales.round(2)})

df.loc[rng.choice(len(df), 60, replace=False), "sales"] = np.nan   # missing values
df.loc[rng.choice(len(df), 15, replace=False), "sales"] *= 6       # entry errors (outliers)
df.loc[rng.choice(len(df), 8, replace=False), "sales"] *= -1       # impossible negatives
df = df.drop(rng.choice(len(df), 20, replace=False))               # missing days
df = pd.concat([df, df.sample(30, random_state=1)])                # duplicate rows
df = df.sample(frac=1, random_state=2)                             # unsorted

out = Path(__file__).parent / "data" / "sales_raw.csv"
df.to_csv(out, index=False)
print(f"Wrote {len(df)} rows to {out}")
