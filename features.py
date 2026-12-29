"""Step 2: build features. Every feature for week t uses only weeks before t."""
import numpy as np
import pandas as pd

CLOSED = pd.to_datetime(["2009-12-28", "2010-12-27"])  # shop shut, no sales possible
LAGS = [1, 2, 3, 4, 8, 51, 52, 53]


def load_weekly(path="data/weekly_sales.csv.gz"):
    return pd.read_csv(path, dtype={"StockCode": str}, parse_dates=["week"])


def pick_products(weekly, cutoff, n=200, min_weeks=40):
    """Top sellers that sold in at least `min_weeks` of the 52 weeks BEFORE cutoff.

    Using the cutoff matters: picking winners with test-period sales would leak.
    """
    past = weekly[(weekly["week"] < cutoff) & (weekly["week"] >= cutoff - pd.Timedelta(weeks=52))]
    g = past.groupby("StockCode").agg(weeks=("week", "nunique"), orders=("orders", "sum"))
    return g[g["weeks"] >= min_weeks].nlargest(n, "orders").index


def make_features(weekly, products):
    """Return one row per product-week with target `units` and past-only features."""
    weeks = pd.date_range(weekly["week"].min(), weekly["week"].max(), freq="7D")

    def grid(col, data):
        return data.pivot(index="week", columns="StockCode", values=col).reindex(weeks)

    sub = weekly[weekly["StockCode"].isin(products)]
    units = grid("units", sub)
    first_sale = units.apply(pd.Series.first_valid_index)
    units = units.fillna(0)
    for code, start in first_sale.items():
        units.loc[units.index < start, code] = np.nan  # not launched yet
    units.loc[units.index.isin(CLOSED)] = np.nan
    price = grid("price", sub).ffill()
    orders = grid("orders", sub).fillna(0).where(units.notna())

    past = units.shift(1)  # everything below is built from this, never from `units`
    f = {f"lag_{k}": units.shift(k) for k in LAGS}
    for w in (4, 8, 13, 26):
        f[f"mean_{w}"] = past.rolling(w, min_periods=2).mean()
    f["median_8"] = past.rolling(8, min_periods=2).median()
    f["std_8"] = past.rolling(8, min_periods=2).std()
    f["zero_share_13"] = (past == 0).where(past.notna()).astype(float).rolling(13, min_periods=2).mean()
    f["last_year_mean"] = units.shift(51).rolling(3, min_periods=1).mean()
    f["orders_lag_1"] = orders.shift(1)
    f["orders_mean_4"] = orders.shift(1).rolling(4, min_periods=2).mean()
    f["price_lag_1"] = price.shift(1)
    f["price_change"] = price.shift(1) / price.shift(1).rolling(13, min_periods=2).mean()

    long = pd.concat({k: v.stack(future_stack=True) for k, v in f.items()}, axis=1)
    long["units"] = units.stack(future_stack=True)
    long.index.names = ["week", "StockCode"]
    long = long.reset_index()

    shop = weekly.groupby("week")["units"].sum().reindex(weeks)
    shop[shop.index.isin(CLOSED)] = np.nan
    trend = shop.shift(1).rolling(4, min_periods=2).mean() / shop.shift(1).rolling(13, min_periods=2).mean()
    long["shop_trend"] = long["week"].map(trend)
    long["week_of_year"] = long["week"].dt.isocalendar().week.astype(int)
    xmas = pd.to_datetime(long["week"].dt.year.astype(str) + "-12-25")
    long["weeks_to_xmas"] = (xmas - long["week"]).dt.days // 7
    return long.dropna(subset=["units", "mean_4"]).reset_index(drop=True)


def feature_columns(data):
    return [c for c in data.columns if c not in ("week", "StockCode", "units")]
