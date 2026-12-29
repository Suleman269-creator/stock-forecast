"""Step 4: walk forward week by week, score every method, write results to outputs/.

    python evaluate.py --period validation   # use this while changing things
    python evaluate.py --period test         # final exam: run once, at the end
"""
import argparse

import numpy as np
import pandas as pd

from features import feature_columns, load_weekly, make_features, pick_products
from model import baselines, lgbm_forecast, lgbm_quantile, ridge_forecast, rolling_quantile

PERIODS = {"validation": ("2011-06-20", "2011-09-05"), "test": ("2011-09-12", "2011-11-28")}

# ASSUMPTIONS, as a share of the selling price. The dataset has no cost data.
LOST_SALE = 0.40  # profit missed for each unit we ran out of
LEFTOVER = 0.20   # cost of each unsold unit (cash tied up, storage, markdown)
ORDER_Q = LOST_SALE / (LOST_SALE + LEFTOVER)  # best quantile to order = 0.67

MODELS = ["LightGBM", "Ridge regression"]


def wape(y, p):
    """Total absolute error / total units sold. 0.50 = off by 50 units per 100 sold."""
    return np.abs(y - p).sum() / y.sum()


def bias(y, p):
    """Negative = forecasts are too low overall."""
    return (p - y).sum() / y.sum()


def order_cost(y, order, price):
    short, extra = np.clip(y - order, 0, None), np.clip(order - y, 0, None)
    return ((short * LOST_SALE + extra * LEFTOVER) * price).sum()


def walk_forward(data, start, end):
    """For each week: train on everything earlier, predict that week, move on."""
    rows, importance = [], []
    for week in pd.date_range(start, end, freq="7D"):
        train, test = data[data["week"] < week], data[data["week"] == week].copy()
        for name, p in baselines(test).items():
            test[name] = p
        test["Ridge regression"] = ridge_forecast(train, test)
        test["LightGBM"], m = lgbm_forecast(train, test)
        test["order_model"] = lgbm_quantile(train, test, ORDER_Q)
        importance.append(m.booster_.feature_importance("gain"))
        rows.append(test)
    imp = pd.Series(np.mean(importance, axis=0), index=feature_columns(data))
    return pd.concat(rows), (imp / imp.sum()).sort_values(ascending=False)


def main(period):
    start, end = map(pd.Timestamp, PERIODS[period])
    weekly = load_weekly()
    data = make_features(weekly, pick_products(weekly, cutoff=start))
    pred, imp = walk_forward(data, start, end)
    pred = pred.merge(rolling_quantile(data, ORDER_Q).rename(columns={"order": "order_rule"}),
                      on=["week", "StockCode"], how="left")
    pred["order_rule"] = pred["order_rule"].fillna(pred["mean_4"])

    methods = list(baselines(pred)) + MODELS
    y = pred["units"]
    score = pd.DataFrame({
        "WAPE": {m: wape(y, pred[m]) for m in methods},
        "MAE": {m: (y - pred[m]).abs().mean() for m in methods},
        "Bias": {m: bias(y, pred[m]) for m in methods},
    }).sort_values("WAPE")

    orders = {"Order last week's sales": pred["lag_1"].fillna(pred["mean_4"]),
              "Order the 4-week average": pred["mean_4"],
              "Order from own 13-week history": pred["order_rule"],
              "Order from LightGBM": pred["order_model"]}
    cost = pd.DataFrame({
        "cost_gbp": {k: order_cost(y, o, pred["price_lag_1"]) for k, o in orders.items()},
        "demand_met": {k: np.minimum(y, o).sum() / y.sum() for k, o in orders.items()},
        "leftover_units": {k: np.clip(o - y, 0, None).sum() for k, o in orders.items()},
        "weeks_not_short": {k: (y <= o).mean() for k, o in orders.items()},
    }).sort_values("cost_gbp")

    by_week = pred.groupby("week").apply(
        lambda g: pd.Series({m: wape(g["units"], g[m]) for m in methods}), include_groups=False)

    pd.set_option("display.width", 160, "display.max_columns", 20)
    print(f"\n{period.upper()}: {pred['StockCode'].nunique()} products, {pred['week'].nunique()} weeks, "
          f"{len(pred):,} forecasts\n\n{score.round(3)}\n\n{cost.round(3)}\n")
    best_rule = score.drop(MODELS).index[0]
    wins = (by_week["LightGBM"] < by_week[best_rule]).sum()
    print(f"LightGBM beats '{best_rule}' in {wins} of {len(by_week)} weeks\n\nTop features\n{imp.head(8).round(3)}")

    score.to_csv(f"outputs/{period}_accuracy.csv", index_label="method")
    cost.to_csv(f"outputs/{period}_order_cost.csv", index_label="policy")
    by_week.to_csv(f"outputs/{period}_wape_by_week.csv")
    imp.rename("share_of_gain").to_csv(f"outputs/{period}_feature_importance.csv", index_label="feature")
    names = weekly.drop_duplicates("StockCode").set_index("StockCode")["product"]
    out = pred[["week", "StockCode", "units", "price_lag_1", *methods, "order_rule", "order_model"]].copy()
    out.insert(2, "product", out["StockCode"].map(names))
    num = out.select_dtypes("number").columns
    out[num] = out[num].round(2)
    out.to_csv(f"outputs/{period}_forecasts.csv", index=False)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--period", choices=PERIODS, default="validation")
    main(a.parse_args().period)
