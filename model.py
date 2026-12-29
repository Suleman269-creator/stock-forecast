"""Step 3: the models and the simple rules they have to beat."""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from features import feature_columns

PARAMS = dict(
    n_estimators=300, learning_rate=0.04, num_leaves=15, min_child_samples=40,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.7, random_state=0, verbose=-1,
)


def to_log(y):
    """Sales are very skewed (a few huge weeks), so we train on log(1 + units)."""
    return np.log1p(y)


def from_log(p):
    return np.clip(np.expm1(p), 0, None)


def lgbm_forecast(train, test):
    """Point forecast. L1 loss = minimise absolute error, which is what WAPE measures."""
    X = feature_columns(train)
    m = lgb.LGBMRegressor(objective="l1", **PARAMS).fit(train[X], to_log(train["units"]))
    return from_log(m.predict(test[X])), m


def lgbm_quantile(train, test, q):
    """Order quantity: a level that demand should stay under in a share `q` of cases."""
    X = feature_columns(train)
    m = lgb.LGBMRegressor(objective="quantile", alpha=q, **PARAMS)
    return from_log(m.fit(train[X], to_log(train["units"])).predict(test[X]))


def ridge_forecast(train, test):
    X = feature_columns(train)
    m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge())
    return from_log(m.fit(to_log(train[X]), to_log(train["units"])).predict(to_log(test[X])))


def baselines(test):
    """Rules a shop owner could do in Excel."""
    return {
        "Same as last week": test["lag_1"].fillna(test["mean_4"]),
        "Average of last 4 weeks": test["mean_4"],
        "Median of last 8 weeks": test["median_8"],
        "Same week last year": test["lag_52"].fillna(test["mean_4"]),
    }


def rolling_quantile(data, q, window=13):
    """Fair rival for ordering: the q-quantile of each product's own last 13 weeks."""
    wide = data.pivot(index="week", columns="StockCode", values="units")
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="7D"))
    r = wide.shift(1).rolling(window, min_periods=4).quantile(q)
    r.index.name = "week"
    return r.stack().rename("order").reset_index()
