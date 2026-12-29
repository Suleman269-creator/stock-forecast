import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))
from evaluate import bias, order_cost, wape
from features import feature_columns, load_weekly, make_features, pick_products
from prepare_data import clean

ROOT = Path(__file__).parents[1]
CUT = pd.Timestamp("2011-09-12")


def test_features_do_not_see_the_future():
    """Scramble sales from CUT onward. Features for week CUT must not change."""
    weekly = load_weekly(ROOT / "data/weekly_sales.csv.gz")
    products = pick_products(weekly, CUT, n=30)
    fake = weekly.copy()
    future = fake["week"] >= CUT
    fake.loc[future, ["units", "orders", "price"]] *= 1000
    assert list(pick_products(fake, CUT, n=30)) == list(products)

    a, b = make_features(weekly, products), make_features(fake, products)
    cols = feature_columns(a)
    pd.testing.assert_frame_equal(a.loc[a["week"] <= CUT, cols], b.loc[b["week"] <= CUT, cols])
    # and the scramble really did change the target
    assert (b.loc[b["week"] == CUT, "units"].sum() > a.loc[a["week"] == CUT, "units"].sum() * 100)


def test_metrics_by_hand():
    y, p = np.array([10, 0, 30]), np.array([8, 4, 30])
    assert wape(y, p) == 6 / 40
    assert bias(y, p) == 2 / 40
    # short 2 units * 0.40 + 4 extra * 0.20, at a price of 5
    assert np.isclose(order_cost(y, p, np.array([5, 5, 5])), (0.8 + 0.8) * 5)


def test_cleaning_drops_duplicates_cancellations_and_fees():
    d = pd.Timestamp("2011-03-01 10:00")
    raw = pd.DataFrame(
        [
            ("1", "10001", "MUG", 5, d, 2.0, 7),
            ("1", "10001", "MUG", 5, d, 2.0, 7),        # exact duplicate
            ("2", "10001", "MUG", 900, d, 2.0, 8),      # cancelled the same day
            ("C3", "10001", "MUG", -900, d, 2.0, 8),
            ("4", "POST", "POSTAGE", 1, d, 9.0, 7),     # not a product
        ],
        columns=["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "CustomerID"],
    )
    assert clean(raw)["Quantity"].tolist() == [5]
