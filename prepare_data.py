"""Step 1: turn raw transactions into one row per product per week.

Usage: python prepare_data.py path/to/online_retail_II.xlsx
"""
import sys

import pandas as pd

OUT = "data/weekly_sales.csv.gz"


def load_raw(path):
    """The Excel file has two sheets (one per year). Stack them."""
    sheets = pd.read_excel(path, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
    raw = pd.concat(sheets.values(), ignore_index=True)
    return raw.rename(columns={"Customer ID": "CustomerID"})


def clean(raw):
    df = raw.copy()
    df["StockCode"] = df["StockCode"].astype(str).str.upper().str.strip()
    df["Invoice"] = df["Invoice"].astype(str)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

    # 1-9 Dec 2010 appears in both sheets, so exact copies must go.
    df = df.drop_duplicates()

    # Real products start with 5 digits. The rest is postage, fees, manual fixes.
    df = df[df["StockCode"].str.match(r"^\d{5}")]
    df["week"] = df["InvoiceDate"].dt.to_period("W-SUN").dt.start_time

    # Remove orders cancelled in the same week. We only match within the week,
    # because at forecast time we could not know about later cancellations.
    key = ["CustomerID", "StockCode", "qty", "week"]
    is_cancel = df["Invoice"].str.startswith("C")
    sales = df[~is_cancel & (df["Quantity"] > 0) & (df["Price"] > 0)].copy()
    cancels = df[is_cancel & (df["Quantity"] < 0) & df["CustomerID"].notna()].copy()
    sales["qty"], cancels["qty"] = sales["Quantity"], -cancels["Quantity"]
    sales["n"] = sales.groupby(key, dropna=False).cumcount()
    cancels["n"] = cancels.groupby(key).cumcount()
    cancelled = cancels[key + ["n"]].assign(cancelled=True)
    sales = sales.merge(cancelled, on=key + ["n"], how="left")
    return sales[sales["cancelled"].isna()].drop(columns=["qty", "n", "cancelled"])


def to_weekly(sales):
    sales = sales.assign(revenue=sales["Quantity"] * sales["Price"])
    weekly = sales.groupby(["StockCode", "week"], as_index=False).agg(
        units=("Quantity", "sum"), revenue=("revenue", "sum"), orders=("Invoice", "nunique")
    )
    weekly["price"] = (weekly["revenue"] / weekly["units"]).round(3)
    names = sales.dropna(subset=["Description"]).groupby("StockCode")["Description"].agg(
        lambda s: s.mode().iat[0].strip()
    )
    weekly["product"] = weekly["StockCode"].map(names)
    # The final week stops on Friday 9 Dec 2011, so it is incomplete.
    weekly = weekly[weekly["week"] < weekly["week"].max()]
    return weekly.drop(columns="revenue")


if __name__ == "__main__":
    raw = load_raw(sys.argv[1])
    sales = clean(raw)
    weekly = to_weekly(sales)
    weekly.to_csv(OUT, index=False)
    print(f"{len(raw):,} raw rows -> {len(sales):,} clean rows -> {len(weekly):,} product-weeks")
