# How much stock should I order next week?

A machine learning project that forecasts weekly sales for 200 products and turns each forecast into an order quantity.

**The problem.** Order too much and cash sits on the shelf. Order too little and sales are lost. IHL Group puts the worldwide cost of this at about [$1.7 trillion for 2026](https://www.retail-insight-network.com/?p=130512).

## Results

Tested on 12 weeks the model had never seen (12 Sep to 4 Dec 2011), 2,400 forecasts in total.

| Method | WAPE (lower is better) | Bias |
|---|---|---|
| **LightGBM** | **48.4%** | -22% |
| Ridge regression | 50.4% | -31% |
| Median of last 8 weeks (best simple rule) | 50.7% | -27% |
| Average of last 4 weeks | 54.3% | -7% |
| Same as last week | 66.0% | -2% |
| Same week last year | 80.5% | +27% |

- 27% less error than repeating last week's sales.
- About 5% less error than the best simple rule. LightGBM won in 10 of the 12 weeks.
- Ordering from the model cost **9% less** than the cheapest simple ordering rule, under the cost assumptions below.

![Accuracy](outputs/accuracy.png)
![Order cost](outputs/order_cost.png)

## How accuracy was measured

1. **Walk forward, no random split.** For each test week, train only on earlier weeks, predict that week, then move on. A random split would let the model learn from the future.
2. **Separate validation and test weeks.** Model choices were made on 20 Jun to 11 Sep 2011. The test weeks were kept for the final score.
3. **WAPE as the main metric.** Total absolute error divided by total units sold. MAPE was avoided because it breaks when a product sells zero.
4. **Simple rules as rivals.** A model is only useful if it beats something you can do in Excel.
5. **A leakage test.** `tests/` multiplies all future sales by 1,000 and checks that the features do not change.

## From forecast to order

The point forecast aims for the middle, and sales have big spikes, so it runs low in total (-22%). Ordering that number would cause stockouts.

A second model therefore predicts the 67th percentile of demand. That level comes from two **assumptions**, because the dataset has no cost data:

- running out of a unit loses 40% of its price (missed profit)
- a leftover unit costs 20% of its price
- best level = 40 / (40 + 20) = 67%

Both are set at the top of `evaluate.py`. Costs are simplified: each week stands alone, with no stock carried over.

![Weekly total](outputs/weekly_total.png)

## Data

[Online Retail II](https://doi.org/10.24432/C5CG6D): about 1 million real transactions from a UK online gift retailer, Dec 2009 to Dec 2011. Chen, D. (2012), UCI Machine Learning Repository, CC BY 4.0. `data/weekly_sales.csv.gz` is a cleaned weekly version of it.

Cleaning steps:
- removed 34,335 exact duplicates (1 to 9 Dec 2010 is in both Excel sheets)
- removed cancelled orders, only when cancelled within the same week
- removed postage and fees
- treated the closed Christmas weeks as missing, not as zero sales
- dropped the last week, which is incomplete

## Run it

```bash
pip install -r requirements.txt
python evaluate.py --period validation   # while making changes
python evaluate.py --period test         # final score
python charts.py
pytest
```

To rebuild the weekly file, download the Excel file from UCI and run `python prepare_data.py online_retail_II.xlsx`.

## Limits

- 48% error is still large. Many buyers are wholesalers, and one bulk order can double a week.
- The data is from 2011 and one UK shop. The method carries over to other shops, but the model must be retrained on their data.
- It records sales, not demand. If a product was out of stock, the data shows a low number.
- It has no promotions, holidays or stock levels as inputs, and forecasts one week ahead only.
