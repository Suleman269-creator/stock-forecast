"""Step 5: draw the README charts from the saved test results."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, GREY, INK, MUTED = "#257de0", "#f47230", "#c4c4c4", "#191919", "#666666"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False})


def bars(values, highlight, title, subtitle, fmt, path):
    values = values.sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8.5, 0.5 * len(values) + 1.5))
    ax.barh(values.index, values, height=0.6,
            color=[BLUE if i == highlight else GREY for i in values.index])
    for i, v in enumerate(values):
        ax.text(v + values.max() * 0.01, i, fmt(v), va="center")
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks([])
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.text(0.01, 0.99 - 0.36 / fig.get_figheight(), subtitle, color=MUTED, va="top", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))
    fig.savefig(path, dpi=150, facecolor="white")


acc = pd.read_csv("outputs/test_accuracy.csv", index_col=0)
bars(acc["WAPE"], "LightGBM", "The model makes the smallest forecast error",
     "WAPE on 12 unseen weeks, 200 products. Lower is better.", "{:.1%}".format, "outputs/accuracy.png")

cost = pd.read_csv("outputs/test_order_cost.csv", index_col=0)
bars(cost["cost_gbp"], "Order from LightGBM", "Ordering from the model costs the least",
     "Lost profit + leftover stock over 12 weeks, under the README's cost assumptions.",
     "£{:,.0f}".format, "outputs/order_cost.png")

f = pd.read_csv("outputs/test_forecasts.csv", parse_dates=["week"])
total = f.groupby("week")[["units", "LightGBM", "order_model"]].sum() / 1000
fig, ax = plt.subplots(figsize=(8.5, 4))
for col, label, color, style in [("units", "Actual sales", INK, "-"),
                                 ("order_model", "Suggested order", ORANGE, "-"),
                                 ("LightGBM", "Forecast", BLUE, "-")]:
    ax.plot(total.index, total[col], style, color=color, lw=2, label=label)
ax.set_ylim(0)
ax.set_ylabel("Units per week (thousands)")
ax.grid(axis="y", color="#e8e8e8")
ax.set_axisbelow(True)
ax.legend(frameon=False, ncol=3, loc="lower left")
ax.set_xticks(total.index[::2], [d.strftime("%d %b") for d in total.index[::2]])
fig.suptitle("The forecast runs low in total; the suggested order corrects most of it", x=0.01, ha="left",
             fontweight="bold", fontsize=13)
fig.tight_layout()
fig.savefig("outputs/weekly_total.png", dpi=150, facecolor="white")
print(total.round(1), total.sum().round(1))
