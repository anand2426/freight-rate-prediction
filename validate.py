"""Time-based backtests, model comparison and the exploration figures.

The hidden set is the two months after the labelled data, and it contains cities
the model has never seen. Both conditions are reproduced here.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from pipeline import RateModel, clean, load, quarter_fraction

OUT = Path(__file__).parent / "outputs"
FOLDS = [  # train on everything before the start date, test on the next two months
    ("2025-05-01", "2025-06-30"),
    ("2025-07-01", "2025-08-31"),
    ("2025-08-01", "2025-09-30"),
    ("2025-09-01", "2025-10-31"),
]
TEAL, CORAL = "#064A56", "#E8505B"


class Median:
    """Baseline: median rate per mile by equipment and distance band."""

    BINS = [0, 250, 500, 750, 1000, 1500, 2000, 2500, 10_000]

    def fit(self, frame):
        f = frame.assign(rpm=frame.posted_rate / frame.distance, band=pd.cut(frame.distance, self.BINS))
        self.table = f.groupby(["equipment", "band"], observed=True)["rpm"].median().rename("table_rpm")
        return self

    def predict(self, frame):
        f = frame.assign(band=pd.cut(frame.distance, self.BINS))
        return f.join(self.table, on=["equipment", "band"])["table_rpm"].to_numpy() * f.distance.to_numpy()


class Boosted:
    """Gradient boosting on the same inputs, optionally including quote_signal."""

    def __init__(self, use_quote=False):
        self.use_quote = use_quote

    def _x(self, frame):
        f = clean(frame, self.fill)
        x = f[["distance", "weight", "market_index", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]].copy()
        x["equipment"] = f.equipment.map({"Dry Van": 0, "Reefer": 1, "Flatbed": 2})
        x["day"] = (f.date - pd.Timestamp("2025-01-01")).dt.days
        x["quarter_pos"] = quarter_fraction(f.date)
        if self.use_quote:
            x["quote_signal"] = f.quote_signal
        return x

    def fit(self, frame):
        self.fill = frame.weight.abs().median()
        self.model = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=600, learning_rate=0.08, random_state=0
        )
        self.model.fit(self._x(frame), np.log(frame.posted_rate / frame.distance))
        return self

    def predict(self, frame):
        return np.exp(self.model.predict(self._x(frame))) * frame.distance.to_numpy()


MODELS = {
    "median baseline": Median,
    "boosting + quote_signal": lambda: Boosted(use_quote=True),
    "boosting": Boosted,
    "ridge, no calendar or market": lambda: RateModel(calendar=False, market=False),
    "final: ridge + calendar + market": RateModel,
}


def score(actual, predicted, corrupted):
    error = np.abs(predicted - actual)
    return {
        "MAE": error.mean(),
        "MAPE %": 100 * (error / actual).mean(),
        "MedAPE %": 100 * np.median(error / actual),
        "MAPE % without corrupted labels": 100 * (error / actual)[~corrupted].mean(),
    }


def backtest(data, corrupted, make_model, unseen=False, seed=0):
    rows = []
    rng = np.random.default_rng(seed)
    cities = np.array(sorted(set(data.pickup) | set(data.delivery)))
    for start, end in FOLDS:
        train = data[data.date < start]
        test = data[data.date.between(start, end)]
        if unseen:
            held = rng.choice(cities, 8, replace=False)
            train = train[~(train.pickup.isin(held) | train.delivery.isin(held))]
            test = test[test.pickup.isin(held) | test.delivery.isin(held)]
        predicted = make_model().fit(train).predict(test)
        result = score(test.posted_rate.to_numpy(), predicted, corrupted[test.index])
        rows.append({"test window": f"{start[:7]} to {end[:7]}", "rows": len(test), **result})
    return pd.DataFrame(rows)


def figures(data, valid, final):
    folder = OUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)

    # quote_signal against load distance: needs no labels, so it covers Nov and Dec too.
    both = pd.concat([data, valid], ignore_index=True)
    monthly = both.groupby(both.date.dt.month).apply(
        lambda g: g.quote_signal.corr(g.distance, method="spearman"), include_groups=False
    )
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=160)
    ax.bar(monthly.index, monthly.values, color=[TEAL if m <= 10 else CORAL for m in monthly.index])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(range(1, 13))
    ax.set_xlabel("Month of 2025 (red = months to be predicted)")
    ax.set_ylabel("Rank correlation")
    ax.set_title("quote_signal vs distance: the sign flips, then the signal disappears", loc="left")
    fig.tight_layout()
    fig.savefig(folder / "quote_signal_by_month.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=160)
    ax.hist(np.clip(final.residual_, -2, 2), bins=200, color=TEAL)
    ax.set_yscale("log")
    ax.set_xlabel("log(actual / fitted rate per mile)")
    ax.set_ylabel("Loads (log scale)")
    ax.set_title(f"Label errors stand far apart from normal noise ({final.outlier_mask_.sum()} loads)", loc="left")
    fig.tight_layout()
    fig.savefig(folder / "label_errors.png")
    plt.close(fig)

    # What a model with no time terms gets wrong, day by day.
    static = RateModel(calendar=False, market=False).fit(data)
    ok = ~static.outlier_mask_
    daily = pd.Series(static.residual_[ok], index=data.date[ok]).groupby(level=0).mean()
    market = data.groupby("date").market_index.mean()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5), dpi=160, sharex=True)
    top.plot(daily.index, 100 * daily.values, color=TEAL)
    top.set_ylabel("% above average")
    top.set_title("Daily price level: drift, quarter-end ramps and market swings", loc="left")
    bottom.plot(market.index, market.values, color=CORAL)
    bottom.set_ylabel("market_index")
    for quarter_end in ["2025-03-31", "2025-06-30", "2025-09-30"]:
        for ax in (top, bottom):
            ax.axvline(pd.Timestamp(quarter_end), color="grey", linestyle=":", linewidth=1)
    fig.tight_layout()
    fig.savefig(folder / "time_effects.png")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    data = load("train_test.csv")
    valid = load("validation.csv")
    final = RateModel().fit(data)
    corrupted = final.outlier_mask_  # used only to report one extra metric

    summary, detail = [], []
    for name, make_model in MODELS.items():
        folds = backtest(data, corrupted, make_model)
        detail.append(folds.assign(model=name))
        mean = folds.drop(columns=["test window", "rows"]).mean()
        summary.append({"model": name, **mean})
    summary = pd.DataFrame(summary).round(2)
    print("\nMean of four forward-in-time folds\n" + summary.to_string(index=False))
    summary.to_csv(OUT / "model_comparison.csv", index=False)
    pd.concat(detail).round(2).to_csv(OUT / "backtest_by_fold.csv", index=False)

    unseen = backtest(data, corrupted, RateModel, unseen=True).round(2)
    print("\nFinal model, loads touching 8 cities removed from training\n" + unseen.to_string(index=False))
    unseen.to_csv(OUT / "unseen_city_backtest.csv", index=False)

    # Why a random split would have been misleading.
    shuffled = data.sample(frac=1, random_state=0)
    cut = int(0.8 * len(shuffled))
    train, test = shuffled.iloc[:cut], shuffled.iloc[cut:]
    random_split = pd.DataFrame(
        [
            {"model": name, **score(test.posted_rate.to_numpy(), MODELS[name]().fit(train).predict(test), corrupted[test.index])}
            for name in ["boosting + quote_signal", "boosting", "final: ridge + calendar + market"]
        ]
    ).round(2)
    print("\nRandom 80/20 split (for contrast only)\n" + random_split.to_string(index=False))
    random_split.to_csv(OUT / "random_split.csv", index=False)

    grid = []
    for length_scale in [1.5, 3.0, 5.0]:
        for ridge in [0.1, 1.0, 10.0]:
            make = lambda: RateModel(length_scale=length_scale, ridge=ridge)
            grid.append(
                {
                    "length_scale": length_scale,
                    "ridge": ridge,
                    "MAPE % known cities": backtest(data, corrupted, make)["MAPE % without corrupted labels"].mean(),
                    "MAPE % unseen cities": backtest(data, corrupted, make, unseen=True)["MAPE % without corrupted labels"].mean(),
                }
            )
    grid = pd.DataFrame(grid).round(3)
    print("\nLocation surface settings\n" + grid.to_string(index=False))
    grid.to_csv(OUT / "surface_grid.csv", index=False)

    figures(data, valid, final)


if __name__ == "__main__":
    main()
