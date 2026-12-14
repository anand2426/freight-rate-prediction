"""Loading, cleaning and the rate model."""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
EPOCH = pd.Timestamp("2025-01-01")
QUARTER_END_FROM = 0.66  # rates start climbing about two thirds into each quarter


def load(name):
    return pd.read_csv(DATA / name, parse_dates=["date"])


def clean(frame, weight_fill):
    """Fix the input problems found during exploration. Never looks at posted_rate."""
    out = frame.copy()
    # Negative weights have the same size distribution as positive ones: a sign error.
    out["weight"] = out["weight"].abs().fillna(weight_fill)
    # market_index is market-wide, so fill gaps with the same day's average.
    daily = out.groupby("date")["market_index"].transform("mean")
    out["market_index"] = out["market_index"].fillna(daily).fillna(out["market_index"].mean())
    return out


def quarter_fraction(dates):
    """0 on the first day of a quarter, 1 on the last."""
    start = dates.dt.to_period("Q").dt.start_time
    end = dates.dt.to_period("Q").dt.end_time.dt.normalize()
    return (dates - start).dt.days / (end - start).dt.days


class RateModel:
    """Robust ridge regression on log(rate per mile).

    Every effect is multiplicative on the price. Location is a smooth surface over
    latitude/longitude, so cities that never appear in training still get a value.
    Corrupted labels are trimmed iteratively.
    """

    def __init__(self, length_scale=5.0, ridge=1.0, trim=5.0, calendar=True, market=True):
        self.length_scale = length_scale
        self.ridge = ridge
        self.trim = trim
        self.calendar = calendar
        self.market = market

    def _kernel(self, lat, lon):
        points = np.column_stack([lat, lon * 0.82])  # shrink longitude to ~equal miles per degree
        sq_dist = ((points[:, None, :] - self.centres_[None, :, :]) ** 2).sum(axis=2)
        return np.exp(-sq_dist / (2 * self.length_scale**2))

    def _design(self, f):
        log_dist = np.log(f["distance"].to_numpy()) - 7.0
        weight = (f["weight"].to_numpy() - 30_000) / 10_000
        columns = [
            np.ones(len(f)),
            log_dist, log_dist**2, log_dist**3,
            f["equipment"].eq("Reefer").to_numpy(),
            f["equipment"].eq("Flatbed").to_numpy(),
            weight, weight**2, weight**3,
        ]
        if self.market:
            columns.append(f["market_index"].to_numpy())
        if self.calendar:
            columns.append(((f["date"] - EPOCH).dt.days / 365).to_numpy())
            columns.append(np.maximum(quarter_fraction(f["date"]) - QUARTER_END_FROM, 0).to_numpy())
        self.n_plain_ = len(columns)
        # Pickup and delivery regions have the same effect, so they share one surface.
        region = self._kernel(f["pickup_lat"].to_numpy(), f["pickup_lon"].to_numpy()) + self._kernel(
            f["delivery_lat"].to_numpy(), f["delivery_lon"].to_numpy()
        )
        return np.column_stack([np.column_stack(columns).astype(float), region])

    def fit(self, frame):
        self.weight_fill_ = frame["weight"].abs().median()
        f = clean(frame, self.weight_fill_)
        coords = np.vstack(
            [
                f[["pickup_lat", "pickup_lon"]].to_numpy(),
                f[["delivery_lat", "delivery_lon"]].to_numpy(),
            ]
        )
        self.centres_ = np.unique(coords, axis=0) * [1.0, 0.82]
        x = self._design(f)
        y = np.log(f["posted_rate"].to_numpy() / f["distance"].to_numpy())

        penalty = np.full(x.shape[1], 1e-8)
        penalty[self.n_plain_ :] = self.ridge  # only the location surface is regularised
        keep = np.ones(len(y), dtype=bool)
        for _ in range(6):
            xk = x[keep]
            self.coef_ = np.linalg.solve(xk.T @ xk + np.diag(penalty), xk.T @ y[keep])
            residual = y - x @ self.coef_
            spread = 1.4826 * np.median(np.abs(residual - np.median(residual)))
            keep = np.abs(residual) < self.trim * spread
        self.outlier_mask_ = ~keep
        self.residual_ = residual
        return self

    def predict(self, frame):
        f = clean(frame, self.weight_fill_)
        return np.exp(self._design(f) @ self.coef_) * f["distance"].to_numpy()
