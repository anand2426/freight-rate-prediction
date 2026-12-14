"""Fit on all labelled data, then write the two prediction files."""

from pathlib import Path

import pandas as pd

from pipeline import DATA, RateModel, load

HERE = Path(__file__).parent


def main():
    train = load("train_test.csv")
    valid = load("validation.csv")
    model = RateModel().fit(train)
    print(f"Fitted on {len(train):,} loads, trimmed {model.outlier_mask_.sum()} corrupted labels.")

    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    predictions = pd.Series(model.predict(valid), index=valid.load_id)
    template["predicted_rate"] = predictions.loc[template.load_id].round(2).to_numpy()
    template.to_csv(HERE / "validation_predictions.csv", index=False)

    # The December file has no coordinates or market_index. Coordinates come from the
    # city names; market_index is that day's average over the December validation loads.
    december = pd.read_csv(DATA / "december_chart_inputs.csv")
    everything = pd.concat([train, valid])
    features = december.drop(columns="predicted_rate").assign(date=pd.to_datetime(december.date))
    for side in ["pickup", "delivery"]:
        coords = everything.groupby(side)[[f"{side}_lat", f"{side}_lon"]].first()
        features = features.join(coords, on=side)
    features["market_index"] = features.date.map(valid.groupby("date").market_index.mean())
    december["predicted_rate"] = model.predict(features).round(2)
    december.to_csv(DATA / "december_chart_inputs.csv", index=False)
    print(f"Wrote {len(template):,} predictions and {len(december)} December rows.")


if __name__ == "__main__":
    main()
