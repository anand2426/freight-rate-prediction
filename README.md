# Freight rate prediction

Predicts the posted rate of a truck load for November and December 2025, from labelled
loads of January to October 2025.

## Run

Python 3.10 or newer.

```bash
python -m pip install -r requirements.txt
```

Put the other three assessment files in `data/` (they are not committed):

- `train_test.csv`
- `validation.csv`
- `validation_predictions_template.csv`

`data/december_chart_inputs.csv` is committed with its `predicted_rate` column filled.

```bash
python validate.py   # backtests, model comparison, figures -> outputs/
python predict.py    # fits on all data, writes validation_predictions.csv and the December file
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

## Files

| File | Contents |
|---|---|
| `pipeline.py` | Cleaning and the model |
| `validate.py` | Forward-in-time and unseen-city backtests, exploration figures |
| `predict.py` | Final fit and prediction files |
| `score.py` | Provided scorer, unchanged |
| `report/` | Written report |
| `validation_predictions.csv` | Predictions for the 12,000 validation loads |
| `outputs/` | Backtest tables and figures |
| `scorer_results/candidate_december.png` | December chart made by `score.py` |
| `data/december_chart_inputs.csv` | Completed December predictions |

## Approach

- **Target:** log of rate per mile.
- **Model:** robust ridge regression. Distance, weight, equipment, `market_index`, a linear
  trend, a quarter-end ramp and a smooth location surface over latitude and longitude.
- **Cleaning:** negative weights made positive; missing weight and `market_index` filled;
  1.4% corrupted labels trimmed from training.
- **Dropped:** `quote_signal`. Its relationship to price flips sign between months and is
  absent in the months to be predicted.
- **Validation:** four folds, each training on the past and testing on the next two months.

## Results

Mean of the four forward folds. "Clean" excludes corrupted labels.

| Model | MAE $ | MAPE % | Median APE % | Clean MAPE % |
|---|---|---|---|---|
| Median baseline | 150.54 | 6.60 | 3.89 | 4.33 |
| Boosting + quote_signal | 130.94 | 5.78 | 2.52 | 3.50 |
| Boosting | 98.33 | 4.27 | 1.68 | 1.95 |
| Ridge, no calendar or market | 123.88 | 5.20 | 2.69 | 2.91 |
| **Final** | **92.33** | **3.99** | **1.42** | **1.65** |
