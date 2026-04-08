# Multisite Temperature And Gas Forecasting

This folder now includes a forecasting script:

- `train_multisite_forecast.py`

The script is built for the workflow you described:

- use the first 80% of the time series for training
- use the last 20% for testing
- at current time `t`, use the previous 10 samples plus the current sample
- predict the next step `t+1`
- support multiple targets at once, including temperature and gas concentration columns from different sensor points
- compare multiple algorithms in one run

## Supported Algorithms

- `linear`
- `rf`
- `extra_trees`
- `gbrt`
- `mlp`
- `xgboost` (only if `xgboost` is installed)
- `lstm` (only if `torch` is installed)
- `gru` (only if `torch` is installed)

## Expected Data Layout

Use one row per time point.

Example columns:

```text
time,T1,T2,T3,CO_1,CO_2,CH4_1,CH4_2,O2_1,O2_2
```

Notes:

- `time` is optional, but recommended.
- Every target to be forecast must be a numeric column.
- If you do not pass `--feature-cols`, the script uses all numeric columns except `time-col`.
- If you do not pass `--target-cols`, the script forecasts the same columns used as features.

## Typical Commands

Forecast all numeric columns:

```powershell
python train_multisite_forecast.py `
  --data data.csv `
  --time-col time `
  --history-steps 10 `
  --forecast-horizon 1 `
  --train-ratio 0.8 `
  --algorithms linear,rf,extra_trees,gbrt,mlp,lstm,gru
```

Forecast only selected sensor outputs:

```powershell
python train_multisite_forecast.py `
  --data data.xlsx `
  --time-col time `
  --feature-cols T1,T2,T3,CO_1,CO_2,CH4_1,CH4_2,O2_1,O2_2 `
  --target-cols T1,T2,T3,CO_1,CO_2,CH4_1,CH4_2 `
  --history-steps 10 `
  --forecast-horizon 1 `
  --sampling-stride 1 `
  --train-ratio 0.8 `
  --algorithms all `
  --output-dir forecast_outputs
```

Change the modeling time step by downsampling:

```powershell
python train_multisite_forecast.py `
  --data data.csv `
  --time-col time `
  --sampling-stride 5
```

This keeps every 5th row before building the `t -> t+1` forecasting samples.

## Outputs

The script writes results to `forecast_outputs/` by default:

- `metrics_summary.csv`: one row per algorithm
- `metrics_by_target.csv`: metrics per target column
- `predictions_<algorithm>.csv`: actual vs predicted values on the test split
- `run_metadata.json`: run configuration and data summary
- `skipped_algorithms.csv`: algorithms skipped because dependencies were missing or training failed

## Metrics

The script reports:

- `MAE`
- `RMSE`
- `R2`
- `MAPE`

## Dependency Hint

You need a Python environment with at least:

```text
pandas
numpy
scikit-learn
openpyxl
```

Optional:

```text
torch
xgboost
```

## Important Limitation In The Current Workspace

This workspace currently contains paper text only and does not contain the real time-series data file.
Because of that, the script can be prepared here, but the actual training results depend on the data file you place next to it.
