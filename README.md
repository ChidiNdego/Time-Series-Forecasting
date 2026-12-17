# Time-Series Forecasting for Energy Generation

Monthly energy-generation forecast benchmark. Five classical models are fit on a fixed train window and scored on a held-out horizon. Every figure below is copied from the executed outputs in `Energy Generation.ipynb` and from `Energy Generated.csv`.

## Problem and dataset

The series is monthly energy generation in megawatt-hours (axis label in the notebook: MWH). The file `Energy Generated.csv` has two columns, `MONTH` and `ENERGY GEN`, and **65** consecutive months from **2013-05** through **2018-09**. There are no missing values (`65` non-null rows).

| Statistic | ENERGY GEN (MWh) |
| --- | ---: |
| Count | 65 |
| Mean | 92376.813846 |
| Std. dev. | 30168.506013 |
| Min | 24278.600000 |
| 25% | 72043.000000 |
| Median | 86413.100000 |
| 75% | 110508.700000 |
| Max | 183618.200000 |

The notebook’s exploratory plots (time plot, year-by-month point plot, monthly box plot, and mean bars by year and by month) record the author’s reading of the series: September–October–November often fall, rise, then fall again, except in 2015; April and May look poorly distributed; across years, October has the highest mean generation and September the lowest. The same notes attribute the irregularities to downtime such as strikes and equipment breakdowns. `seasonal_decompose` is then called with its default arguments, and the trend, seasonal, and residual components are plotted.

**Train / test split** (printed shapes `(44, 1)` and `(21, 1)`):

- Train: months strictly before 2017-01-01 (2013-05 through 2016-12), 44 observations.
- Test: months on or after 2017-01-01 (2017-01 through 2018-09), 21 observations.

Each model is fit once on the training sample and scored with a single 21-step-ahead forecast (`forecast(len(x_test))`) from the January 2017 origin.

## Preprocessing and stationarity

What the notebook actually does, in order:

1. Parse `MONTH` to datetime and rename the columns to `month` and `energy_gen`. Year and abbreviated month are added only for the exploratory plots.
2. Set the month as the index and keep `energy_gen` for decomposition, modeling, and the split above.
3. **Augmented Dickey–Fuller** test on the training series (`adfuller`, `autolag='AIC'`), called `stationary_test`. Printed result:

| ADF quantity | Training levels |
| --- | ---: |
| Test statistic | -3.915684 |
| p-value | 0.001922 |
| Lags used | 0 |
| Observations used | 43 |
| Critical value 1% | -3.592504 |
| Critical value 5% | -2.931550 |
| Critical value 10% | -2.604066 |

The notebook treats a test statistic below the 5% critical value as evidence of stationarity. Every ARIMA-family order below uses `d = 0`.

4. **ACF and PACF** of the training series, 16 lags, PACF via OLS, with horizontal bands at `±1.96 / sqrt(44)`. These plots are used to choose `p` and `q`. The orders that were then fit are the ones in the comparison table. The stem values themselves are not printed.
5. **Box–Cox with `lmbda=0`** (log) on the training series only. The test set is left in original units. ADF on the transformed training series:

| ADF quantity | Box–Cox λ = 0 (train) |
| --- | ---: |
| Test statistic | -3.872514 |
| p-value | 0.002247 |
| Lags used | 0 |
| Observations used | 43 |
| Critical value 1% | -3.592504 |
| Critical value 5% | -2.931550 |
| Critical value 10% | -2.604066 |

AR, MA, ARIMA, and SARIMA are fit on this transformed training series. Their forecasts are mapped back with `exp(x) - 1` before the errors are computed. Holt–Winters is fit on the raw training levels and is not transformed.

## Model comparison

Errors are on the original MWh scale over the 21 test months. RMSE is `sqrt(mean_squared_error)`, MSE and MAE are scikit-learn’s `mean_squared_error` and `mean_absolute_error`, and MAPE is the mean of `abs((y - yhat) / y) * 100` as printed (`MAPE: … %`).

SARIMA’s seasonal order was chosen by AIC. With the nonseasonal order fixed at `(1, 0, 1)`, the notebook fits eight seasonal candidates of period 7 (`enforce_stationarity=False`, `enforce_invertibility=False`). The source also builds period-4 candidates, but the search that prints AIC uses period 7 only. Lowest AIC is `(0, 1, 1, 7)`.

| Seasonal order (P, D, Q, s) | AIC |
| --- | ---: |
| (0, 0, 0, 7) | 43.555430831393664 |
| (0, 0, 1, 7) | 39.90484057239706 |
| (0, 1, 0, 7) | 57.68300953008318 |
| **(0, 1, 1, 7)** | **36.89803872046511** |
| (1, 0, 0, 7) | 37.82306666486734 |
| (1, 0, 1, 7) | 49.266515956371116 |
| (1, 1, 0, 7) | 37.49788107250319 |
| (1, 1, 1, 7) | 38.76725799182674 |

Hold-out metrics from the model cells (full printed precision):

| Model | Specification | RMSE | MSE | MAE | MAPE (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| AR | ARIMA(1, 0, 0) on Box–Cox train | 16250.359647248133 | 264074188.6649105 | 13628.364485533351 | 17.2177533000404 |
| MA | ARIMA(0, 0, 1) on Box–Cox train | 14980.209519277969 | 224406677.24146625 | 12526.911545145495 | 16.106386086836956 |
| ARIMA | ARIMA(1, 0, 1) on Box–Cox train | 16341.663515351549 | 267049966.44897193 | 13720.60354593654 | 17.31557974424228 |
| SARIMA | SARIMAX(1, 0, 1)×(0, 1, 1, 7), stationarity and invertibility not enforced | 17595.40870155594 | 309598407.3747905 | 12407.609659675907 | 13.983405747995175 |
| Holt–Winters | Additive damped trend, additive seasonality, `seasonal_periods=7`, raw train | 18281.26765060961 | 334204746.9132255 | 13152.175510220493 | 14.585959630570771 |

The section title in the notebook is “SARIMAX”. The fitted call is a seasonal ARIMA on `energy_gen` alone.

## Key takeaways

- **MAPE** is lowest for SARIMA at 13.983405747995175%, then Holt–Winters at 14.585959630570771%. The notebook’s closing note rounds these to about 13.98% and 14.5% and calls SARIMA the best model on that basis.
- **MAE** is also lowest for SARIMA (12407.609659675907).
- **RMSE and MSE** are lowest for the MA model (RMSE 14980.209519277969, MSE 224406677.24146625). SARIMA and Holt–Winters, the two seasonal specifications, have the highest RMSE. Both set the seasonal period to **7**, the period written in the fit calls.
- ARIMA(1, 0, 1) has the highest MAPE (17.31557974424228%) and the highest MAE.
- The notebook’s own caveat: the series has only 65 observations, and a longer series would be expected to forecast better. The reported errors are for one 21-month path from a single origin (2017-01).

## How to run locally

From the repository root, so the relative path `Energy Generated.csv` resolves:

```bash
jupyter notebook "Energy Generation.ipynb"
```

Run all cells from the top. The kernel metadata records **Python 3.7.0**. Imports used by the notebook are NumPy, pandas, Matplotlib, seaborn, statsmodels, SciPy, and scikit-learn.

The saved run calls three APIs that later library releases renamed or removed: `statsmodels.tsa.arima_model.ARIMA`, `ExponentialSmoothing(..., damped=True)`, and `seaborn.factorplot`. Reproducing the table above means executing that notebook; the numbers in this file are the outputs already stored in it, not a fresh fit.
