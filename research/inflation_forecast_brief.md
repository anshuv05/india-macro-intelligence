## Does industrial production help forecast Indian inflation?

**Anshu Vivek · India Macro Intelligence**

Adding the Index of Industrial Production (IIP) to an inflation regression reduced its average forecast error by about 0.01 percentage points. Across the same 12 months, carrying forward the latest available inflation rate produced a smaller error than either regression.

### Data and forecast design

The target was the year-on-year percentage change in India's monthly Consumer Price Index (CPI). The study used a revised snapshot of official MoSPI and RBI data and assumed publication lags to approximate what a forecaster could observe. The two regressions used the same training rows and evaluation months, so changing the sample could not explain the difference in their scores.

Ordinary least squares (OLS) had the lowest validation error in both configurations from May 2024 to April 2025. The selected models were then scored on June 2025 to May 2026. Mean absolute error measures the average size of a forecast miss in percentage points.

| Forecast method | Test mean absolute error (pp) |
|---|---:|
| Regression without IIP | 1.1033 |
| Regression with IIP | 1.0924 |
| Latest available inflation rate | 1.0606 |

### What the result supports

IIP modestly improved the regression, but the simpler benchmark was more accurate over this window. For a forecasting decision, the benchmark deserves to stay in the comparison. Twelve test months and revised observations leave open whether IIP would improve forecasts made with data as first released.

[MoSPI data](https://esankhyiki.mospi.gov.in/) · [RBI data](https://data.rbi.org.in/) · [Full model scores](https://github.com/anshuv05/india-macro-intelligence/blob/main/research/matched_sample_scores.csv)
