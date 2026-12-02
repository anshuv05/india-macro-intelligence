# Forecasting inflation and studying monetary transmission in India

**Exploratory research brief | Reference snapshot through October 2026**

## Research questions
Can seasonal econometric methods improve CPI forecasting? Does industrial production add predictive value to inflation models? What do monetary-policy models reveal about persistence and specification risk?

## Data and design
The reference snapshot has 166 monthly rows (January 2013–October 2026) and 20 variables. CPI (2024 base), IIP (2011–12 and 2022–23 bases) are official MoSPI exports; monetary instruments and aggregates come from RBI DBIE. CPI inflation is calculated as 100 × (index / index 12 months earlier − 1). Policy rates are carried forward from effective dates to month-end. New IIP has six internal missing months; bases remain separate. M3 includes the bank merger discontinuity; the separately reported adjusted series is retained. This is a revised-data snapshot, not a real-time vintage database.

## Empirical results (reference snapshot)
- Seasonal inflation model: SARIMA(1,1,0)(1,0,0,12) selected on 12-month validation, MAE 0.3271 percentage points. On 12 subsequent rolling one-step forecasts, MAE 0.3569 pp, RMSE 0.4129 pp. This is not a 12-step forecast from one origin.
- VAR: four variables, selectively differenced CPI and M3 growth. VAR(3) stable, residual whiteness p=0.0595 (18-lag test); VAR(4) p=0.11. Refinements were exploratory, not independent model confirmation. Recursive identification is ordering-dependent.
- Cointegration: CPI and M3 rank depends on sample and lag; trend-stationary IIP complicates the three-variable interpretation. No robust long-run structural inference.
- Policy reaction function: smoothed OLS R²=0.974; lagged rate coefficient 0.9994, confidence interval includes unity; residual Ljung–Box p=0.001882. High fit does not establish structural response.

## Matched-sample forecasting experiment
Validation May 2024–April 2025; test June 2025–May 2026. Both configurations use identical evaluation periods and supervised training rows. OLS selected on validation in both. MAE in percentage points:

| Model | Without IIP | With IIP |
|---|---:|---:|
| ARIMA | 0.9945 | 0.9945 |
| Persistence | 1.0606 | 1.0606 |
| OLS | 1.1033 | 1.0924 |
| Ridge | 1.2011 | 1.1732 |
| Random Forest | 1.1953 | 1.2011 |
| Gradient Boosting | 1.3391 | 1.2332 |

Adding IIP lowers OLS MAE by about 0.98%, but both OLS variants underperform persistence. ARIMA's lower test MAE does not justify retrospective reselection. The short test window, repeated inspection, assumed release lags and revised data constrain generalisation. SARIMA and ML evaluation use different information assumptions and are not directly comparable.

## Research agenda
Archive true release vintages; extend untouched forecast evaluation prospectively; model seasonal and merger-related breaks; examine robustness to recursive ordering and alternate identification. No claims of causal monetary transmission or official forecasts.

## Sources
- RBI Database on Indian Economy: https://data.rbi.org.in/ (major monetary policy rates; components of money stock)
- MoSPI eSankhyiki: https://esankhyiki.mospi.gov.in/ (CPI and IIP general indices)
- World Bank WDI API: https://datahelpdesk.worldbank.org/knowledgebase/articles/889392-about-the-indicators-api (separate annual explorer)
