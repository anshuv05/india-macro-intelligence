import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

FREQ = {'Annual':'YS','Quarterly':'QS','Monthly':'MS'}
MODELS = ['Naive','Drift','ARIMA(1,0,0)','ARIMA(1,1,0)','ARIMA(0,1,1)']

def regular_series(df, frequency):
    s = df.set_index('date')['value'].sort_index().astype(float).asfreq(FREQ[frequency])
    if s.isna().any() or not np.isfinite(s.to_numpy()).all():
        raise ValueError('Forecasting requires consecutive periods with finite observations. Do not silently interpolate missing data.')
    return s

def predict(y, model, steps):
    y = np.asarray(y, dtype=float)
    if model == 'Naive':
        return np.repeat(y[-1],steps), None
    if model == 'Drift':
        return y[-1]+np.arange(1,steps+1)*(y[-1]-y[0])/(len(y)-1), None
    order = tuple(map(int, model[6:-1].split(',')))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fit = ARIMA(y,order=order).fit()
    if not fit.mle_retvals.get('converged',True):
        raise ValueError('ARIMA did not converge')
    pred = fit.get_forecast(steps)
    point, interval = np.asarray(pred.predicted_mean), np.asarray(pred.conf_int(alpha=.05))
    if not np.isfinite(point).all() or not np.isfinite(interval).all():
        raise ValueError('Non-finite model output')
    return point, interval

def backtest(s, holdout=6):
    if len(s)<16 or not 3<=holdout<=len(s)-12:
        raise ValueError('Use at least 16 consecutive observations and at least 12 initial training periods')
    y=s.to_numpy(); records=[]; errors=[]
    for model in MODELS:
        try:
            forecasts = [float(predict(y[:i],model,1)[0][0]) for i in range(len(y)-holdout,len(y))]
            residual = y[-holdout:] - np.asarray(forecasts)
            records.append({'model':model,'MAE':float(np.mean(abs(residual))),'RMSE':float(np.sqrt(np.mean(residual**2)))})
            errors.extend({'date':d,'actual':a,'prediction':p,'model':model} for d,a,p in zip(s.index[-holdout:],y[-holdout:],forecasts))
        except (ValueError, np.linalg.LinAlgError, RuntimeError, OverflowError):
            continue
    return pd.DataFrame(records).sort_values('MAE').reset_index(drop=True),pd.DataFrame(errors)

def forecast(s, model, steps, frequency):
    values, interval = predict(s,model,steps)
    index = pd.date_range(s.index[-1], periods=steps+1, freq=FREQ[frequency])[1:]
    out = pd.DataFrame({'date':index,'forecast':values})
    if interval is not None:
        out['lower_95'],out['upper_95']=interval[:,0],interval[:,1]
    return out
