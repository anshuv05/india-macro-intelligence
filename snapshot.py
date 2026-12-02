"""Validation at the boundary between source data and research models."""
import pandas as pd
import numpy as np
from refresh_pipeline import COLUMNS

def read_snapshot(file):
    d = pd.read_csv(file)
    if set(d.columns) != set(['date', *COLUMNS]) or len(d.columns) != len(COLUMNS)+1:
        raise ValueError('Expected date and all 20 IMI research columns. Use Data updates to rebuild.')
    d['date'] = pd.to_datetime(d.date, format='%Y-%m-%d', errors='raise')
    d = d.set_index('date').sort_index()
    if d.empty or d.index.has_duplicates or not d.index.equals(pd.date_range(d.index[0], d.index[-1], freq='MS')):
        raise ValueError('Expected unique consecutive calendar month-start dates.')
    d = d[COLUMNS].apply(pd.to_numeric, errors='raise')
    if np.isinf(d.to_numpy()).any():
        raise ValueError('Infinite values are invalid.')
    for k in ['cpi_index','m0','m1','m3','iip_old','iip_new']:
        if (d[k].dropna()<=0).any(): raise ValueError(f'{k}: nonpositive index or stock')
    for k in ['cpi_index','m3','repo_rate','iip_old','iip_new']:
        if d[k].notna().sum()==0: raise ValueError(f'{k}: no observations')
    return d
