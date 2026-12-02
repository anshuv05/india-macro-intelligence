import io
import numpy as np
import pandas as pd
import pytest
from macro.data import parse_world_bank, read_import, fetch_indicator
from macro.forecast import regular_series, predict, backtest, forecast

def test_parse():
    result=parse_world_bank([{},[{'date':'2024','value':None},{'date':'2023','value':6.2},{'date':'2022','value':7.1}]])
    assert result.value.tolist()==[7.1,6.2]

def test_import():
    result=read_import(io.StringIO('date,value\n2022,1\n2023,2\n'), 'Annual')
    assert result.date.dt.year.tolist()==[2022,2023]
    with pytest.raises(ValueError): read_import(io.StringIO('date,value\n2022,1\n2022,2\n'),'Annual')

def test_missing():
    d=read_import(io.StringIO('date,value\n2022-01-01,1\n2022-03-01,3\n'),'Monthly')
    with pytest.raises(ValueError): regular_series(d,'Monthly')

def test_forecast():
    s=pd.Series(np.arange(24,dtype=float),index=pd.date_range('2000',periods=24,freq='YS'))
    scores,p=backtest(s,4)
    assert scores.iloc[0].model=='Drift'
    assert scores.iloc[0].MAE==0
    f=forecast(s,'Drift',2,'Annual')
    assert f.forecast.tolist()==[24,25]
    assert f.date.dt.year.tolist()==[2024,2025]
    assert all(p.groupby('model').size()==4)

def test_cache(monkeypatch,tmp_path):
    import macro.data as d
    monkeypatch.setattr(d,'CACHE',tmp_path)
    class Response:
        def raise_for_status(self): pass
        def json(self): return [{},[{'date':'2020','value':2.5}]]
    monkeypatch.setattr(d.requests,'get',lambda *a,**k:Response())
    a,status,_=fetch_indicator('GDP growth',refresh=True)
    assert status=='World Bank API'
    b,status,_=fetch_indicator('GDP growth')
    assert status=='Local cache' and a.equals(b)
