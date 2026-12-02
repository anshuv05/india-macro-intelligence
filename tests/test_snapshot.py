from io import StringIO
import pandas as pd
import pytest
from snapshot import read_snapshot
from refresh_pipeline import COLUMNS

def fixture():
    d=pd.DataFrame({k:[1.,2.,3.] for k in COLUMNS});d.insert(0,'date',['2024-01-01','2024-02-01','2024-03-01']);return d

def parse(d):return read_snapshot(StringIO(d.to_csv(index=False)))
def test_valid(): assert parse(fixture()).shape==(3,20)
def test_duplicates():
    d=fixture(); d.loc[1,'date']=d.loc[0,'date']
    with pytest.raises(ValueError):parse(d)
def test_missing_month():
    with pytest.raises(ValueError):parse(fixture().drop(index=1))
def test_wrong_schema():
    with pytest.raises(ValueError):parse(fixture().drop(columns='m3'))
def test_negative_stock():
    d=fixture();d.loc[0,'m3']=-1
    with pytest.raises(ValueError):parse(d)
