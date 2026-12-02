from pathlib import Path
from datetime import datetime, timezone
import json, re
import pandas as pd
import requests
from .catalog import INDICATORS

BASE = 'https://api.worldbank.org/v2/country/IND/indicator/'
CACHE = Path(__file__).resolve().parents[1] / 'data' / 'cache'

def parse_world_bank(payload):
    if not isinstance(payload, list) or len(payload) < 2 or not isinstance(payload[1], list):
        raise ValueError('Unexpected World Bank response')
    rows = [(f"{int(x['date']):04d}-01-01", x['value']) for x in payload[1] if x.get('value') is not None]
    if not rows:
        raise ValueError('No observations returned')
    df = pd.DataFrame(rows, columns=['date','value'])
    df['date'] = pd.to_datetime(df['date'])
    df['value'] = pd.to_numeric(df['value'], errors='raise')
    return df.sort_values('date').drop_duplicates('date').reset_index(drop=True)

def fetch_indicator(name, refresh=False):
    code = INDICATORS[name][0]
    path = CACHE / f'{code}.json'
    cached = None
    if path.exists():
        try:
            cached = json.loads(path.read_text())
            parse_world_bank(cached['payload'])
        except Exception:
            cached = None
    if cached and not refresh:
        return parse_world_bank(cached['payload']), 'Local cache', cached['retrieved_at']
    try:
        r = requests.get(BASE+code, params={'format':'json','per_page':100,'date':'1990:2100'}, timeout=15)
        r.raise_for_status()
        payload = r.json()
        df = parse_world_bank(payload)
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        if cached:
            return parse_world_bank(cached['payload']), f'Cached; live request failed: {exc}', cached['retrieved_at']
        raise RuntimeError(f'Unable to retrieve {name}: {exc}') from exc
    stamp = datetime.now(timezone.utc).isoformat(timespec='seconds')
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({'retrieved_at':stamp,'payload':payload}))
    except OSError:
        pass
    return df, 'World Bank API', stamp


def read_import(file, frequency):
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip().str.lower()
    if not {'date','value'}.issubset(df.columns):
        raise ValueError('CSV must contain date and value columns')
    if frequency == 'Annual':
        raw = df['date'].astype(str).str.strip()
        dates = pd.to_datetime(raw.where(~raw.str.fullmatch(r'\d{4}'),raw+'-01-01'), errors='coerce')
        dates = dates.dt.to_period('Y').dt.start_time
    else:
        dates = pd.to_datetime(df['date'].astype(str), errors='coerce')
        dates = dates.dt.to_period('M' if frequency=='Monthly' else 'Q').dt.start_time
    values = pd.to_numeric(df['value'], errors='coerce')
    if dates.isna().any() or values.isna().any() or not values.map(lambda x: abs(x)<float('inf')).all():
        raise ValueError('Invalid date, nonnumeric or missing value; clean the CSV first')
    result = pd.DataFrame({'date':dates,'value':values}).sort_values('date')
    if result.date.duplicated().any():
        raise ValueError('Duplicate periods: supply one observation per period')
    if result.empty:
        raise ValueError('Empty dataset')
    return result.reset_index(drop=True)
