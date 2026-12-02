"""Rebuild the IMI monthly snapshot from full official Excel exports.
No network calls, no interpolation, no base-year splicing.
"""
import calendar
import hashlib
from datetime import datetime, timezone
from io import BytesIO
import pandas as pd
import numpy as np

POLICY=['bank_rate','repo_rate','reverse_repo_rate','sdf_rate','msf_rate','crr','slr']
COLUMNS=['repo_rate','bank_rate','reverse_repo_rate','sdf_rate','msf_rate','crr','slr','m0','m1','m3','m3_excluding_merger','money_multiplier_m3_m0','cpi_index','cpi_yoy','iip_old','iip_new','iip_old_yoy','m3_yoy','repo_change','real_repo_expost']
MONTH={n.lower():i for i,n in enumerate(calendar.month_name) if i}

def number(s):
    return pd.to_numeric(s.astype(str).str.replace(',','',regex=False).str.strip(),errors='coerce')

def dates(year,month):
    m=month.astype(str).str.strip().str.lower().map(MONTH)
    y=pd.to_numeric(year,errors='coerce')
    if y.isna().any() or m.isna().any(): raise ValueError('Unrecognised calendar year/month.')
    return pd.to_datetime(dict(year=y.astype(int),month=m.astype(int),day=1))

def unique(d,label):
    if d.index.has_duplicates: raise ValueError(f'{label}: duplicate months/effective dates; remove overlapping exports.')
    return d.sort_index()

def combine(parts,label):
    return unique(pd.concat(parts),label)

def index_export(blob,kind,base):
    d=pd.read_excel(BytesIO(blob)); d.columns=d.columns.str.strip().str.lower()
    required={'base_year','year','month','index'} | ({'state','sector','division'} if kind=='CPI' else {'type','category'})
    if not required.issubset(d): raise ValueError(f'{kind}: missing columns {required-set(d)}')
    d=d[d.year.notna() & d.month.notna()].copy()
    if d.empty: raise ValueError(f'{kind}: empty export')
    if not d.base_year.astype(str).str.replace(r'\.0$','',regex=True).eq(base).all(): raise ValueError(f'{kind}: expected base {base}')
    dims={'state':'All India','sector':'Combined','division':'CPI (General)'} if kind=='CPI' else {'type':'General','category':'General'}
    for k,v in dims.items():
        if not d[k].astype(str).str.strip().str.casefold().eq(v.casefold()).all(): raise ValueError(f'{kind}: select only {k} = {v}')
    for k in (['group','class','sub_class','item'] if kind=='CPI' else ['sub_category']):
        if k in d and d[k].notna().any(): raise ValueError(f'{kind}: unexpected detailed classification {k}')
    x=number(d['index']);
    if x.isna().any() or (x<=0).any(): raise ValueError(f'{kind}: invalid index observations')
    return unique(pd.Series(x.to_numpy(),index=pd.DatetimeIndex(dates(d.year,d.month))),kind)

def money_export(blob):
    d=pd.read_excel(BytesIO(blob),header=None)
    if d.shape[1]<15: raise ValueError('Money stock: expected full RBI export with all aggregate columns')
    headers=d[1].astype(str).str.strip().eq('Year') & d[2].astype(str).str.strip().eq('Month')
    if headers.sum()!=1: raise ValueError('Money stock: unrecognised table header')
    h=d.loc[headers].iloc[0];
    for j,needle in [(11,'Reserve Money'),(12,'Narrow Money'),(13,'Broad Money'),(14,'Excluding Merger')]:
        if needle not in str(h[j]): raise ValueError('Money stock: unexpected aggregate column order')
    d=d.iloc[np.flatnonzero(headers)[0]+1:].copy(); d[1]=d[1].ffill()
    d=d[d[2].astype(str).str.strip().str.lower().isin(MONTH)].copy()
    fy=d[1].astype(str).str.extract(r'^(\d{4})\s*[-–]\s*\d{2,4}$')[0]
    if fy.isna().any() or d.empty: raise ValueError('Money stock: invalid fiscal year')
    month=d[2].astype(str).str.strip().str.lower().map(MONTH)
    yr=fy.astype(int)+(month<4).astype(int)
    ix=pd.DatetimeIndex(dates(yr,d[2])); out=pd.DataFrame({k:number(d[j]).to_numpy() for j,k in [(11,'m0'),(12,'m1'),(13,'m3'),(14,'m3_excluding_merger')]},index=ix)
    if out[['m0','m1','m3']].isna().any().any() or (out[['m0','m1','m3']]<=0).any().any(): raise ValueError('Money stock: missing or nonpositive aggregate')
    for total,parts in [('m0',[3,6,7]),('m1',[5,6,8]),('m3',[12,9])]:
        p=pd.concat([number(d[j]) for j in parts],axis=1); valid=p.notna().all(axis=1); a=p.loc[valid].sum(axis=1).to_numpy(); b=out[total].to_numpy()[valid.to_numpy()]
        if not np.allclose(a,b,atol=2,rtol=1e-6): raise ValueError(f'Money stock: {total} component identity failed')
    return unique(out,'Money stock')

def policy_export(blob, months):
    d=pd.read_excel(BytesIO(blob),header=None)
    if d.shape[1]<9: raise ValueError('Policy rates: expected full RBI export')
    h=d[1].astype(str).str.strip().eq('Effective Date');
    if h.sum()!=1 or 'Repo' not in str(d.loc[h].iloc[0,3]):
        # RBI merged header uses second header row for repo/reverse repo.
        if h.sum()!=1 or str(d.iloc[np.flatnonzero(h)[0]+1,3]).strip()!='Repo': raise ValueError('Policy rates: unrecognised header')
    for j,needle in [(2,'Bank Rate'),(5,'Standing Deposit'),(6,'Marginal Standing'),(7,'Cash Reserve'),(8,'Statutory Liquidity')]:
        if needle not in str(d.loc[h].iloc[0,j]): raise ValueError('Policy rates: unexpected column order')
    ix=pd.to_datetime(d[1],errors='coerce',format='mixed',dayfirst=True); valid=ix.notna(); d=d.loc[valid]; ix=ix.loc[valid]
    events=pd.DataFrame({k:number(d[j]).to_numpy() for j,k in enumerate(POLICY,2)},index=pd.DatetimeIndex(ix)).sort_index()
    if events.empty: raise ValueError('Policy rates: no effective dates')
    if events.groupby(level=0).nunique().gt(1).any().any(): raise ValueError('Policy rates: conflicting values on an effective date')
    events=events.groupby(level=0).last().sort_index()
    ends=months+pd.offsets.MonthEnd(0)
    out=events.ffill().reindex(ends,method='ffill');out.index=months
    if out.repo_rate.isna().any(): raise ValueError('Policy rates: full effective-date history required before sample begins')
    return out

def growth(s): return 100*(s/s.shift(12)-1)

def rebuild(cpi_files,policy_file,money_file,old_iip_files,new_iip_files):
    cpi=combine([index_export(b,'CPI','2024') for _,b in cpi_files],'CPI')
    old=combine([index_export(b,'IIP','2011-12') for _,b in old_iip_files],'Old IIP')
    new=combine([index_export(b,'IIP','2022-23') for _,b in new_iip_files],'New IIP')
    money=money_export(money_file[1]); start=pd.Timestamp('2013-01-01')
    end=max(cpi.index.max(),money.index.max(),old.index.max(),new.index.max())
    months=pd.date_range(start,end,freq='MS'); full=pd.date_range(min(cpi.index.min(),old.index.min(),money.index.min()),end,freq='MS')
    p=policy_export(policy_file[1],months)
    d=p.join(money).join(cpi.rename('cpi_index')).join(old.rename('iip_old')).join(new.rename('iip_new'))
    d['cpi_yoy']=growth(cpi.reindex(full)); d['iip_old_yoy']=growth(old.reindex(full)); d['m3_yoy']=growth(money.m3.reindex(full)); d['repo_change']=d.repo_rate.diff();d['real_repo_expost']=d.repo_rate-d.cpi_yoy;d['money_multiplier_m3_m0']=d.m3/d.m0
    d=d[COLUMNS];d.index.name='date'
    coverage=[]
    for k in ['cpi_index','m3','iip_old','iip_new','repo_rate']:
        x=d[k].dropna()
        if x.empty: raise ValueError(f'{k}: no observations in research period')
        coverage.append({'series':k,'start':str(x.index.min().date()),'end':str(x.index.max().date()),'observations':len(x),'internal_missing_months':len(pd.date_range(x.index.min(),x.index.max(),freq='MS'))-len(x)})
    inputs=cpi_files+[policy_file,money_file]+old_iip_files+new_iip_files
    audit={'built_utc':datetime.now(timezone.utc).isoformat(),'inputs':[{'name':n,'sha256':hashlib.sha256(b).hexdigest()} for n,b in inputs],'coverage':coverage,'notes':['Policy rates carried forward to latest month in supplied index or money data; assumes complete effective-date report.','CPI YoY and IIP YoY derived from index; no interpolation.','IIP bases separate; M3 unadjusted for merger, adjusted figures retained separately.','Observation dates are not publication dates; no real-time vintages.']}
    return d,audit
