from cpi_public import latest_bulletin
import calendar
import requests
from official_feeds import RBI, retrieve
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from macro.catalog import INDICATORS
from macro.data import fetch_indicator, read_import
from macro.forecast import regular_series, backtest, forecast
from snapshot import read_snapshot
from io import BytesIO
import os

import warnings
import math
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf, zivot_andrews


def diagnose(y, regression, lags):
    records=[]; correlations=[]; notes=[]
    # Keep the first trimmed break regression identifiable: at least two
    # usable pre-break rows after lagging. Retain AIC selection within this cap.
    trim=0.15
    za_maxlag=max(0,min(math.ceil(12*(len(y)/100)**0.25), int(len(y)*trim)-2, len(y)//2-3))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for name, function, null in [
            ('ADF',lambda: adfuller(y,regression=regression,autolag='AIC'),'Unit root'),
            ('KPSS',lambda: kpss(y,regression=regression,nlags='auto'),'Stationarity'),
            ('Zivot–Andrews',lambda: zivot_andrews(y,trim=trim,maxlag=za_maxlag,regression=regression,autolag='AIC'),'Unit root without structural break')]:
            try:
                result=function(); stat,p=float(result[0]),float(result[1])
                extra=str(y.index[int(result[4])].date()) if name=='Zivot–Andrews' else '—'
                if name=='Zivot–Andrews':
                    notes.append(f'Zivot–Andrews: AIC selected {result[3]} lag(s) from 0–{za_maxlag}; 15% endpoint trimming. The lag search is capped to keep the earliest break regression identifiable.')
                records.append({'Test':name,'Null hypothesis':null,'Statistic':round(stat,5),'p-value':round(p,5),'Decision (5%)':'Reject' if p<.05 else 'Do not reject','Candidate break':extra})
            except Exception as e:
                notes.append(f'{name} unavailable: {e}')
        for kind, function in [('ACF',lambda: acf(y,nlags=lags,fft=False)),('PACF',lambda: pacf(y,nlags=lags,method='ywm'))]:
            try:
                correlations.extend({'kind':kind,'lag':i,'correlation':float(v)} for i,v in enumerate(function()) if i>0)
            except Exception as e:
                notes.append(f'{kind} unavailable: {e}')
        if any('p-value' in str(w.message).lower() for w in caught):
            notes.append('Some tabulated p-values are bounded by the test implementation; interpret them as approximate or bounded, not exact probabilities.')
    return pd.DataFrame(records,columns=['Test','Null hypothesis','Statistic','p-value','Decision (5%)','Candidate break']),pd.DataFrame(correlations,columns=['kind','lag','correlation']),notes

# Official dataset intake. No interpolation or implicit base-year splicing.
from pathlib import Path
from datetime import datetime, timezone
from io import StringIO
import json
import uuid
import numpy as np

LIBRARY = Path(__file__).resolve().parent / 'data' / 'official_library'
PRESETS = {
    'CPI headline inflation': ('MoSPI', 'Monthly', '% year-on-year', 'All India, combined, general index inflation'),
    'CPI general index': ('MoSPI', 'Monthly', 'Index points', 'All India, combined, general CPI index'),
    'IIP general index': ('MoSPI', 'Monthly', 'Index points', 'All India, general index of industrial production'),
    'Real GDP growth': ('MoSPI', 'Quarterly', '% year-on-year', 'Real GDP growth at constant prices'),
    'Policy repo rate': ('RBI', 'Monthly', '% per annum', 'Policy repo rate; month-end observation'),
    'Broad money (M3)': ('RBI', 'Monthly', '₹ crore', 'Broad money stock; record observation convention'),
    'Foreign exchange reserves': ('RBI', 'Monthly', 'US$ million', 'Total reserves; record observation convention'),
    'Custom series': ('Other', 'Monthly', '', ''),
}


def normalize_official(raw, date_col, value_col, frequency, month_col=None, date_format=None):
    # Explicit date formats avoid ambiguous parsing and FY/quarter assumptions.
    dates = raw[date_col].astype(str).str.strip()
    if month_col:
        yr = pd.to_numeric(dates, errors='coerce')
        mo = pd.to_numeric(raw[month_col], errors='coerce')
        if yr.isna().any() or mo.isna().any() or (yr % 1 != 0).any() or (mo % 1 != 0).any():
            raise ValueError('Year and month must be integer calendar fields.')
        dates = pd.to_datetime(pd.DataFrame({'year':yr.astype(int), 'month':mo.astype(int), 'day':1}), errors='coerce')
    elif date_format == 'Calendar quarter (YYYY-Q1)':
        ok = dates.str.fullmatch(r'\d{4}-?Q[1-4]', case=False)
        if not ok.all(): raise ValueError('Use calendar-quarter labels such as 2024-Q1; fiscal-year quarters must be converted to actual dates first.')
        dates = pd.Series(pd.PeriodIndex(dates.str.upper().str.replace('-','',regex=False),freq='Q-DEC').start_time,index=raw.index)
    else:
        dates = pd.to_datetime(dates, format=date_format or '%Y-%m-%d', errors='coerce')
    values = pd.to_numeric(raw[value_col].astype(str).str.strip().str.replace(',','',regex=False),errors='coerce')
    if dates.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError('Invalid date or missing/nonnumeric observation. Filter the table or correct the format; no rows are silently removed.')
    if not len(values): raise ValueError('No observations after filtering.')
    dates = dates.dt.to_period({'Monthly':'M','Quarterly':'Q-DEC','Annual':'Y'}[frequency]).dt.start_time
    out = pd.DataFrame({'date':dates,'value':values}).sort_values('date').reset_index(drop=True)
    if out.date.duplicated().any(): raise ValueError('Multiple observations per period. Filter geography, sector, category, base year or other dimensions to exactly one series.')
    return out


def session_only_library():
    return os.getenv('IMI_PUBLIC','')=='1' or not (Path(__file__).resolve().parent/'monetary_research_data.csv').exists()


def save_official(df, metadata):
    if session_only_library():
        key=uuid.uuid4().hex
        st.session_state.setdefault('official_session_library',{})[key]=(metadata.copy(),df.copy())
        return key
    LIBRARY.mkdir(parents=True,exist_ok=True)
    key=uuid.uuid4().hex
    payload={'meta':metadata,'rows':df.assign(date=df.date.dt.strftime('%Y-%m-%d')).to_dict('records')}
    path=LIBRARY/f'{key}.json'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    tmp.replace(path)
    return key


def list_official():
    if session_only_library(): return st.session_state.get('official_session_library',{})
    result={}
    for path in sorted(LIBRARY.glob('*.json')):
        try:
            obj=json.loads(path.read_text(encoding='utf-8'))
            meta=obj['meta']; raw=pd.DataFrame(obj['rows'])
            df=normalize_official(raw,'date','value',meta['frequency'])
            result[path.stem]=(meta,df)
        except (OSError,ValueError,KeyError,TypeError):
            continue
    return result


def official_intake():
    st.subheader('Official data centre')
    st.caption('Download a time-series table from an official portal and upload the CSV. The original source and observation convention are recorded, not inferred.')
    st.markdown('[MoSPI eSankhyiki](https://esankhyiki.mospi.gov.in/) · [RBI DBIE](https://data.rbi.org.in/) · [RBI data releases](https://rbi.org.in/scripts/Statistics.aspx)')
    preset=st.selectbox('Indicator template',list(PRESETS))
    org, freq, default_unit, desc=PRESETS[preset]
    name=st.text_input('Series title',preset,key=f'name_{preset}')
    source=st.text_input('Publisher / source table',org,key=f'org_{preset}')
    frequency=st.selectbox('Frequency',['Monthly','Quarterly','Annual'],index=['Monthly','Quarterly','Annual'].index(freq),key=f'freq_{preset}')
    unit=st.text_input('Unit',default_unit,key=f'unit_{preset}')
    definition=st.text_input('Definition / coverage',desc,key=f'def_{preset}')
    base=st.text_input('Base year / price basis / not applicable',key=f'base_{preset}')
    source_url=st.text_input('Source table URL',key=f'url_{preset}')
    vintage=st.text_input('Release date / vintage (as published)',key=f'vintage_{preset}')
    file=st.file_uploader('Upload official CSV export',type='csv',key='official_upload')
    if file is None: st.stop()
    try:
        skip=st.number_input('Rows to skip before header',0,40,0)
        file.seek(0)
        raw=pd.read_csv(file,skiprows=int(skip),dtype=str,encoding='utf-8-sig')
        raw.columns=raw.columns.str.strip()
        if len(raw.columns)<2 or raw.empty: raise ValueError('Select a CSV with a header and at least two columns.')
    except Exception as e: st.error(f'CSV could not be opened: {e}'); st.stop()
    st.caption(f'{len(raw):,} rows in uploaded table')
    st.dataframe(raw.head(12),hide_index=True,use_container_width=True)
    filtered=raw.copy()
    filtercols=st.multiselect('Filter dimensions (e.g. state, sector, group, base year)',list(raw.columns))
    filtervalues={}
    for col in filtercols:
        opts=sorted(filtered[col].dropna().unique().tolist())
        if not opts: st.error(f'No filter values for {col}'); st.stop()
        val=st.selectbox(f'Keep {col}',opts,key=f'filter_{col}')
        filtered=filtered[filtered[col]==val]; filtervalues[col]=val
    if filtered.empty: st.error('No records after filtering'); st.stop()
    fields=list(raw.columns)
    split=st.checkbox('Separate calendar year and numeric month columns',disabled=frequency!='Monthly')
    date_col=st.selectbox('Year column' if split else 'Period/date column',fields)
    month_col=st.selectbox('Month column',fields,index=min(1,len(fields)-1)) if split else None
    value_col=st.selectbox('Numeric observation column',fields,index=next((i for i,c in enumerate(fields) if c.lower()=='value'),min(1,len(fields)-1)))
    formats={'ISO date (2024-01-01)':'%Y-%m-%d','ISO month (2024-01)':'%Y-%m','Month-year (Jan-2024)':'%b-%Y','Month year (Jan 2024)':'%b %Y','Day/month/year (31/01/2024)':'%d/%m/%Y','Year (2024)':'%Y','Calendar quarter (YYYY-Q1)':'Calendar quarter (YYYY-Q1)'}
    fmt=None if split else formats[st.selectbox('Date format',list(formats))]
    st.caption('For Indian FY quarters, use actual calendar quarter-start dates: FY 2024–25 Q1 = 2024-04-01. Do not combine different CPI or IIP base-year series.')
    try:
        if len({c for c in (date_col,month_col,value_col) if c is not None}) != (3 if split else 2): raise ValueError('Choose distinct date and value columns.')
        df=normalize_official(filtered,date_col,value_col,frequency,month_col,fmt)
    except ValueError as e: st.warning(str(e)); st.stop()
    expected=len(pd.period_range(df.date.iloc[0],df.date.iloc[-1],freq={'Monthly':'M','Quarterly':'Q','Annual':'Y'}[frequency]))
    st.success(f'{len(df)} unique periods validated; {expected-len(df)} missing periods within the observation range.')
    st.dataframe(df.tail(12),hide_index=True,use_container_width=True)
    meta={'name':name,'source':source,'frequency':frequency,'unit':unit,'definition':definition,'base_year':base,'url':source_url,'vintage':vintage,'filters':filtervalues,'file':file.name,'imported_at':datetime.now(timezone.utc).isoformat(timespec='seconds')}
    st.download_button('Download clean CSV',df.to_csv(index=False),'official_series.csv','text/csv')
    if st.button('Save to session library' if session_only_library() else 'Save to local data library',type='primary'):
        if not all(str(meta[k]).strip() for k in ['name','source','unit','definition','base_year','vintage','url']):
            st.error('Complete the source, definition, unit, base year (or N/A), vintage and source URL fields before saving.')
        else:
            try: save_official(df,meta); st.success('Saved. Select Saved official data in the sidebar to analyse this series.')
            except OSError as e: st.error(f'Could not save data: {e}')
    return df,meta


# Inflation Intelligence Lab: index-based forecasting with separate selection and test periods.
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
import hashlib

INFLATION_MODELS = {
    'Naive': None,
    'Seasonal naive (12)': None,
    'ARIMA(1,1,0)': ((1,1,0),(0,0,0,0)),
    'SARIMA(1,1,0)(1,0,0,12)': ((1,1,0),(1,0,0,12)),
}

def inflation_rates(index):
    if (index <= 0).any():
        raise ValueError('CPI index must be strictly positive.')
    return pd.DataFrame({'Index':index,'MoM (%)':100*(index/index.shift(1)-1),
                         'YoY (%)':100*(index/index.shift(12)-1),
                         'YoY rolling SD (12 months)':(100*(index/index.shift(12)-1)).rolling(12).std()})

def index_prediction(index, model, horizon):
    x=np.asarray(index,dtype=float)
    if not np.isfinite(x).all() or (x<=0).any() or horizon<1 or horizon>12:
        raise ValueError('Positive finite index and horizon of 1–12 months required.')
    if model=='Naive': return np.repeat(x[-1],horizon),None
    if model=='Seasonal naive (12)': return x[-12:][:horizon],None
    order,seasonal=INFLATION_MODELS[model]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fit=SARIMAX(np.log(x),order=order,seasonal_order=seasonal,trend='n',
                    enforce_stationarity=True,enforce_invertibility=True,concentrate_scale=True).fit(disp=False,maxiter=100)
        if not fit.mle_retvals.get('converged',False): raise ValueError('Maximum likelihood did not converge')
        pred=fit.get_forecast(horizon)
        point=np.exp(np.asarray(pred.predicted_mean))
        bounds=np.exp(np.asarray(pred.conf_int(alpha=.05)))
    if not np.isfinite(point).all() or not np.isfinite(bounds).all(): raise ValueError('Nonfinite forecast')
    return point,bounds

def inflation_evaluation(index, validation=12, test=12, horizon=6):
    if validation<3 or test<3 or len(index)-validation-test<48:
        raise ValueError('Need at least 48 initial months plus validation and test periods.')
    x=index.to_numpy(dtype=float); n=len(x); rows=[]; failures=[]; errors=[]
    def evaluate(model,start,end,split):
        local=[]
        for i in range(start,end):
            p=float(index_prediction(x[:i],model,1)[0][0])
            actual_yoy=100*(x[i]/x[i-12]-1); pred_yoy=100*(p/x[i-12]-1)
            local.append({'date':index.index[i], 'split':split,'model':model,'actual_index':x[i], 'forecast_index':p,'actual_yoy':actual_yoy,'forecast_yoy':pred_yoy})
        a=pd.DataFrame(local); delta=a.actual_yoy-a.forecast_yoy; di=a.actual_index-a.forecast_index
        score={'model':model,'split':split,'observations':len(a),'MAE YoY (pp)':float(abs(delta).mean()),'RMSE YoY (pp)':float(np.sqrt((delta**2).mean())),'MAE index':float(abs(di).mean())}
        return score,local
    for m in INFLATION_MODELS:
        try:
            score,local=evaluate(m,n-validation-test,n-test,'Validation'); rows.append(score);errors.extend(local)
        except Exception as e: failures.append(f'{m} validation excluded: {e}')
    if not rows: raise ValueError('All candidate models failed.')
    selected=min(rows,key=lambda r:r['MAE YoY (pp)'])['model']
    # Never choose another model based on test performance. Test uses new observations at each origin.
    for m in dict.fromkeys([selected,'Seasonal naive (12)']):
        try:
            score,local=evaluate(m,n-test,n,'Test');rows.append(score);errors.extend(local)
        except Exception as e: failures.append(f'{m} test unavailable: {e}')
    fc=pd.DataFrame()
    try:
        p,interval=index_prediction(x,selected,horizon)
        dates=pd.date_range(index.index[-1],periods=horizon+1,freq='MS')[1:]
        denom=x[-12:][:horizon]
        fc=pd.DataFrame({'date':dates,'index_forecast':p,'yoy_forecast':100*(p/denom-1)})
        if interval is not None:
            fc['index_lower_95'],fc['index_upper_95']=interval[:,0],interval[:,1]
            fc['yoy_lower_95']=100*(interval[:,0]/denom-1);fc['yoy_upper_95']=100*(interval[:,1]/denom-1)
    except Exception as e: failures.append(f'Selected model full-sample refit unavailable: {e}')
    return selected,pd.DataFrame(rows),pd.DataFrame(errors),fc,failures


def inflation_lab(df,frequency,name,unit):
    st.subheader('Inflation Intelligence Lab')
    st.caption('Monthly CPI index • seasonal dynamics • forecast evaluation in percentage points')
    if frequency!='Monthly' or 'cpi' not in name.lower() or 'index' not in unit.lower():
        st.info('Select Saved official data → India CPI general index (monthly, index points). The lab derives inflation directly from the index, not from an already calculated rate.')
        return
    try:
        y=regular_series(df,frequency); rates=inflation_rates(y)
    except ValueError as e: st.warning(str(e));return
    if len(y)<24: st.info('At least 24 monthly observations required.');return
    c=st.columns(3)
    c[0].metric('Latest derived YoY',f'{rates["YoY (%)"].iloc[-1]:.2f}%')
    c[1].metric('Latest derived MoM',f'{rates["MoM (%)"].iloc[-1]:.2f}%')
    vol=rates['YoY rolling SD (12 months)'].iloc[-1]
    c[2].metric('12-month inflation volatility',f'{vol:.2f} pp' if np.isfinite(vol) else 'N/A')
    st.caption('Inflation calculated from the selected index. Derived rates may differ from published rates due to rounding or linking methodology.')
    fig=go.Figure();fig.add_scatter(x=rates.index,y=rates['YoY (%)'],name='YoY inflation');fig.add_scatter(x=rates.index,y=rates['MoM (%)'],name='MoM inflation',visible='legendonly')
    fig.add_scatter(x=rates.index,y=rates['YoY rolling SD (12 months)'],name='Rolling standard deviation (pp)',visible='legendonly')
    fig.update_layout(template='plotly_white',yaxis_title='Percent / percentage points');st.plotly_chart(fig,use_container_width=True)
    st.download_button('Download derived inflation & volatility',rates.to_csv(index_label='date'),'inflation_metrics.csv','text/csv')
    st.markdown('**Seasonal decomposition (STL)**')
    dec=STL(np.log(y),period=12,robust=True).fit()
    parts=pd.DataFrame({'Trend':100*dec.trend,'Seasonal':100*dec.seasonal,'Residual':100*dec.resid})
    for col in parts:
        fig=px.line(parts,x=parts.index,y=col,title=col,template='plotly_white',labels={'x':'Month',col:'100 × log component'})
        st.plotly_chart(fig,use_container_width=True)
    st.caption('STL decomposes log CPI into trend, seasonal and residual components. This is descriptive, two-sided full-sample analysis and is not used as a forecasting input.')
    st.download_button('Download STL components',parts.to_csv(index_label='date'),'stl_components.csv','text/csv')
    st.markdown('**Seasonal forecast and independent chronological test**')
    if len(y)<54:st.info('At least 54 consecutive months are required for separate validation and test windows.');return
    maxwin=min(12,(len(y)-48)//2)
    val=st.slider('Model-selection months',3,maxwin,maxwin,key='infl_val') if maxwin>3 else 3
    test=st.slider('Independent test months',3,maxwin,maxwin,key='infl_test') if maxwin>3 else 3
    horizon=st.slider('Inflation forecast horizon (months)',1,12,6,key='infl_horizon')
    fingerprint=hashlib.sha256(y.to_csv().encode()).hexdigest()
    config=(fingerprint,val,test,horizon)
    st.caption('Candidates are fitted on log CPI with expanding windows. Validation MAE in YoY percentage points selects the model; the final test window is not used for selection. Each test forecast uses only information through the previous month.')
    if st.button('Run seasonal backtest & forecast',type='primary',key='infl_run'):
        with st.spinner('Estimating seasonal models and chronological test forecasts…'):
            try: st.session_state['inflation_run']=(config,inflation_evaluation(y,val,test,horizon))
            except Exception as e: st.error(f'Forecast failed: {e}')
    stored=st.session_state.get('inflation_run')
    if not stored or stored[0]!=config:return
    selected,scores,preds,fc,failures=stored[1]
    st.metric('Selected on validation only',selected)
    for msg in failures:st.warning(msg)
    st.dataframe(scores,hide_index=True,use_container_width=True)
    p=preds[(preds.model==selected)&(preds.split=='Test')]
    if not p.empty:
        f=go.Figure();f.add_scatter(x=p.date,y=p.actual_yoy,name='Actual YoY');f.add_scatter(x=p.date,y=p.forecast_yoy,name='One-step test forecast');f.update_layout(template='plotly_white',yaxis_title='YoY (%)');st.plotly_chart(f,use_container_width=True)
    if not fc.empty:
        f=go.Figure(); recent=rates.tail(36)
        f.add_scatter(x=recent.index,y=recent['YoY (%)'],name='Observed derived YoY');f.add_scatter(x=fc.date,y=fc.yoy_forecast,name='Forecast YoY',line={'dash':'dash'})
        if 'yoy_lower_95' in fc:
            f.add_scatter(x=fc.date,y=fc.yoy_upper_95,line={'width':0},showlegend=False);f.add_scatter(x=fc.date,y=fc.yoy_lower_95,line={'width':0},fill='tonexty',name='95% model prediction interval')
        f.update_layout(template='plotly_white',yaxis_title='YoY (%)');st.plotly_chart(f,use_container_width=True)
        st.dataframe(fc,hide_index=True,use_container_width=True);st.download_button('Download seasonal forecast',fc.to_csv(index=False),'seasonal_forecast.csv','text/csv')
    st.download_button('Download seasonal model scores',scores.to_csv(index=False),'seasonal_scores.csv','text/csv')
    st.download_button('Download rolling forecast errors',preds.to_csv(index=False),'seasonal_backtests.csv','text/csv')
    st.caption('Exponentiated log forecasts give conditional medians. Model intervals use the fitted parameters. The one-step evaluation uses revised historical data.')


# Monetary policy research: version 1.4, bundled official-export snapshot.
from statsmodels.tsa.api import VAR

def monetary_data():
    if 'active_snapshot' in st.session_state:
        return st.session_state['active_snapshot'].copy()
    p=Path(__file__).resolve().parent/'monetary_research_data.csv'
    if not p.exists(): raise FileNotFoundError('No research snapshot bundled. Open Data updates and upload a validated IMI snapshot or rebuild from official exports.')
    return read_snapshot(p)


def fit_monetary_var(data, order, maxlags=6, horizon=12, difference_growth=False, fixed_lag=None, diff_columns=None):
    # The order controls recursive orthogonalization, not structural identification.
    x=data[order].copy()
    diff_columns = [c for c in order if c!='repo_change'] if difference_growth else list(diff_columns or [])
    for c in diff_columns:
        x[c]=x[c].diff()
    x=x.rename(columns={c:'d_'+c for c in diff_columns})
    order=list(x.columns)
    x=x.dropna()
    if len(x)<60 or not x.index.equals(pd.date_range(x.index[0],x.index[-1],freq='MS')):
        raise ValueError('At least 60 consecutive common observations are required; internal gaps must be resolved first.')
    if (x.std()==0).any(): raise ValueError('Constant series cannot enter the VAR.')
    x=x.asfreq('MS')
    selection=VAR(x).select_order(maxlags=maxlags,trend='c')
    candidates=[]
    for q in range(1,maxlags+1):
        r=VAR(x).fit(q,trend='c')
        candidates.append({'Lag':q,'AIC (common IC sample)':selection.ics['aic'][q],'BIC (common IC sample)':selection.ics['bic'][q],'Stable':bool(r.is_stable()),'Whiteness p (18 lags)':r.test_whiteness(nlags=18,adjusted=True).pvalue})
    p=int(selection.selected_orders['bic']) if fixed_lag is None else int(fixed_lag)
    if p==0: raise ValueError('BIC selected zero lags; no dynamic VAR is supported by this specification. Use Manual lag selection to inspect a dynamic alternative, or change the window or transformation.')
    model=VAR(x).fit(p,trend='c')
    tests=[]
    for c in order:
        a=adfuller(x[c],autolag='AIC')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); k=kpss(x[c],regression='c',nlags='auto')
        tests.append({'Series':c,'ADF p':a[1],'KPSS p':k[1]})
    causal=[]
    for target in order:
        for cause in order:
            if cause==target: continue
            t=model.test_causality(target,[cause],kind='f')
            causal.append({'Predictor':cause,'Target':target,'F statistic':t.test_statistic,'p-value':t.pvalue})
    stable=bool(model.is_stable())
    whiteness=model.test_whiteness(nlags=18,adjusted=True).pvalue
    irf_rows=[]; fevd_rows=[]
    if stable:
        irf=model.irf(horizon).orth_irfs
        fevd=model.fevd(horizon).decomp
        for i,response in enumerate(order):
            for j,shock in enumerate(order):
                irf_rows.extend({'Month':h,'Response':response,'Shock':shock,'Response value':irf[h,i,j]} for h in range(horizon+1))
                fevd_rows.extend({'Horizon':h+1,'Response':response,'Shock':shock,'Share (%)':100*fevd[i,h,j]} for h in range(horizon))
    return x,p,stable,whiteness,pd.DataFrame(tests),pd.DataFrame(causal),pd.DataFrame(irf_rows),pd.DataFrame(fevd_rows),pd.DataFrame(candidates)

def monetary_lab():
    st.subheader('Monetary Policy Intelligence Lab')
    st.caption('Monthly official-export snapshot · RBI money stock and policy rates; MoSPI CPI and IIP. Coverage follows the active snapshot. No silent base-year splicing.')
    try: d=monetary_data()
    except (ValueError,OSError) as e: st.error(str(e)); return
    for col,key,unit in zip(st.columns(4),['repo_rate','cpi_yoy','real_repo_expost','money_multiplier_m3_m0'],['%','% YoY','pp','×']):
        s=d[key].dropna(); col.metric(key.replace('_',' ').title(),f'{s.iloc[-1]:.2f} {unit}' if len(s) else 'Unavailable'); col.caption(s.index[-1].strftime('%b %Y') if len(s) else 'No observations')
    st.caption('Ex-post real repo = nominal repo minus trailing CPI inflation, not the expected real policy rate. Monetary stocks are in ₹ crore.')
    st.plotly_chart(px.line(d[['repo_rate','cpi_yoy','real_repo_expost']],labels={'value':'% / pp','date':'Month','variable':'Series'},title='Policy rate, headline inflation and ex-post real repo',template='plotly_white'),use_container_width=True)
    st.plotly_chart(px.line(d[['m0','m1','m3']]/100000,labels={'value':'₹ lakh crore','date':'Month','variable':'Aggregate'},title='Monetary aggregates',template='plotly_white'),use_container_width=True)
    st.plotly_chart(px.line(d[['money_multiplier_m3_m0','m3_yoy']],facet_row='variable',labels={'date':'Month'},title='Money multiplier and M3 growth (separate scales)',template='plotly_white').update_yaxes(matches=None),use_container_width=True)
    st.caption('The RBI export reports merger-adjusted M3 separately for part of 2023–25. The baseline uses unadjusted M3; the merger and COVID-19 may distort inference. No merger adjustment or pandemic intervention is imposed.')
    st.plotly_chart(px.line(d[['repo_rate','sdf_rate','msf_rate','reverse_repo_rate','crr','slr']],labels={'value':'%','date':'Month'},title='Policy instruments (SDF introduced in 2022)',template='plotly_white'),use_container_width=True)
    st.markdown('**Industrial production: separate base-year series**')
    st.plotly_chart(px.line(d[['iip_old','iip_new']],facet_row='variable',labels={'date':'Month','value':'Index points'},title='IIP — 2011–12 and 2022–23 bases',template='plotly_white').update_yaxes(matches=None),use_container_width=True)
    st.caption('New-base IIP is not used for the VAR. Old-base IIP is used to derive annual growth; check active coverage and gaps.')
    st.download_button('Download monetary research dataset',d.to_csv(index_label='date'),'monetary_research_data.csv','text/csv')
    st.divider(); st.markdown('### Exploratory VAR and monetary transmission')
    st.caption('Default variables: IIP YoY growth, CPI YoY inflation, month-to-month repo-rate change (percentage points), and M3 YoY growth. BIC selects lag order, including zero. All models use a common contiguous monthly sample.')
    order=st.multiselect('Recursive ordering (select in desired order)',['iip_old_yoy','cpi_yoy','repo_change','m3_yoy'],default=['iip_old_yoy','cpi_yoy','repo_change','m3_yoy'],key='mon_order')
    if len(order)<2: st.info('Select at least two variables.'); return
    common=d[order].dropna()
    if len(common)<60: st.warning('At least 60 common observations required.'); return
    start=st.selectbox('Sample start',list(common.index),index=0,format_func=lambda x:x.strftime('%Y-%m'),key='mon_start')
    end=st.selectbox('Sample end',list(common.index[common.index>=start]),index=len(common.index[common.index>=start])-1,format_func=lambda x:x.strftime('%Y-%m'),key='mon_end')
    diff_cols=st.multiselect('Additional first differences (optional)',[c for c in order if c!='repo_change'],default=[],key='mon_diff_cols')
    lag=st.slider('Maximum VAR lag for comparison',1,6,6,key='mon_lag'); horizon=st.slider('Response horizon (months)',6,24,12,key='mon_horizon')
    method=st.radio('Lag selection',['BIC automatic','Manual'],horizontal=True,key='mon_method')
    fixed=st.selectbox('Manual lag order',list(range(1,lag+1)),index=min(2,lag-1),key='mon_fixed') if method=='Manual' else None
    st.caption('A d_ prefix denotes a first difference of the named series. Differencing inflation measures its monthly change, not the price level. The adjusted Portmanteau test uses a fixed 18-lag horizon.')
    st.caption('Granger tests are predictive, not causal. Orthogonalized responses depend on the selected ordering and use one-standard-deviation innovations, not a calibrated 100-bp policy shock. Stationarity and residual diagnostics must be assessed before interpreting results.')
    if st.button('Estimate VAR',type='primary',key='mon_run'):
        try:
            x,p,stable,white,tests,causal,irf,fevd,candidates=fit_monetary_var(d.loc[start:end],order,lag,horizon,fixed_lag=fixed,diff_columns=diff_cols)
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as e: st.warning(f'VAR not estimated: {e}'); return
        a,b,c=st.columns(3); a.metric('Common observations',len(x)); b.metric('Selected lag order',p); c.metric('Stable VAR','Yes' if stable else 'No')
        st.caption(f'{x.index[0]:%Y-%m} to {x.index[-1]:%Y-%m} · Residual whiteness test p = {white:.4f}')
        st.markdown('**Lag sensitivity — information criteria on a common sample; diagnostics on full available sample for each lag**')
        st.dataframe(candidates,hide_index=True,use_container_width=True)
        st.download_button('Download lag sensitivity',candidates.to_csv(index=False),'var_lag_sensitivity.csv','text/csv')
        st.dataframe(tests,hide_index=True,use_container_width=True)
        if ((tests['ADF p']>=.05)|(tests['KPSS p']<.05)).any(): st.warning('At least one series has weak or conflicting stationarity evidence. Treat VAR results as exploratory; consider transformations, structural breaks or a cointegration framework.')
        if white<.05: st.warning('Residual whiteness rejected; lag specification or omitted dynamics may be inadequate.')
        st.markdown('**Pairwise conditional Granger tests (unadjusted p-values)**'); st.dataframe(causal,hide_index=True,use_container_width=True)
        if not stable: st.warning('Unstable VAR: impulse responses and variance decomposition suppressed.'); return
        shock='repo_change' if 'repo_change' in x.columns else x.columns[0]
        st.plotly_chart(px.line(irf[irf.Shock==shock],x='Month',y='Response value',facet_row='Response',title=f'Orthogonalized response to {shock} innovation (point estimates)',template='plotly_white').update_yaxes(matches=None),use_container_width=True)
        st.plotly_chart(px.bar(fevd[fevd.Horizon==horizon],x='Response',y='Share (%)',color='Shock',title=f'Forecast error variance decomposition at {horizon} months',template='plotly_white'),use_container_width=True)
        st.download_button('Download Granger tests',causal.to_csv(index=False),'granger_tests.csv','text/csv'); st.download_button('Download impulse responses',irf.to_csv(index=False),'var_irf.csv','text/csv'); st.download_button('Download variance decomposition',fevd.to_csv(index=False),'var_fevd.csv','text/csv')
    st.caption('Impulse responses are shown without confidence bands.')


from statsmodels.tsa.vector_ar.vecm import VECM, select_order as vecm_select_order, select_coint_rank, coint_johansen

def long_run_data(d, columns):
    x=d[columns].dropna().copy()
    if len(x)<60 or not x.index.equals(pd.date_range(x.index[0],x.index[-1],freq='MS')):
        raise ValueError('Require at least 60 consecutive common months; no gap filling is performed.')
    if (x<=0).any().any(): raise ValueError('Log levels require strictly positive observations.')
    return np.log(x).rename(columns=lambda c:'ln_'+c).asfreq('MS')

def integration_screen(x):
    rows=[]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for c in x:
            s=x[c]; ds=s.diff().dropna()
            ac=adfuller(s,regression='c',autolag='AIC')[1]; kc=kpss(s,regression='c',nlags='auto')[1]
            at=adfuller(s,regression='ct',autolag='AIC')[1]; kt=kpss(s,regression='ct',nlags='auto')[1]
            ad=adfuller(ds,regression='c',autolag='AIC')[1]; kd=kpss(ds,regression='c',nlags='auto')[1]
            compatible=ac>=.05 and kc<.05 and at>=.05 and ad<.05 and kd>=.05
            rows.append({'Series':c,'Level ADF (c)':ac,'Level KPSS (c)':kc,'Level ADF (ct)':at,'Level KPSS (ct)':kt,'Difference ADF (c)':ad,'Difference KPSS (c)':kd,'Screen consistent with I(1)':compatible})
    return pd.DataFrame(rows)

def rank_sensitivity(x,maxdiff=6):
    sel=vecm_select_order(x,maxlags=maxdiff,deterministic='co')
    rows=[]
    for q in range(maxdiff+1):
        tr=select_coint_rank(x,0,q,method='trace',signif=.05).rank
        mx=select_coint_rank(x,0,q,method='maxeig',signif=.05).rank
        rows.append({'Lagged differences':q,'Equivalent levels VAR lag':q+1,'Trace rank':tr,'Max-eigen rank':mx,'AIC':sel.ics['aic'][q],'BIC':sel.ics['bic'][q]})
    return pd.DataFrame(rows),int(sel.bic)

def cointegration_lab():
    st.subheader('Long-run monetary relationships — Johansen & VECM')
    st.caption('Exploratory log-level analysis. RBI M3 is nominal and unadjusted for the 2023 merger; IIP is the older base series, with seasonality and breaks not explicitly modelled. Results are not a structural money-demand equation.')
    try: d=monetary_data()
    except (ValueError,OSError) as e: st.error(str(e)); return
    cols=st.multiselect('Positive level variables (natural logs)',['cpi_index','m3','iip_old'],default=['cpi_index','m3'],key='lr_cols')
    if len(cols)<2: st.info('Select at least two variables.'); return
    try: x0=long_run_data(d,cols)
    except ValueError as e: st.warning(str(e)); return
    dates=list(x0.index)
    a=st.selectbox('Long-run sample start',dates,format_func=lambda t:t.strftime('%Y-%m'),key='lr_start')
    choices=[t for t in dates if t>=a]
    b=st.selectbox('Long-run sample end',choices,index=len(choices)-1,format_func=lambda t:t.strftime('%Y-%m'),key='lr_end')
    maxdiff=st.slider('Maximum lagged differences',1,6,6,key='lr_max')
    mode=st.radio('Long-run lag selection',['BIC automatic','Manual'],horizontal=True,key='lr_mode')
    qmanual=st.slider('Manual lagged differences',0,maxdiff,min(3,maxdiff),key='lr_manual') if mode=='Manual' else None
    override=st.checkbox('Allow exploratory VECM despite an inconclusive integration screen',value=False,key='lr_override')
    st.caption('Fixed deterministic specification: Johansen constant case (det_order=0); VECM unrestricted intercept (co). Rank selection uses trace test at 5%, with maximum-eigenvalue results as a sensitivity check. No seasonal dummies or structural-break adjustment in this version.')
    if not st.button('Run Johansen and VECM',type='primary',key='lr_run'): return
    try:
        x=long_run_data(d.loc[a:b],cols)
        screen=integration_screen(x); ranks,bic=rank_sensitivity(x,maxdiff)
        q=bic if qmanual is None else qmanual
        j=coint_johansen(x,0,q)
        r=int(ranks.loc[ranks['Lagged differences']==q,'Trace rank'].iloc[0])
        mx=int(ranks.loc[ranks['Lagged differences']==q,'Max-eigen rank'].iloc[0])
        table=pd.DataFrame({'Null rank at most / max-eigen null rank':range(len(cols)),'Trace statistic':j.lr1,'Trace critical 5%':j.cvt[:,1],'Max-eigen statistic':j.lr2,'Max-eigen critical 5%':j.cvm[:,1]})
        m=st.columns(3); m[0].metric('Monthly observations',len(x)); m[1].metric('Lagged differences',q); m[2].metric('Trace rank',r)
        st.markdown('**Integration screening — level and first difference**'); st.dataframe(screen,hide_index=True,use_container_width=True)
        st.caption('c = intercept; ct = intercept and trend. Tests are evidence, not proof of integration order. A trend-stationary level is not an I(1) series; a marginal or conflicting result requires further investigation. KPSS probabilities can be bounded.')
        st.markdown('**Rank and lag sensitivity**'); st.dataframe(ranks,hide_index=True,use_container_width=True)
        st.dataframe(table,hide_index=True,use_container_width=True)
        st.download_button('Download integration tests',screen.to_csv(index=False),'integration_screen.csv','text/csv',key='lr_dl1')
        st.download_button('Download rank sensitivity',ranks.to_csv(index=False),'rank_sensitivity.csv','text/csv',key='lr_dl2')
        if ranks['Trace rank'].nunique()>1 or r!=mx: st.warning('Cointegration rank is sensitive to lag choice or test statistic; do not treat the selected rank as robust.')
        if not screen['Screen consistent with I(1)'].all():
            st.warning('At least one variable lacks consistent I(1) evidence. Standard cointegration interpretation is not established.')
            if not override: return
        if r==0 or r==len(cols):
            st.info('No reduced-rank VECM fitted: rank zero suggests a differenced VAR; full rank suggests a stationary levels system under the test assumptions. Recheck integration and specification before choosing a model.'); return
        fit=VECM(x,k_ar_diff=q,coint_rank=r,deterministic='co').fit()
        white=fit.test_whiteness(nlags=18,adjusted=True).pvalue
        st.metric('Residual whiteness p (18 lags)',f'{white:.6g}')
        if white<.05: st.warning('Residual serial correlation detected. Coefficients are exploratory and should not be used for policy inference.')
        names=list(x.columns); rel=[f'CE{i+1}' for i in range(r)]
        beta=pd.DataFrame(fit.beta,index=names,columns=rel); alpha=pd.DataFrame(fit.alpha,index=names,columns=rel)
        st.markdown('**Cointegrating vectors (β; normalized by statsmodels)**'); st.dataframe(beta,use_container_width=True)
        st.markdown('**Adjustment coefficients (α)**'); st.dataframe(alpha,use_container_width=True)
        st.markdown('**Adjustment coefficient p-values (asymptotic, unadjusted)**'); st.dataframe(pd.DataFrame(fit.pvalues_alpha,index=names,columns=rel),use_container_width=True)
        ect=x@beta; st.plotly_chart(px.line(ect,title='Estimated cointegrating combinations (β′y)',template='plotly_white',labels={'value':'Log-level combination','date':'Month'}),use_container_width=True)
        st.download_button('Download beta',beta.to_csv(),'vecm_beta.csv','text/csv',key='lr_dl3'); st.download_button('Download alpha',alpha.to_csv(),'vecm_alpha.csv','text/csv',key='lr_dl4')
        st.caption('Alpha measures adjustment to the normalized disequilibrium, not a causal effect. With more than one vector the basis is not uniquely identified. Rank tests use conventional critical values without break or seasonal adjustments. No out-of-sample evaluation in this module.')
    except (ValueError,RuntimeError,np.linalg.LinAlgError,ZeroDivisionError) as e: st.warning(f'Long-run model not estimated: {e}')


def policy_reaction_data(d, trend_window=36, release_lag=2, target=4.0):
    """Retrospective monthly data; one-sided seasonal trend; no future periods."""
    y=np.log(d['iip_old'].where(d['iip_old']>0))
    gap=pd.Series(np.nan,index=d.index,name='iip_gap')
    for i in range(trend_window,len(y)):
        past=y.iloc[i-trend_window:i]
        if past.isna().any() or pd.isna(y.iloc[i]): continue
        months=past.index.month.to_numpy()
        X=np.column_stack([np.ones(trend_window),np.arange(trend_window), *[(months==m).astype(float) for m in range(2,13)]])
        b=np.linalg.lstsq(X,past.to_numpy(),rcond=None)[0]
        row=np.array([1,trend_window,*[int(y.index[i].month==m) for m in range(2,13)]])
        gap.iloc[i]=100*(y.iloc[i]-row@b)
    out=pd.DataFrame({'repo':d.repo_rate,'repo_lag':d.repo_rate.shift(1),'inflation':d.cpi_yoy.shift(release_lag),'iip_gap':gap.shift(release_lag)})
    out['inflation_gap']=out.inflation-target
    return out


def estimate_policy_reaction(x, smooth=True, hac_lags=12):
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import acorr_ljungbox
    cols=['inflation_gap','iip_gap']+(['repo_lag'] if smooth else [])
    z=x[['repo']+cols].dropna()
    if len(z)<36 or not z.index.equals(pd.date_range(z.index[0],z.index[-1],freq='MS')):
        raise ValueError('At least 36 consecutive complete monthly observations are required.')
    X=sm.add_constant(z[cols],has_constant='add')
    if np.linalg.matrix_rank(X.to_numpy())<X.shape[1]: raise ValueError('Regressors are collinear.')
    fit=sm.OLS(z.repo,X).fit(cov_type='HAC',cov_kwds={'maxlags':min(hac_lags,len(z)//4),'use_correction':True})
    ci=fit.conf_int(); table=pd.DataFrame({'Coefficient':fit.params,'HAC SE':fit.bse,'p-value':fit.pvalues,'95% lower':ci.iloc[:,0],'95% upper':ci.iloc[:,1]})
    pred=pd.DataFrame({'Actual repo':z.repo,'Fitted repo':fit.fittedvalues,'Residual':fit.resid})
    lb=acorr_ljungbox(fit.resid,lags=[12],return_df=True).iloc[0]['lb_pvalue']
    return fit,table,pred,float(lb)


def taylor_lab():
    st.subheader('Monetary policy reaction function — Taylor rule')
    st.caption('Exploratory, retrospective monthly analysis of revised observations. IIP is an industrial activity proxy, not a GDP output gap. Lagged predictors approximate publication delays; actual release vintages and MPC meeting dates are not reconstructed.')
    try: d=monetary_data()
    except (ValueError,OSError) as e: st.error(str(e)); return
    c=st.columns(3)
    target=c[0].number_input('Illustrative inflation target (%)',0.0,10.0,4.0,0.25,key='tr_target')
    neutral=c[1].number_input('Assumed neutral real rate (%)',-2.0,8.0,1.0,0.25,key='tr_neutral')
    window=c[2].selectbox('Trailing trend months',[36,48,60],index=0,key='tr_window')
    lag=st.slider('Assumed data availability lag (months)',1,3,2,key='tr_lag')
    c=st.columns(2)
    a_pi=c[0].number_input('Benchmark inflation-gap weight',0.0,3.0,0.5,0.1,key='tr_api')
    a_y=c[1].number_input('Benchmark activity-gap weight',0.0,3.0,0.5,0.1,key='tr_ay')
    x=policy_reaction_data(d,window,lag,target)
    x['Benchmark repo']=neutral+x.inflation+a_pi*x.inflation_gap+a_y*x.iip_gap
    available=x.dropna(); dates=list(available.index)
    if len(dates)<36: st.warning('Insufficient overlapping data.'); return
    default=next((i for i,t in enumerate(dates) if t>=pd.Timestamp('2016-10-01')),0)
    a=st.selectbox('Reaction-function sample start',dates,index=default,format_func=lambda t:t.strftime('%Y-%m'),key='tr_start')
    ends=[t for t in dates if t>=a]
    b=st.selectbox('Reaction-function sample end',ends,index=len(ends)-1,format_func=lambda t:t.strftime('%Y-%m'),key='tr_end')
    sample=x.loc[a:b]
    st.latex(r'i_t^*=r^*+\pi_{t-k}+a_\pi(\pi_{t-k}-\pi^*)+a_y\widetilde y_{t-k}')
    st.plotly_chart(px.line(sample[['repo','Benchmark repo']].rename(columns={'repo':'Actual repo'}),template='plotly_white',labels={'value':'Percent','date':'Month'},title='Actual policy rate versus illustrative rule'),use_container_width=True)
    st.caption('The benchmark uses your chosen neutral rate, inflation target and response coefficients.')
    st.plotly_chart(px.line(sample[['iip_gap']],template='plotly_white',title='Lagged industrial activity gap (%)'),use_container_width=True)
    smooth=st.checkbox('Include interest-rate smoothing (lagged repo)',value=True,key='tr_smooth')
    hac=st.slider('HAC covariance maximum lag',1,18,12,key='tr_hac')
    if not st.button('Estimate reaction function',type='primary',key='tr_run'): return
    try:
        fit,table,pred,lb=estimate_policy_reaction(sample,smooth,hac)
        c=st.columns(3); c[0].metric('Monthly observations',int(fit.nobs)); c[1].metric('R² (in sample)',f'{fit.rsquared:.3f}'); c[2].metric('Residual Ljung–Box p (12)',f'{lb:.4g}')
        st.dataframe(table.style.format({'Coefficient':'{:.4f}','HAC SE':'{:.4f}','p-value':'{:.4g}','95% lower':'{:.4f}','95% upper':'{:.4f}'}),use_container_width=True)
        st.plotly_chart(px.line(pred[['Actual repo','Fitted repo']],template='plotly_white',title='Actual and in-sample fitted repo rate',labels={'value':'Percent'}),use_container_width=True)
        if smooth:
            rho=float(fit.params['repo_lag'])
            st.write(f'Estimated smoothing coefficient ρ = {rho:.4f}.')
            if abs(rho)<1 and abs(1-rho)>0.05:
                st.write({'Implied long-run inflation-gap coefficient':float(fit.params['inflation_gap']/(1-rho)),'Implied long-run activity-gap coefficient':float(fit.params['iip_gap']/(1-rho))})
                st.caption('Implied point estimates only; no long-run standard errors. They depend on dynamic stability and valid specification.')
            else: st.warning('Smoothing coefficient is too close to unity or unstable; long-run multipliers suppressed.')
        if lb<.05: st.warning('Residual serial correlation detected. HAC errors do not repair a misspecified model.')
        st.caption('The regression describes historical policy-rate movements. Endogeneity, persistence, data revisions and non-meeting months affect interpretation. R² measures in-sample fit.')
        st.download_button('Download policy regression',table.to_csv(),'policy_reaction_coefficients.csv','text/csv',key='tr_dl1')
        st.download_button('Download policy research data',sample.join(pred[['Fitted repo','Residual']]).to_csv(index_label='date'),'policy_reaction_data.csv','text/csv',key='tr_dl2')
    except (ValueError,RuntimeError,np.linalg.LinAlgError) as e: st.warning(f'Reaction function not estimated: {e}')


# Machine learning lab (v1.7): fixed candidates, release-lag aware rolling evaluation.
def ml_design(d, release_lag=2, include_iip=False):
    if release_lag not in (2,3): raise ValueError('Release lag must be 2 or 3 months.')
    d=d.copy().sort_index()
    if not d.index.equals(pd.date_range(d.index[0],d.index[-1],freq='MS')):
        raise ValueError('Monthly observations must be consecutive and unique.')
    y=d['cpi_yoy'].astype(float)
    # One extra target month; no future observed economic values are inserted.
    idx=pd.date_range(d.index[0],d.index[-1]+pd.offsets.MonthBegin(1),freq='MS')
    y=y.reindex(idx); d=d.reindex(idx)
    x=pd.DataFrame(index=idx)
    for k in sorted(set([release_lag,release_lag+1,release_lag+3,12])):
        x[f'inflation_lag_{k}']=y.shift(k)
    x['inflation_mean_3']=y.shift(release_lag).rolling(3).mean()
    x['m3_growth_available']=d.m3_yoy.shift(release_lag)
    x['repo_rate_available']=d.repo_rate.shift(1)
    if include_iip: x['iip_growth_available']=d.iip_old_yoy.shift(release_lag)
    x['month_sin']=np.sin(2*np.pi*idx.month/12)
    x['month_cos']=np.cos(2*np.pi*idx.month/12)
    return y,x.replace([np.inf,-np.inf],np.nan)


def ml_candidates():
    from sklearn.linear_model import LinearRegression,Ridge
    from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {'OLS':LinearRegression(), 'Ridge':make_pipeline(StandardScaler(),Ridge(alpha=10.0)),
            'Random Forest':RandomForestRegressor(n_estimators=120,max_depth=4,min_samples_leaf=5,random_state=42,n_jobs=1),
            'Gradient Boosting':GradientBoostingRegressor(n_estimators=100,learning_rate=.03,max_depth=2,min_samples_leaf=5,loss='squared_error',random_state=42)}


def ml_at_origin(y,x,t,release_lag,model_names):
    cutoff=t-pd.DateOffset(months=release_lag)
    observed=y.loc[:cutoff].dropna()
    train=x.loc[:cutoff].join(y.rename('target')).dropna()
    if len(train)<48 or len(observed)<48: raise ValueError('At least 48 available complete training rows are required.')
    if observed.index[-1]!=cutoff or not observed.index.equals(pd.date_range(observed.index[0],cutoff,freq='MS')):
        raise ValueError('Historical inflation must be consecutive through the assumed availability cutoff.')
    if x.loc[t].isna().any(): raise ValueError('Forecast features unavailable at this origin.')
    results={}; estimators=ml_candidates()
    for name in model_names:
        if name=='Persistence': results[name]=float(observed.iloc[-1])
        elif name=='ARIMA(1,1,0)':
            from statsmodels.tsa.arima.model import ARIMA
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                fit=ARIMA(observed.asfreq('MS'),order=(1,1,0)).fit()
            if not fit.mle_retvals.get('converged',True): raise ValueError('ARIMA failed to converge at '+t.strftime('%Y-%m'))
            results[name]=float(fit.forecast(steps=release_lag).iloc[-1])
        else:
            model=estimators[name]; model.fit(train[x.columns],train.target)
            results[name]=float(model.predict(x.loc[[t]])[0])
    if not np.isfinite(list(results.values())).all(): raise ValueError('Non-finite forecast produced.')
    return results,len(train),cutoff


def ml_evaluate(d,validation=12,test=12,release_lag=2,include_iip=False,match_iip_sample=False):
    y,x=ml_design(d,release_lag,include_iip)
    if match_iip_sample:
        _, x_iip=ml_design(d,release_lag,True)
        # Restrict both supervised training and evaluation to identical feature support.
        x=x.where(x_iip.notna().all(axis=1),axis=0)
    names=['Persistence','ARIMA(1,1,0)','OLS','Ridge','Random Forest','Gradient Boosting']
    eligible=x.dropna().index.intersection(y.dropna().index)
    if len(eligible)<validation+test+48+release_lag: raise ValueError('Insufficient complete months for the requested evaluation.')
    # Holdout targets are excluded from validation, including targets that would not yet
    # have been released at the first test origin. Leave a release-lag embargo.
    test_dates=eligible[-test:]; first=test_dates[0]
    val_candidates=eligible[eligible<=first-pd.DateOffset(months=release_lag)]
    val_dates=val_candidates[-validation:]
    if len(val_dates)!=validation: raise ValueError('Insufficient validation observations.')
    for dates in (val_dates,test_dates):
        if not dates.equals(pd.date_range(dates[0],dates[-1],freq='MS')): raise ValueError('Evaluation requires consecutive complete target months.')
    rows=[]
    for split,dates in [('Validation',val_dates),('Test',test_dates)]:
        for t in dates:
            pred,n,cutoff=ml_at_origin(y,x,t,release_lag,names)
            for name,value in pred.items(): rows.append({'date':t,'split':split,'model':name,'actual':float(y.loc[t]),'prediction':value,'training_rows':n,'target_available_through':cutoff})
    preds=pd.DataFrame(rows); preds['error']=preds.actual-preds.prediction
    scores=preds.groupby(['split','model'],sort=False).error.agg(observations='size',MAE=lambda e:np.abs(e).mean(),RMSE=lambda e:np.sqrt(np.mean(e**2)),Bias='mean').reset_index()
    scores=scores.sort_values(['split','MAE'],ascending=[False,True]).reset_index(drop=True)
    winner=scores[scores.split=='Validation'].iloc[0].model
    future=x.dropna().index[x.dropna().index>y.dropna().index[-1]]
    outlook=pd.DataFrame()
    if len(future):
        t=future[0]; pred,n,cutoff=ml_at_origin(y,x,t,release_lag,names)
        outlook=pd.DataFrame([{'target_month':t,'assumed_origin_month':t-pd.DateOffset(months=1),'target_available_through':cutoff,'model':k,'forecast_yoy':v} for k,v in pred.items()])
    return scores,preds,winner,outlook


def machine_learning_lab():
    st.subheader('Machine learning forecasting — monthly CPI inflation')
    st.caption('Forecast target: headline CPI year-on-year inflation (%). At the end of month t−1, assume CPI and M3 (and optional IIP) are available through t−2 or t−3, and repo through t−1. This is a retrospective pseudo-real-time exercise using revised data, not actual release vintages.')
    try:
        import sklearn
        d=monetary_data()
    except ImportError:
        st.info('Install scikit-learn using the current Start_IMI.pyw or requirements.txt.'); return
    except (ValueError,OSError) as e: st.error(str(e)); return
    c=st.columns(3)
    validation=c[0].selectbox('ML validation months',[6,12,18],index=1,key='ml_val')
    test=c[1].selectbox('ML test months',[6,12,18],index=1,key='ml_test')
    lag=c[2].selectbox('Assumed CPI/M3/IIP release lag relative to target',[2,3],key='ml_lag')
    iip=st.checkbox('Include old-base IIP growth (shortens sample)',value=False,key='ml_iip')
    matched=st.checkbox('Match IIP sample in both configurations',value=False,key='ml_match',help='Enable for both runs, with and without IIP, to use the same eligible training and evaluation rows.')
    st.caption('Fixed hyperparameters; no test-set tuning. Each model is refitted at each origin on the same available supervised rows (ARIMA uses available inflation history). Selection is based on validation MAE, with a release-lag embargo before the test. All candidate test scores are reported; do not reselect on test scores.')
    if st.button('Run ML backtest & forecast',type='primary',key='ml_run'):
        try:
            with st.spinner('Estimating six candidate models across historical forecast origins…'):
                result=ml_evaluate(d,validation,test,lag,iip,matched)
            st.session_state['ml_v17_result']=(result,(validation,test,lag,iip,matched))
        except Exception as e: st.error(f'ML evaluation could not complete: {e}'); return
    stored=st.session_state.get('ml_v17_result')
    if not stored or stored[1]!=(validation,test,lag,iip,matched): return
    scores,preds,winner,outlook=stored[0]
    periods=preds.groupby('split').date.agg(['min','max']).reset_index()
    st.caption('Evaluation windows · '+ ' · '.join(f'{r.split}: {r.min:%Y-%m} to {r.max:%Y-%m}' for r in periods.itertuples(index=False)) + (' · Matched IIP support' if matched else ' · Native sample'))
    q=scores[(scores.split=='Test')&(scores.model==winner)].iloc[0]
    b=scores[(scores.split=='Test')&(scores.model=='Persistence')].iloc[0]
    c=st.columns(3);c[0].metric('Selected on validation',winner);c[1].metric('Test MAE (pp)',f'{q.MAE:.4f}');c[2].metric('Test RMSE (pp)',f'{q.RMSE:.4f}')
    if b.MAE>0: st.write(f'Test MAE reduction versus persistence: {100*(1-q.MAE/b.MAE):.2f}% (negative means worse).')
    st.dataframe(scores.round(5),hide_index=True,use_container_width=True)
    p=preds[(preds.split=='Test')&(preds.model==winner)]; bench=preds[(preds.split=='Test')&(preds.model=='Persistence')]
    f=go.Figure();f.add_scatter(x=p.date,y=p.actual,name='Actual');f.add_scatter(x=p.date,y=p.prediction,name=winner);f.add_scatter(x=bench.date,y=bench.prediction,name='Persistence',line={'dash':'dash'});f.update_layout(template='plotly_white',yaxis_title='YoY inflation (%)',title='Rolling test forecasts');st.plotly_chart(f,use_container_width=True)
    st.plotly_chart(px.bar(scores,x='model',y='MAE',color='split',barmode='group',template='plotly_white',title='Forecast error comparison (pp)'),use_container_width=True)
    if len(outlook):
        st.markdown('**Next target after active CPI snapshot**');st.dataframe(outlook.round(4),hide_index=True,use_container_width=True)
        st.download_button('Download next-target forecasts',outlook.to_csv(index=False),'ml_next_target.csv','text/csv',key='ml_dl_next')
    else: st.info('No post-snapshot forecast with complete predictors. IIP coverage may restrict availability.')
    st.download_button('Download ML scores',scores.to_csv(index=False),'ml_scores.csv','text/csv',key='ml_dl_scores')
    st.download_button('Download ML predictions',preds.to_csv(index=False),'ml_predictions.csv','text/csv',key='ml_dl_predictions')
    st.warning('One target-month forecast per origin; no multi-step claim or prediction intervals. Small samples, revised data, assumed release lags and the M3 merger break limit inference. Repeatedly inspecting test results compromises their independence. No causal interpretation of model coefficients or forecast skill.')


# Portfolio dashboard and batch WDI refresh (v1.8).
# No silent mutation of the RBI/MoSPI snapshot or local official library.
OVERVIEW_METRICS = [
    ('CPI inflation','cpi_yoy','% YoY',1,'MoSPI index; own calculation'),
    ('Policy repo rate','repo_rate','%',1,'RBI; month-end'),
    ('Ex-post real repo','real_repo_expost','pp',1,'Repo minus trailing inflation'),
    ('Broad money growth','m3_yoy','% YoY',1,'RBI; unadjusted M3'),
    ('Money multiplier','money_multiplier_m3_m0','×',1,'M3 / reserve money'),
    ('Industrial production','iip_new','index',1,'MoSPI; 2022–23 = 100'),
]

def overview_rows(d):
    rows=[]
    for label,col,unit,scale,source in OVERVIEW_METRICS:
        x=d[col].dropna()/scale
        if not len(x): continue
        t=x.index[-1]; prior=x.get(t-pd.DateOffset(months=1),np.nan)
        rows.append({'Indicator':label,'Column':col,'Value':float(x.iloc[-1]),'Unit':unit,'Period':t,'Monthly change':float(x.iloc[-1]-prior),'Source':source})
    return pd.DataFrame(rows)


# v2.1: public landing page. Only public WDI observations enter the shared cache.
PUBLIC_INDICATORS = (
    'GDP growth', 'CPI inflation', 'Broad money growth', 'Exchange rate',
    'Current account', 'Unemployment', 'Investment', 'Private sector credit',
)


def public_annual_data(names=PUBLIC_INDICATORS, fetch=None):
    """Independent requests preserve partial results when an indicator is unavailable."""
    from concurrent.futures import ThreadPoolExecutor
    fetch=fetch or fetch_indicator
    def one(name):
        try:
            df,status,stamp=fetch(name,refresh=True)
            df=df[['date','value']].copy().dropna().sort_values('date')
            df=df[np.isfinite(df.value)]
            if df.empty: raise ValueError('No usable observations')
            return name,{'data':df,'status':status,'stamp':stamp,'error':None}
        except Exception as exc:
            return name,{'data':None,'status':'Unavailable','stamp':None,'error':str(exc)}
    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(pool.map(one,names))


def annual_summary(records):
    rows=[]
    for name,rec in records.items():
        code,sector,unit,definition=INDICATORS[name]
        df=rec['data']; row={'Indicator':name,'Sector':sector,'Unit':unit,'Year':None,'Value':None,'Previous year change':None,'Retrieved UTC':rec['stamp'],'Status':rec['status'],'Source':f'https://data.worldbank.org/indicator/{code}?locations=IN'}
        if df is not None:
            last=df.iloc[-1]; year=int(last.date.year)
            prior=df[df.date.dt.year==year-1]
            row.update({'Year':year,'Value':float(last.value),'Previous year change':float(last.value-prior.iloc[-1].value) if not prior.empty else None})
        rows.append(row)
    return pd.DataFrame(rows)


def goto_workspace(name):
    st.session_state['workspace']=name


@st.cache_data(ttl=3600, show_spinner=False)
def homepage_cpi():
    return latest_bulletin()


def public_cpi_lab():
    st.subheader('CPI forecast lab')
    st.write('How well does a recent price trend predict the all-India consumer price index?')
    try:
        observations, source = homepage_cpi()
    except (ValueError, requests.RequestException):
        st.warning('The CPI bulletin is currently unavailable.')
        return
    y = observations['CPI (2024=100)'].sort_index()
    # Use the most recent contiguous monthly history.
    gaps = np.flatnonzero(np.diff(y.index.asi8) != 1)
    if gaps.size:
        y = y.iloc[gaps[-1] + 1:]
    if len(y) < 10:
        st.info('The bulletin has fewer than ten consecutive monthly observations.')
        return
    horizon = st.slider('Forecast horizon (months)', 1, min(6, len(y)-7), 3)
    st.caption(f'Combined CPI, 2024 = 100 · {y.index[0].strftime("%b %Y")} to {y.index[-1].strftime("%b %Y")} · Latest observation: {observations.iloc[-1]["Vintage"]}')
    st.write('The trend model extends the average monthly index change over the last six months. The benchmark carries the last index value forward.')
    slope = y.diff(6) / 6
    error_trend = (y - (y + horizon*slope).shift(horizon)).abs()
    error_flat = (y - y.shift(horizon)).abs().where(error_trend.notna())
    scores = pd.DataFrame({'Six-month trend': error_trend, 'Last value': error_flat}).dropna()
    st.caption(f'Rolling forecasts made {horizon} month(s) ahead · {len(scores)} common test months · Mean absolute error in index points')
    left, right = st.columns(2)
    left.metric('Trend error', f'{scores.iloc[:,0].mean():.2f}')
    right.metric('Benchmark error', f'{scores.iloc[:,1].mean():.2f}')
    future = pd.period_range(y.index[-1]+1, periods=horizon, freq='M')
    forecast = pd.DataFrame({'Six-month trend':y.iloc[-1]+slope.iloc[-1]*np.arange(1,horizon+1), 'Last value':y.iloc[-1]}, index=future)
    chart = pd.concat([y.rename('Observed'), forecast], axis=1)
    chart.loc[y.index[-1],forecast.columns] = y.iloc[-1]
    chart.index = chart.index.to_timestamp()
    st.line_chart(chart)
    forecast.index = forecast.index.astype(str)
    st.dataframe(forecast.round(2), use_container_width=True)
    st.markdown(f'[MoSPI bulletin and historical observations]({source})')


def inflation_and_policy():
    st.subheader('Inflation and monetary policy')
    prices, policy = st.columns(2)
    with prices.container(border=True):
        try:
            history, source = homepage_cpi()
            reading = history.iloc[-1]
            period = history.index[-1].to_timestamp()
            st.metric('All-India CPI inflation', f"{reading['Inflation (YoY %)']:.2f}%")
            st.write(f"**{period:%B %Y}** · Year on year · {reading['Vintage'].lower()}")
        except (requests.RequestException, ValueError):
            st.info('CPI bulletin temporarily unavailable.')
        else:
            st.markdown(f'[MoSPI CPI bulletin]({source})')
    with policy.container(border=True):
        try:
            rates, _, retrieved = cached_official_feed('RBI', None, None, 1)
            repo = rates.loc[rates['Policy rate'].eq('Policy Repo Rate'), 'Percent per annum']
            if repo.empty:
                raise ValueError('Repo rate missing')
            date = pd.to_datetime(retrieved, utc=True).tz_convert('Asia/Kolkata')
            st.metric('RBI policy repo rate', f'{repo.iloc[0]:.2f}%')
            st.write(f'**Checked {date:%d %B %Y}** · Current policy rate')
        except (requests.RequestException, ValueError):
            st.info('RBI policy repo rate temporarily unavailable.')
        st.markdown(f'[RBI current rates]({RBI})')


def public_macro_overview():
    st.markdown('''<div style="padding:1.35rem 1.5rem;border-radius:12px;background:#142b3d;color:#ffffff;margin-bottom:1rem"><div style="font-size:.75rem;letter-spacing:.14em;color:#a8e0e0">INDIA / ECONOMIC INTELLIGENCE</div><div style="font-size:1.65rem;font-weight:700;margin:.3rem 0">Understand the Indian economy</div><div style="color:#d4e5ed">Public annual indicators · Empirical research · Forecasting &amp; model validation</div></div>''',unsafe_allow_html=True)
    with st.container(border=True):
        st.subheader('Industrial production slightly improved the inflation regression')
        st.write('Adding the Index of Industrial Production (IIP) cut average error from 1.10 to 1.09 percentage points. Simply carrying forward the latest inflation rate did better at 1.06.')
        st.caption('June 2025–May 2026 · Mean absolute error in percentage points · Lower is better')
        baseline, extended, benchmark = st.columns(3)
        baseline.metric('Regression without IIP', '1.1033')
        extended.metric('Regression with IIP', '1.0924')
        benchmark.metric('Latest inflation benchmark', '1.0606')
        st.button('Read the one-page research brief', on_click=goto_workspace, args=('Research notes',), key='public_notes')
    inflation_and_policy()
    st.button('Try the CPI forecast lab', on_click=goto_workspace, args=('CPI forecast lab',))
    st.subheader('Annual economic indicators')
    st.caption('World Bank · Each series shows its latest available year.')
    a, b, c = st.columns(3)
    a.button('Explore indicators', on_click=goto_workspace, args=('Series explorer',), use_container_width=True, key='public_explore')
    b.button('Open RBI rates and MoSPI CPI', on_click=goto_workspace, args=('Official Indian indicators',), use_container_width=True)
    c.button('Activate monthly research data', on_click=goto_workspace, args=('Data updates',), use_container_width=True, key='public_activate')
    if st.button('Refresh public indicators',key='public_refresh'):
        cached_public_annual_data.clear()
    with st.spinner('Retrieving annual World Bank indicators…'):
        records=cached_public_annual_data()
    summary=annual_summary(records)
    available=summary[summary.Value.notna()]
    if available.empty:
        st.warning('World Bank data are unavailable. Refresh to try again.')
    elif len(available)<len(summary):
        st.warning(f'{len(available)} of {len(summary)} indicators are available. Missing series are labelled below.')
    for j in range(0,len(summary),4):
        for col,(_,r) in zip(st.columns(4),summary.iloc[j:j+4].iterrows()):
            with col:
                with st.container(border=True):
                    present=pd.notna(r.Value); delta=r['Previous year change']
                    st.metric(r.Indicator,f'{r.Value:,.2f}' if present else '—',delta=f'{delta:+.2f} vs prior year' if pd.notna(delta) else None,delta_color='off',help=r.Unit)
                    st.caption(f'{int(r.Year)} · {r.Unit}' if present else 'Unavailable')
                    st.caption('API observation' if r.Status=='World Bank API' else ('Cached observation' if present else 'No data retrieved'))
                    st.markdown(f'[Source & definition]({r.Source})')
    if not available.empty:
        st.subheader('Historical trends')
        years=sorted({int(y) for rec in records.values() if rec['data'] is not None for y in rec['data'].date.dt.year})
        lo,hi=min(years),max(years)
        if lo<hi:
            first,last=st.slider('Year range',lo,hi,(max(lo,hi-15),hi),key='public_range')
        else: first=last=lo
        options=available.Indicator.tolist()
        for col,default,key in zip(st.columns(2),('GDP growth','CPI inflation'),('a','b')):
            with col:
                name=st.selectbox('Indicator '+key.upper(),options,index=options.index(default) if default in options else 0,key='public_chart_'+key)
                df=records[name]['data']; df=df[df.date.dt.year.between(first,last)]
                unit=INDICATORS[name][2]
                # Reindex to annual calendar so missing observations create visible gaps.
                x=df.set_index('date').value.reindex(pd.date_range(f'{first}-01-01',f'{last}-01-01',freq='YS'))
                fig=go.Figure(go.Scatter(x=x.index,y=x.values,mode='lines+markers',line={'color':'#087e83','width':2},connectgaps=False,hovertemplate='%{x|%Y}: %{y:,.2f}<extra></extra>'))
                fig.update_layout(title=name,yaxis_title=unit,height=320,margin={'l':12,'r':12,'t':45,'b':12})
                st.plotly_chart(fig,use_container_width=True,key='public_plot_'+key)
        st.download_button('Download latest annual indicator summary',summary.to_csv(index=False),'india_wdi_summary.csv','text/csv',key='public_download')
    with st.expander('Data coverage, retrieval and provenance'):
        st.dataframe(summary,hide_index=True,use_container_width=True)
        for name,rec in records.items():
            if rec['error']: st.caption(f'{name}: request unavailable; try refresh.')
        st.markdown('[World Development Indicators](https://datatopics.worldbank.org/world-development-indicators/) · [Data use terms](https://data.worldbank.org/summary-terms-of-use). Retrieval times show when the app accessed the source.')
    st.divider()
    st.subheader('Research capabilities')
    st.markdown('**Forecasting** — ARIMA, SARIMA, OLS, Ridge, Random Forest and Gradient Boosting with chronological evaluation.  \n**Macroeconometrics** — unit-root tests, VAR, Johansen/VECM, Taylor-rule reaction functions and model diagnostics.  \n**Data engineering** — official Excel validation, provenance, monthly alignment and reproducible research exports.')
    with st.expander('About the researcher'):
        st.markdown('**Academic background** — M.A. Economics (Delhi Technological University), B.S. Data Science (IIT Madras) and B.Sc. (Hons.) Statistics (St. Xavier’s College, Ranchi).  \n**Research focus** — applied macroeconometrics, monetary policy, economic forecasting and statistical learning.')


def macro_overview():
    try: d=monetary_data()
    except (ValueError,OSError): d=None
    if d is None:
        public_macro_overview(); return
    view=st.radio('Overview data source',['Monthly research snapshot','Public annual indicators'],horizontal=True,key='overview_source')
    if view=='Public annual indicators':
        public_macro_overview(); return
    st.subheader('Macro monitor')
    st.caption('Monthly snapshot from RBI and MoSPI exports. Dates indicate observation periods.')
    metrics=overview_rows(d)
    st.info(f'Snapshot coverage · {d.index[0]:%b %Y} – {d.index[-1]:%b %Y}. Cards show the latest observation for each series.')
    for j in range(0,len(metrics),3):
        for col,(_,r) in zip(st.columns(3),metrics.iloc[j:j+3].iterrows()):
            with col:
                with st.container(border=True):
                    delta=r['Monthly change']
                    st.metric(r.Indicator,f'{r.Value:,.2f} {r.Unit}',delta=f'{delta:+.2f} vs prior month' if np.isfinite(delta) else None,delta_color='off')
                    st.caption(f'{r.Period:%b %Y} · {r.Source}')
    years=sorted(d.index.year.unique()); first,last=st.slider('Overview year range',int(years[0]),int(years[-1]),(max(int(years[0]),int(years[-1])-5),int(years[-1])),key='overview_years')
    show=d[(d.index.year>=first)&(d.index.year<=last)]
    a,b=st.columns(2)
    with a:
        f=go.Figure()
        for k,n,c in [('cpi_yoy','CPI inflation','#0e7490'),('repo_rate','Repo rate','#b45309'),('real_repo_expost','Real repo (ex-post)','#64748b')]: f.add_scatter(x=show.index,y=show[k],name=n,line={'color':c,'width':2},connectgaps=False)
        f.add_hline(y=0,line_color='gray',line_dash='dot'); f.update_layout(title='Inflation and policy stance',yaxis_title='% / pp',legend={'orientation':'h'},height=350,margin={'l':15,'r':15,'t':55,'b':15});st.plotly_chart(f,use_container_width=True,key='overview_rates')
    with b:
        f=go.Figure()
        for k,n,c in [('m0','M0','#64748b'),('m1','M1','#0e7490'),('m3','M3','#b45309')]: f.add_scatter(x=show.index,y=show[k]/100000,name=n,line={'color':c,'width':2},connectgaps=False)
        f.update_layout(title='Monetary aggregates',yaxis_title='₹ lakh crore',legend={'orientation':'h'},height=350,margin={'l':15,'r':15,'t':55,'b':15});st.plotly_chart(f,use_container_width=True,key='overview_money')
    a,b=st.columns(2)
    with a:
        st.plotly_chart(px.line(show,x=show.index,y='iip_old_yoy',title='Industrial growth (2011–12 series)',labels={'x':'Month','iip_old_yoy':'% YoY'}).update_traces(connectgaps=False).update_layout(height=330),use_container_width=True,key='overview_iip_old')
    with b:
        st.plotly_chart(px.line(show,x=show.index,y='iip_new',title='Industrial output (2022–23 series)',labels={'x':'Month','iip_new':'Index points'}).update_traces(connectgaps=False).update_layout(height=330),use_container_width=True,key='overview_iip_new')
    st.markdown('### Data coverage')
    coverage=[]
    for k in ['cpi_index','cpi_yoy','repo_rate','m3','iip_old','iip_new']:
        x=d[k].dropna(); coverage.append({'Series':k,'First observation':x.index.min().strftime('%Y-%m') if len(x) else '—','Last observation':x.index.max().strftime('%Y-%m') if len(x) else '—','Observations':len(x),'Internal missing months':len(pd.date_range(x.index[0],x.index[-1],freq='MS'))-len(x) if len(x) else 0})
    st.dataframe(pd.DataFrame(coverage),hide_index=True,use_container_width=True)
    st.caption('IIP base series remain separate. M3 includes the merger-related discontinuity. CPI inflation is derived from the index. Monthly changes in rates are percentage points; changes in indices are index points.')
    st.download_button('Download research snapshot',d.to_csv(index_label='date'),'monetary_research_data.csv','text/csv',key='overview_dl')


def refresh_wdi(names, fetch=None):
    from concurrent.futures import ThreadPoolExecutor
    fetch=fetch or fetch_indicator
    def one(name):
        code,sector,unit,definition=INDICATORS[name]
        try:
            df,status,stamp=fetch(name,refresh=True)
            row=df.iloc[-1]; return {'Indicator':name,'Code':code,'Sector':sector,'Unit':unit,'Latest value':float(row.value),'Period':str(row.date.year),'Retrieved UTC':stamp,'Status':status}
        except Exception as e:
            return {'Indicator':name,'Code':code,'Sector':sector,'Unit':unit,'Latest value':np.nan,'Period':'—','Retrieved UTC':'—','Status':f'Unavailable: {e}'}
    with ThreadPoolExecutor(max_workers=4) as pool: return pd.DataFrame(list(pool.map(one,names)))


def rebuild_workspace():
    st.markdown('**Rebuild monthly research dataset from official Excel exports**')
    st.caption('Upload complete histories in the original RBI and MoSPI Excel formats. For each index, files must cover nonoverlapping periods. Review the validated dataset before downloading it.')
    from refresh_pipeline import rebuild
    cpi=st.file_uploader('CPI 2024 base: back and current exports',type=['xlsx'],accept_multiple_files=True,key='rebuild_cpi')
    policy=st.file_uploader('RBI major monetary policy rates: full effective-date report',type=['xlsx'],key='rebuild_policy')
    money=st.file_uploader('RBI components of money stock: full monthly report',type=['xlsx'],key='rebuild_money')
    old=st.file_uploader('IIP 2011–12 base: general index exports',type=['xlsx'],accept_multiple_files=True,key='rebuild_old')
    new=st.file_uploader('IIP 2022–23 base: general index exports',type=['xlsx'],accept_multiple_files=True,key='rebuild_new')
    ready=bool(cpi and policy and money and old and new)
    if st.button('Validate and rebuild monthly dataset',disabled=not ready,type='primary',key='rebuild_go'):
        st.session_state.pop('rebuild_result',None)
        try:
            f=lambda u:(u.name,u.getvalue())
            with st.spinner('Validating source tables and constructing monthly series…'):
                d,audit=rebuild([f(x) for x in cpi],f(policy),f(money),[f(x) for x in old],[f(x) for x in new])
            st.session_state['rebuild_result']=(d,audit)
        except Exception as e: st.error(f'Rebuild failed: {e}')
    if 'rebuild_result' in st.session_state:
        d,audit=st.session_state['rebuild_result']
        st.success(f'Validated build: {len(d)} months, {len(d.columns)} variables. Review coverage before replacing the existing snapshot.')
        st.dataframe(pd.DataFrame(audit['coverage']),hide_index=True,use_container_width=True)
        for r in audit['coverage']:
            if r['internal_missing_months']: st.warning(f"{r['series']}: {r['internal_missing_months']} missing internal months; preserved, not imputed.")
        st.dataframe(d.tail(6),use_container_width=True)
        st.download_button('Download rebuilt monthly dataset',d.to_csv(index_label='date',float_format='%.8f'),'monetary_research_data.csv','text/csv',key='rebuilt_data')
        st.download_button('Download provenance audit',json.dumps(audit,indent=2),'monthly_rebuild_audit.json','application/json',key='rebuilt_audit')
        if st.button('Activate validated dataset for this session',key='activate_rebuild'):
            st.session_state['active_snapshot']=d.copy()
            st.success('Activated. All research labs now use the rebuilt dataset in this browser session.')
        st.caption('For permanent local use, back up monetary_research_data.csv and replace it with the validated download.')


def data_updates():
    st.subheader('Data updates and provenance')
    st.markdown('**Research snapshot — session activation**')
    uploaded=st.file_uploader('Upload a validated IMI monthly CSV',type=['csv'],key='activate_csv_upload')
    if st.button('Validate and activate CSV',disabled=uploaded is None,key='activate_csv'):
        try:
            st.session_state['active_snapshot']=read_snapshot(BytesIO(uploaded.getvalue()))
            st.success('Snapshot activated for all research labs in this session.')
        except Exception as e: st.error(f'Snapshot rejected: {e}')
    if 'active_snapshot' in st.session_state:
        st.caption('The uploaded snapshot is active for this browser session.')
        if st.button('Reset to bundled snapshot',key='reset_snapshot'):
            st.session_state.pop('active_snapshot',None); st.rerun()
    st.divider()
    st.markdown('**World Bank WDI — annual indicators**')
    st.caption('Refresh the selected annual series from the World Bank. Cached observations are labelled in the results.')
    names=st.multiselect('Annual series to refresh',list(INDICATORS),default=list(INDICATORS),key='batch_wdi_names')
    if st.button('Refresh selected annual indicators',type='primary',disabled=not names,key='batch_wdi'):
        with st.spinner('Requesting selected annual indicators…'):
            st.session_state['wdi_batch']=refresh_wdi(names)
        st.cache_data.clear()  # reload explorer observations after refreshing disk cache
    if 'wdi_batch' in st.session_state:
        rows=st.session_state['wdi_batch']; st.dataframe(rows,hide_index=True,use_container_width=True)
        st.download_button('Download refresh report',rows.to_csv(index=False),'wdi_refresh_report.csv','text/csv')
    st.divider();st.markdown('**RBI and MoSPI — official monthly data**')
    st.caption('To update an imported series, download the official export and open Series explorer → Official data centre. Record its definition, base year and release period.')
    st.markdown('[RBI DBIE](https://data.rbi.org.in/) · [MoSPI eSankhyiki](https://esankhyiki.mospi.gov.in/) · [World Bank API documentation](https://datahelpdesk.worldbank.org/knowledgebase/articles/889392-about-the-indicators-api)')
    rebuild_workspace()
    st.divider()
    st.markdown('**Saved official series**')
    saved=list_official(); rows=[]
    for meta,df in saved.values(): rows.append({'Series':meta['name'],'Publisher':meta['source'],'Base':meta['base_year'],'Vintage':meta['vintage'],'Latest period':df.date.max().strftime('%Y-%m'),'Observations':len(df)})
    if rows: st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
    else: st.info('No saved official series in the current library.')


st.set_page_config(page_title='India Macro Intelligence', page_icon='📈',layout='wide')

@st.cache_data(ttl=3600,show_spinner=False)
def cached_public_annual_data():
    return public_annual_data()


@st.cache_data(ttl=3600, max_entries=128, show_spinner=False)
def cached_official_feed(provider, year=None, month=None, page=1):
    return retrieve(provider, year, month, page)


def official_feeds_view():
    st.subheader('Official Indian indicators')
    st.caption('Open this workspace to retrieve public observations directly from the issuing institution.')
    today = pd.Timestamp.now(tz='Asia/Kolkata').tz_localize(None)
    month_default = today.to_period('M') - (2 if today.day <= 12 else 1)
    for provider in ('RBI', 'MoSPI'):
        year, month, page = None, None, 1
        if provider == 'RBI':
            st.markdown('#### RBI policy rates')
            st.caption('Rates displayed on the RBI current-rates page. The retrieval time records when the page was read.')
        else:
            st.markdown('#### MoSPI monthly CPI')
            st.caption('All India · Combined sector · 2024 base · Current series. Each page requests ten published records. Recent months may await release.')
            a, b, c = st.columns(3)
            year = a.number_input('Calendar year', 2024, month_default.year + 1, month_default.year)
            month = b.selectbox('Month', range(1, 13), index=month_default.month - 1, format_func=lambda m: calendar.month_name[m])
            page = c.number_input('Results page', 1, 999, 1)
        args = (provider, year, month, page)
        key = ('official_feed', *args)
        if st.button(f'Refresh {provider}'):
            cached_official_feed.clear(*args)
        try:
            with st.spinner(f'Retrieving {provider} observations…'):
                result = cached_official_feed(*args)
            # Keep only the last successful selection per provider for outage recovery.
            st.session_state['last_' + provider] = (key, result)
        except (requests.RequestException, ValueError, UnicodeError) as exc:
            st.warning(f'{provider} retrieval unavailable for this selection ({type(exc).__name__}).')
            prior = st.session_state.get('last_' + provider)
            if prior is None or prior[0] != key:
                st.markdown(f'[Open official source]({RBI if provider == "RBI" else "https://esankhyiki.mospi.gov.in/"})')
                continue
            result = prior[1]
            st.caption('Showing the last successful retrieval for this selection.')
        table, url, retrieved = result
        if table.empty:
            st.info(f'MoSPI returned no records for {calendar.month_name[month]} {year}, page {page}. Try an earlier month or the first page.')
        else:
            st.dataframe(table, hide_index=True, use_container_width=True)
        st.caption(f'Retrieved {retrieved} · {len(table)} records')
        st.markdown(f'[Official source request]({url})')


st.sidebar.markdown('## IMI / Research terminal')
st.sidebar.caption('INDIA  /  RESEARCH TERMINAL')
st.sidebar.caption('Session dataset active' if 'active_snapshot' in st.session_state else 'Local snapshot or World Bank API')
workspace=st.sidebar.radio('Workspace',['Macro overview','CPI forecast lab','Official Indian indicators','Series explorer','Research labs','Data updates','Research notes'],key='workspace')
st.title('India Macro Intelligence')
st.caption('ECONOMIC SURVEILLANCE  /  EMPIRICAL RESEARCH  /  FORECASTING')
if workspace=='Research notes':
    research = Path(__file__).resolve().parent / 'research'
    st.markdown((research / 'inflation_forecast_brief.md').read_text(encoding='utf-8'))
    st.download_button('Download the one-page PDF', (research / 'inflation_forecast_brief.pdf').read_bytes(), 'inflation_forecast_brief.pdf', 'application/pdf')
    with st.expander('More research findings and methodology'):
        st.markdown((research / 'research_brief.md').read_text(encoding='utf-8'))
        st.download_button('Download full research notes', (research / 'research_brief.md').read_bytes(), 'research_brief.md', 'text/markdown')
    st.stop()
if workspace=='Official Indian indicators':
    official_feeds_view(); st.stop()
if workspace=='CPI forecast lab':
    public_cpi_lab(); st.stop()
if workspace=='Macro overview':
    macro_overview(); st.stop()
if workspace=='Data updates':
    data_updates(); st.stop()
if workspace=='Research labs':
    try: monetary_data()
    except (ValueError,OSError):
        st.info('Activate a monthly snapshot to run the research labs, or open the research findings below.')
        st.button('Activate monthly data',on_click=goto_workspace,args=('Data updates',),key='labs_activate')
        st.button('View research evidence',on_click=goto_workspace,args=('Research notes',),key='labs_notes')
        st.stop()
    lab=st.sidebar.radio('Research module',['Monetary policy & VAR','Cointegration & VECM','Taylor rule','ML forecasting'],key='research_lab')
    {'Monetary policy & VAR':monetary_lab,'Cointegration & VECM':cointegration_lab,'Taylor rule':taylor_lab,'ML forecasting':machine_learning_lab}[lab]()
    st.stop()
st.sidebar.header('Research controls')
meta=None
mode=st.sidebar.radio('Data source',['World Bank (annual)','Research snapshot','Official data centre','Saved official data'])
if mode=='World Bank (annual)':
    sector=st.sidebar.selectbox('Sector',list(dict.fromkeys(v[1] for v in INDICATORS.values())))
    name=st.sidebar.selectbox('Indicator',[k for k,v in INDICATORS.items() if v[1]==sector])
    code,_,unit,definition=INDICATORS[name]
    frequency='Annual'; source='World Bank WDI'; url=f'https://data.worldbank.org/indicator/{code}?locations=IN'
    refresh=st.sidebar.button('Refresh from API')
    @st.cache_data(ttl=3600,show_spinner=False)
    def load(n): return fetch_indicator(n)
    try:
        if refresh:
            load.clear()
            df,status,stamp=fetch_indicator(name,refresh=True)
        else:
            with st.spinner('Retrieving observations…'): df,status,stamp=load(name)
    except RuntimeError as e:
        st.error(str(e)); st.info('Check your internet connection or select Official data centre. No invented observations are displayed.'); st.stop()
    st.caption(f'{status} | Retrieved {stamp} UTC | [Indicator definition]({url})')
elif mode=='Research snapshot':
    try: d=monetary_data()
    except (ValueError,OSError) as e: st.error(str(e)); st.stop()
    choices={'CPI general index':('cpi_index','Index points','MoSPI; 2024 = 100'), 'CPI headline inflation (derived YoY)':('cpi_yoy','% year-on-year','MoSPI index; own calculation'), 'Policy repo rate':('repo_rate','% per annum','RBI; end of month'), 'Broad money M3':('m3','₹ crore','RBI; unadjusted'), 'IIP old base':('iip_old','Index points','MoSPI; 2011–12 = 100'), 'IIP new base':('iip_new','Index points','MoSPI; 2022–23 = 100')}
    name=st.sidebar.selectbox('Research series',list(choices))
    k,unit,definition=choices[name]; source='Active research snapshot'; frequency='Monthly'
    df=d[k].dropna().rename('value').rename_axis('date').reset_index()
    if df.empty: st.info('No observations for this series.'); st.stop()
    st.caption('Research snapshot | '+definition)
elif mode=='Official data centre':
    df,meta=official_intake()
    name,unit,definition,source,frequency=(meta[k] for k in ['name','unit','definition','source','frequency'])
    st.divider()
    st.caption(f'User-supplied official export | {source} | Base: {meta["base_year"] or "Not specified"} | Vintage: {meta["vintage"] or "Not specified"}')
else:
    saved=list_official()
    if not saved:
        st.info('No saved series yet. Open Official data centre to upload and save an official dataset.'); st.stop()
    key=st.sidebar.selectbox('Saved series',list(saved),format_func=lambda k: f'{saved[k][0]["name"]} · {saved[k][0]["base_year"]} · {saved[k][0]["vintage"]} · {saved[k][0]["imported_at"]}')
    meta,df=saved[key]
    name,unit,definition,source,frequency=(meta[k] for k in ['name','unit','definition','source','frequency'])
    st.caption(f'Saved official export | {source} | Base: {meta["base_year"]} | Vintage: {meta["vintage"]}')

st.subheader(name); st.caption(f'{definition} · {unit} · {frequency} frequency')
last=df.iloc[-1]; prev=df.iloc[-2] if len(df)>1 else None
cols=st.columns(3)
cols[0].metric('Latest available observation',f'{last.value:,.2f}',help=unit)
cols[1].metric('Observation period',last.date.strftime('%Y' if frequency=='Annual' else '%Y-%m'))
cols[2].metric('Change from previous observation',f'{last.value-prev.value:+,.2f}' if prev is not None else 'N/A',help='Difference in original units; percentage points for rate series. Previous available observation may not be adjacent.')
tabs=st.tabs(['Historical trends','Forecast lab','Data & methodology','Diagnostics','Inflation lab'])
with tabs[0]:
    years=sorted(df.date.dt.year.unique().tolist())
    selection=st.slider('Year range',min(years),max(years),(min(years),max(years))) if len(years)>1 else (years[0],years[0])
    show=df[df.date.dt.year.between(*selection)]
    fig=px.line(show,x='date',y='value',markers=True,labels={'value':unit,'date':'Observation period'},template='plotly_white')
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(show[['value']].describe().T,use_container_width=True)
with tabs[1]:
    st.markdown('**Expanding-window one-step-ahead evaluation**')
    st.caption('Naive and drift benchmarks versus fixed-order ARIMA models. Models are ranked by MAE on the same validation observations. No causal interpretation.')
    try: s=regular_series(df,frequency)
    except ValueError as e: st.warning(str(e)); s=None
    if s is not None and len(s)>=16:
        n=st.slider('Validation observations',3,min(12,len(s)-12),min(6,len(s)-12))
        horizon=st.slider('Forecast periods',1,12,3)
        if st.button('Run backtest & forecast',type='primary'):
            with st.spinner('Fitting models at successive origins…'):
                scores, preds=backtest(s,n)
                model=scores.iloc[0]['model']
                try: fc=forecast(s,model,horizon,frequency)
                except (ValueError, RuntimeError) as e: st.warning(f'Selected model could not be refit: {e}. Using naive benchmark.'); model='Naive'; fc=forecast(s,model,horizon,frequency)
            st.metric('Selected model',model); st.dataframe(scores,use_container_width=True,hide_index=True)
            p=preds[preds.model==model]; f=go.Figure()
            f.add_scatter(x=p.date,y=p.actual,name='Actual'); f.add_scatter(x=p.date,y=p.prediction,name='One-step validation forecast')
            st.plotly_chart(f,use_container_width=True)
            fig=go.Figure(); fig.add_scatter(x=df.date,y=df.value,name='Historical'); fig.add_scatter(x=fc.date,y=fc.forecast,name='Model forecast',line={'dash':'dash'})
            if 'lower_95' in fc:
                fig.add_scatter(x=fc.date,y=fc.upper_95,mode='lines',line={'width':0},showlegend=False)
                fig.add_scatter(x=fc.date,y=fc.lower_95,mode='lines',line={'width':0},fill='tonexty',name='95% model interval')
            fig.update_layout(yaxis_title=unit); st.plotly_chart(fig,use_container_width=True)
            st.dataframe(fc,hide_index=True,use_container_width=True)
            st.download_button('Download forecasts',fc.to_csv(index=False),'forecast.csv','text/csv')
            st.download_button('Download validation scores',scores.to_csv(index=False),'validation.csv','text/csv')
            st.caption('Validation scores guide model selection. Prediction intervals are available for ARIMA. The fixed-order models omit seasonality, structural breaks and data revisions.')
    else: st.info('At least 16 consecutive observations are required to run the forecast lab.')
with tabs[2]:
    st.write({'indicator':name,'source':source,'unit':unit,'frequency':frequency,'observations':len(df),'definition':definition})
    if meta is not None:
        st.json(meta)
        st.download_button('Download source metadata',json.dumps(meta,indent=2,ensure_ascii=False),'series_metadata.json','application/json')
    st.dataframe(df,hide_index=True,use_container_width=True)
    st.download_button('Download observations',df.to_csv(index=False),'observations.csv','text/csv')
    st.markdown('Sources: [World Bank API documentation](https://datahelpdesk.worldbank.org/knowledgebase/articles/889392-about-the-indicators-api) · [RBI DBIE](https://data.rbi.org.in/) · [MoSPI eSankhyiki](https://esankhyiki.mospi.gov.in/)')
    st.caption('Research prototype. No imputation, no fabricated values, no official forecasts. Record vintage, table, release dates and base years when importing official data.')

with tabs[3]:
    st.markdown('**Time-series diagnostics**')
    try:
        series=regular_series(df,frequency)
    except ValueError as e:
        st.warning(str(e)); series=None
    if series is not None and len(series)>=16:
        transform=st.radio('Transformation',['Level (as published)','First difference'],horizontal=True,key='diag_transform')
        y=series if transform=='Level (as published)' else series.diff().dropna()
        if len(y)<16 or y.nunique()<2:
            st.info('Diagnostics require at least 16 nonconstant consecutive observations after transformation.')
        else:
            specification=st.radio('Deterministic specification',['Constant','Constant and trend'],horizontal=True)
            regression='c' if specification=='Constant' else 'ct'
            lags=st.slider('Maximum correlation lag',1,min(24,len(y)//2-1),min(8,len(y)//2-1))
            if st.button('Run diagnostics',type='primary'):
                with st.spinner('Estimating time-series diagnostics…'):
                    results, correlations, notes=diagnose(y,regression,lags)
                st.dataframe(results,hide_index=True,use_container_width=True)
                st.caption('At the 5% level: ADF rejects a unit root when p < 0.05; KPSS rejects stationarity around the selected deterministic terms when p < 0.05. Failure to reject is not proof of the null.')
                for note in notes: st.info(note)
                for kind in ['ACF','PACF']:
                    sub=correlations[correlations.kind==kind]
                    if len(sub):
                        chart=go.Figure(go.Bar(x=sub.lag,y=sub.correlation,name=kind))
                        chart.add_hline(y=0,line_color='gray')
                        chart.update_layout(title=kind,xaxis_title='Lag',yaxis_title='Correlation',yaxis_range=[-1,1],template='plotly_white')
                        st.plotly_chart(chart,use_container_width=True)
                st.caption('Zivot–Andrews allows one endogenous break under its alternative. The constant specification permits a level break with a deterministic trend; constant and trend permits both level and slope breaks. ADF and KPSS use the selected deterministic terms. The estimated break period is exploratory, not a confirmed causal event. Annual samples may have low power.')
                st.download_button('Download diagnostic tests',results.to_csv(index=False),'diagnostics.csv','text/csv')
                st.download_button('Download correlation coefficients',correlations.to_csv(index=False),'correlations.csv','text/csv')
    else: st.info('At least 16 consecutive observations are required.')

with tabs[4]:
    inflation_lab(df,frequency,name,unit)

