# India Macro Intelligence | v2.2

Applied macroeconometrics and data science research terminal for India. An independent portfolio project, not an official forecasting product.

## Official Indian indicators
Open the workspace from the sidebar or annual dashboard. It fetches policy rates from the RBI homepage and pages of combined-sector, all-India CPI records for the selected month from the MoSPI API. Each result shows its source and retrieval time. Successful responses are cached for one hour. A failed refresh can reuse the last successful matching selection in the same session. Source outages and unpublished periods can leave a panel empty. The multivariate labs continue to use the validated research snapshot.

## What it does
- Macro monitor: automatic public WDI overview with eight annual indicators, selectable trend charts, source links and cached-data fallback. If a monthly snapshot is present, switch between the monthly and annual views.
- Series explorer: WDI annual API, monthly research snapshot, CSV import; ARIMA, ADF/KPSS/Zivot–Andrews and STL/SARIMA inflation lab.
- Research labs: VAR with sensitivity diagnostics, Granger tests, IRF and FEVD; Johansen/VECM screening; Taylor rule and reaction function; matched-sample ML forecasting.
- Data updates: WDI batch refresh; validated Excel-to-monthly-data pipeline; source hashes and provenance; session-only snapshot activation.
- Research notes: documented empirical findings and methodological limitations.

## Windows — no terminal required
Extract the local package to a new folder. Double-click Start_IMI.pyw with standard 64-bit Python 3.13 and choose Install / Start Dashboard. Internet is required to install packages. Keep the launcher open while using the app. To upgrade an existing installation, close the launcher, back up the directory, and copy the new files over it; preserve your existing data directory and newer snapshot if any. The full package contains the original reference snapshot for local use.

## Browser deployment (Streamlit Community Cloud)
Use the separate code-only archive for a public repository. Create a repository called `india-macro-intelligence`, upload the contents at the repository root, including hidden `.streamlit` and `.github` folders. The entry point is `app.py`, Python 3.13. At https://share.streamlit.io/ connect GitHub, create an app, select the repository and branch, set `app.py` as entry point, select Python 3.13 in Advanced settings, and deploy. See https://docs.streamlit.io/deploy/streamlit-community-cloud. Do not upload virtual environments, cache, local library, personal files, or source Excel exports. On a code-only deployment the default landing page retrieves public annual WDI indicators automatically (one-hour cache; manual refresh available), and the annual explorer and research notes work without a monthly snapshot. An unavailable API is explicitly reported. To access all monthly labs use Data updates → upload/activate an authorised snapshot or rebuild from official exports; session uploads stay in session state and are not persisted by the app. To bundle monthly data publicly, independently verify redistribution permissions and source attribution first. If you bundle a snapshot on a public host set environment variable `IMI_PUBLIC=1` to prevent shared official-series storage (otherwise use the code-only deployment). Cloud files are not durable databases. Do not upload confidential data.

## Reproducibility
`refresh_pipeline.py` accepts complete historical exports using the original report schemas. The raw inputs are not packaged for redistribution. See `research/data_dictionary.md` and `research/research_brief.md`. The local reference audit records input SHA-256 hashes. `requirements.txt` specifies compatibility ranges, not a fully locked dependency environment. Tests run with `python -m pytest -q` after installing requirements-dev.txt; GitHub Actions configuration included. Windows GUI and cloud deployment need a smoke test. The annual API uses a timestamped local cache; complete monthly research snapshot rebuilds use manual exports.

## Architecture
`app.py` UI and research modules; `macro/` annual ingestion and univariate forecasting; `refresh_pipeline.py` official Excel ETL; `snapshot.py` input validation; `research/` research evidence; `tests/` automated checks. 
