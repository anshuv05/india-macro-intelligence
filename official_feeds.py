"""Direct public RBI and MoSPI requests for the official data workspace."""
from datetime import datetime, timezone
from html.parser import HTMLParser
import calendar
import json
import re

import pandas as pd
import requests

RBI = "https://rbi.org.in/"
MOSPI = "https://api.mospi.gov.in/api/cpi/getCPIIndex"
RATES = ("Policy Repo Rate", "Standing Deposit Facility Rate", "Marginal Standing Facility Rate", "Bank Rate")


class PageText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def parse_rates(html):
    parser = PageText()
    parser.feed(html)
    page = " ".join(" ".join(parser.parts).split())
    rows = []
    for label in RATES:
        values = set(re.findall(re.escape(label) + r"\s*:?\s*(\d{1,2}(?:\.\d+)?)\s*%", page, re.I))
        if len(values) == 1:
            rows.append({"Policy rate": label, "Percent per annum": float(values.pop())})
    if not rows:
        raise ValueError("RBI returned no identifiable policy rates.")
    return pd.DataFrame(rows)


CPI_BULLETIN = "https://www.pib.gov.in/PressReleaseIframePage.aspx?Lang=1&PRID=2335416&Reg=3"


def parse_cpi(body):
    reply = json.loads(body)
    rows = reply.get("data") if isinstance(reply, dict) else reply
    if isinstance(reply, dict) and reply.get("statusCode") is False:
        raise ValueError("MoSPI reported a request failure.")
    if not isinstance(rows, list):
        raise ValueError("Unexpected CPI response format.")
    table = pd.DataFrame(rows)
    if rows and not any("index" in str(c).lower() or "inflation" in str(c).lower() for c in table):
        raise ValueError("Unrecognised CPI fields.")
    return table


def bulletin_row(html, year, month):
    # Annex IV columns: three sector indices followed by three YoY rates.
    parser = PageText()
    parser.feed(html)
    text = " ".join(" ".join(parser.parts).split())
    label = f"{calendar.month_abbr[month]}-{year % 100:02d}"
    number = r"(-?\d+(?:\.\d+)?)"
    pattern = rf"\b{label}(\s*\*)?\s+" + r"\s+".join([number] * 6) + r"(?![\d.])"
    matches = set(re.findall(pattern, text, re.I))
    if len(matches) != 1:
        raise ValueError("The bulletin has no unique observation for this month.")
    provisional, _, _, index, _, _, inflation = matches.pop()
    return pd.DataFrame([{"Month": f"{year}-{month:02d}", "Series": "All India combined · General",
                          "CPI (2024=100)": float(index), "Inflation (YoY %)": float(inflation),
                          "Vintage": "Provisional" if provisional else "Published",
                          "Source": "MoSPI October 2026 release · Annex IV"}])


def retrieve(provider, year=None, month=None, page=1):
    if provider == "MoSPI":
        params = {"base_year": "2024", "series": "Current", "state_code": 99,
                  "sector_code": 3, "year": year, "month_code": month,
                  "Format": "JSON", "limit": 10, "page": page}
        try:
            response = requests.get(MOSPI, params=params, timeout=(4, 8))
            response.raise_for_status()
            data = parse_cpi(response.content.decode("utf-8-sig"))
        except (ValueError, requests.RequestException):
            if page != 1:
                raise
            data = pd.DataFrame()
        if data.empty and page == 1:
            from cpi_public import latest_bulletin
            history, source = latest_bulletin()
            period = pd.Period(year=int(year), month=int(month), freq='M')
            if period in history.index:
                data = history.loc[[period]].copy()
                data.insert(0, 'Month', str(period))
                data.insert(1, 'Series', 'All India combined · General')
                return data.reset_index(drop=True), source, datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    elif provider == "RBI":
        response = requests.get(RBI, timeout=(4, 8))
        response.raise_for_status()
        data = parse_rates(response.text)
    else:
        raise ValueError("Unknown provider.")
    return data, response.url, datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
