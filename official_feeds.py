"""Direct public RBI and MoSPI requests for the official data workspace."""
from datetime import datetime, timezone
from html.parser import HTMLParser
from io import StringIO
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


def parse_cpi(body):
    table = pd.read_csv(StringIO(body.lstrip("\ufeff")), dtype=str)
    headers = {re.sub(r"[^a-z0-9]", "", str(col).lower()) for col in table.columns}
    if table.empty or not any("index" in col or "inflation" in col for col in headers):
        raise ValueError("MoSPI returned no recognisable CPI observations for this selection.")
    return table


def retrieve(provider, year=None, month=None, page=1):
    if provider == "MoSPI":
        params = {"base_year": "2024", "series": "Current", "state_code": 99,
                  "sector_code": 3, "year": year, "month_code": month,
                  "Format": "CSV", "limit": 10, "page": page}
        response = requests.get(MOSPI, params=params, timeout=(4, 8))
    elif provider == "RBI":
        response = requests.get(RBI, timeout=(4, 8))
    else:
        raise ValueError("Unknown provider.")
    response.raise_for_status()
    body = response.content.decode("utf-8-sig", errors="replace")
    data = parse_cpi(body) if provider == "MoSPI" else parse_rates(body)
    return data, response.url, datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
