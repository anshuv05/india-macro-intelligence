from datetime import datetime
import calendar
import re
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup

INDEX = "https://www.pib.gov.in/AllRelease.aspx?lang=1&reg=3"
REFERENCE = "https://www.pib.gov.in/PressReleaseIframePage.aspx?Lang=1&PRID=2335416&Reg=3"
MONTH = "(" + "|".join(calendar.month_name[1:]) + ")"
TITLE = re.compile(r"consumer price index.{0,110}?\bfor\s+(?:the\s+month\s+of\s+)?" + MONTH + r"[\s,]+(20\d\d)", re.I)


def period_in(text):
    match = TITLE.search(" ".join(text.split()))
    if match:
        return pd.Period(datetime.strptime(" ".join(match.groups()), "%B %Y"), freq="M")


def archives(session):
    response = session.get(INDEX, timeout=(4, 8))
    response.raise_for_status()
    soup = BeautifulSoup(response.content, "html.parser")
    yield soup
    # PIB uses ASP.NET postbacks for the month and year selectors.
    previous = pd.Timestamp.now(tz="Asia/Kolkata").date().replace(day=1) - pd.Timedelta(days=1)
    for field, value in [("year", previous.year), ("month", previous.month)]:
        form = soup.find("form")
        if not form:
            return
        data = {i["name"]: i.get("value", "") for i in form.select("input[type=hidden][name]")}
        target = None
        for select in form.select("select[name]"):
            opt = select.select_one("option[selected]") or select.find("option")
            if not opt:
                continue
            name = select["name"]
            data[name] = opt.get("value", opt.get_text(strip=True))
            if field in name.lower():
                target = name
                for item in select.select("option"):
                    val = item.get("value", "")
                    if val.isdigit() and int(val) == value:
                        data[name] = val
                        break
                if data[name] == opt.get("value"):
                    target = None
        if target:
            data["__EVENTTARGET"] = target
            post = session.post(INDEX, data=data, timeout=(4, 8))
            post.raise_for_status()
            soup = BeautifulSoup(post.content, "html.parser")
    yield soup


def parse_release(body, expected):
    soup = BeautifulSoup(body, "html.parser")
    text = " ".join(soup.stripped_strings)
    if period_in(text) != expected or not re.search(r"base\s+(?:year\s+)?2024", text, re.I):
        raise ValueError("Release title or base year did not match.")
    records = {}
    for table in soup.find_all("table"):
        header = " ".join(table.stripped_strings)[:240].lower()
        if not all(word in header for word in ("month", "index", "inflation", "combined")):
            continue
        for tr in table.find_all("tr"):
            cells = [" ".join(c.stripped_strings).strip() for c in tr.find_all(["td", "th"], recursive=False)]
            if len(cells) < 4 or not re.fullmatch(r"[A-Za-z]{3}-\d{2}\s*\*?", cells[0]):
                continue
            period = pd.Period(datetime.strptime(cells[0][:6], "%b-%y"), freq="M")
            if period > expected:
                continue
            level = float(cells[3])
            inflation = pd.to_numeric(cells[6], errors="coerce") if len(cells) >= 7 else float("nan")
            # The first release marks the new month provisional and the preceding month final.
            vintage = "Published"
            for status in ("Provisional", "Final"):
                if re.search(period.strftime("%B") + r"[\s,]+" + str(period.year) + r"\s*\(\s*" + status, text, re.I):
                    vintage = status
                    break
            if "*" in cells[0]:
                vintage = "Provisional"
            records[period] = (level, inflation, vintage)
    if expected not in records or pd.isna(records[expected][1]):
        raise ValueError("Published month missing from the CPI table.")
    data = pd.DataFrame.from_dict(records, orient="index", columns=["CPI (2024=100)", "Inflation (YoY %)", "Vintage"])
    return data.sort_index()


def latest_bulletin():
    candidates = {pd.Period("2026-10", freq="M"): REFERENCE}
    with requests.Session() as session:
        try:
            for listing in archives(session):
                for link in listing.select("a[href]"):
                    period = period_in(link.get_text(" ", strip=True))
                    prid = re.search(r"[?&]PRID=(\d+)", link["href"], re.I)
                    if period and prid:
                        candidates[period] = "https://www.pib.gov.in/PressReleasePage.aspx?PRID=" + prid[1] + "&lang=1&reg=3"
        except requests.RequestException:
            pass
        for period, url in sorted(candidates.items(), reverse=True):
            try:
                reply = session.get(url, timeout=(4, 10))
                reply.raise_for_status()
                return parse_release(reply.content, period), url
            except (ValueError, requests.RequestException):
                continue
    raise ValueError("No validated CPI bulletin available.")
