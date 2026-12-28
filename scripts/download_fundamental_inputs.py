"""Cache dated financial statements and an independently disclosed mid-cap cohort."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date
from functools import partial
from hashlib import sha256
import json
import socket
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from download_panel import ROOT, download


MID_CODES = ROOT / "configs/cohort_510500_2019.csv"
LARGE_CODES = ROOT / "configs/cohort_510300_2019.csv"
MID_CACHE = ROOT / "data/raw/cohort_510500_2019"
FINANCE = ROOT / "data/raw/fundamental_f10"
HOLDOUT_CODES = ROOT / "configs/cohort_510500_2019_rank_51_100.csv"
HOLDOUT_CACHE = ROOT / "data/raw/cohort_510500_2019_rank_51_100"
HOLDOUT_FINANCE = ROOT / "data/raw/fundamental_f10_holdout"
HOLDOUT_CONVERSION = {"from": "002013", "to": "600372", "date": "2023-04-19", "shares_per_share": .6647}
START, END = date(2019, 1, 1), date(2026, 12, 25)
SOURCE = "https://datacenter-web.eastmoney.com/api/data/v1/get"
STATEMENTS = {
    "INCOME": ["OPERATE_INCOME", "TOTAL_OPERATE_INCOME", "OPERATE_COST", "PARENT_NETPROFIT"],
    "CASHFLOW": ["NETCASH_OPERATE", "CONSTRUCT_LONG_ASSET"],
    "BALANCE": ["TOTAL_ASSETS"],
}
KEYS = ["SECURITY_CODE", "REPORT_DATE", "NOTICE_DATE", "UPDATE_DATE", "REPORT_TYPE"]
FINANCIALS = {
    "601318", "600036", "601166", "600030", "000001", "600016", "601328", "600000", "601288", "601398",
    "600837", "601601", "601688", "601169", "300059", "601211", "002142", "601988", "601818", "601229", "600919",
    "601099", "601128", "002797", "000750", "002926", "002500", "600909", "000686", "002670",
}


def codes(path):
    members = pd.read_csv(path, dtype={"code": str})["code"].tolist()
    if len(members) != 50 or len(set(members)) != 50:
        raise ValueError(f"Invalid cohort {path}")
    return members


def manifest(cache, paths):
    hashes = {path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}
    (cache / "snapshot.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")


def download_prices():
    MID_CACHE.mkdir(parents=True, exist_ok=True)
    members = codes(MID_CODES)
    symbols = [("sh" if code.startswith("6") else "sz") + code for code in members]
    tasks = [(symbol, "hfq", START, END) for symbol in symbols] + [("sh000905", "", START, END)]
    with ThreadPoolExecutor(max_workers=3) as executor:
        paths = list(executor.map(partial(download, cache=MID_CACHE), tasks))
    manifest(MID_CACHE, paths)
    print(f"Mid-cap price archive: {len(paths)} files", flush=True)


def archive_holdout_quote(task, *, cache=HOLDOUT_CACHE):
    import baostock as bs

    symbol, mode, start, end = task
    path = cache / f"{symbol.replace('.', '')}_{mode}.csv"
    if path.exists():
        return path
    fields = "date,open,close,high,low,volume"
    values = fields.split(",")[1:]
    socket.setdefaulttimeout(8)
    for attempt in range(3):
        login = bs.login()
        try:
            if login.error_code != "0":
                raise ConnectionError(login.error_msg)
            result = bs.query_history_k_data_plus(symbol, fields, start_date=str(start), end_date=str(end),
                                                  frequency="d", adjustflag="1" if mode == "hfq" else "3")
            if result.error_code != "0":
                raise RuntimeError(result.error_msg)
            quotes = result.get_data()
            quotes[values] = quotes[values].apply(pd.to_numeric, errors="coerce")
            quotes = quotes.loc[quotes["volume"].gt(0)].dropna()
            if result.error_code != "0" or quotes.empty or not quotes["date"].is_monotonic_increasing or quotes["date"].duplicated().any():
                raise ValueError(f"Incomplete BaoStock daily data for {symbol}: {result.error_msg}")
            temporary = path.with_suffix(".tmp")
            quotes.to_csv(temporary, index=False)
            temporary.replace(path)
            print(f"{path.name}: {len(quotes)} rows", flush=True)
            return path
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"{symbol}, attempt {attempt + 1}: {exc}", flush=True)
            if attempt == 2:
                raise
        finally:
            if login.error_code == "0":
                bs.logout()
        time.sleep(attempt + 1)


def download_holdout_prices():
    HOLDOUT_CACHE.mkdir(parents=True, exist_ok=True)
    members = [*codes(HOLDOUT_CODES), HOLDOUT_CONVERSION["to"]]
    symbols = [("sh." if code.startswith("6") else "sz.") + code for code in members]
    tasks = [(symbol, "hfq", START, END) for symbol in symbols] + [("sh.000905", "raw", START, END)]
    tasks += [(symbol, "raw", date(2023, 2, 1), date(2023, 4, 30)) for symbol in ("sz.002013", "sh.600372")]
    with ProcessPoolExecutor(max_workers=2) as executor:
        paths = list(executor.map(archive_holdout_quote, tasks))
    manifest(HOLDOUT_CACHE, paths)


def fetch_page(statement, members, page):
    members = ",".join(f'"{code}.{"SH" if code.startswith("6") else "SZ"}"' for code in members)
    params = {"reportName": f"RPT_F10_FINANCE_G{statement}", "columns": ",".join(KEYS + STATEMENTS[statement]),
              "filter": f'(SECUCODE in ({members}))(REPORT_DATE>=\'2018-01-01\')(REPORT_DATE<=\'{END}\')',
              "sortColumns": "REPORT_DATE,SECURITY_CODE,NOTICE_DATE", "sortTypes": "1,1,1",
              "pageSize": 500, "pageNumber": page}
    request = Request(f"{SOURCE}?{urlencode(params)}", headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=15) as reply:
                payload = json.load(reply)
            result = payload.get("result")
            if not result or not result.get("data"):
                raise ValueError(f"Empty financial response for {statement}: {payload.get('message')}")
            return result
        except HTTPError as exc:
            if exc.code == 429 or attempt == 2:
                raise
        except (URLError, TimeoutError, json.JSONDecodeError):
            if attempt == 2:
                raise
        time.sleep(attempt + 1)


def download_finance(holdout=False):
    cache = HOLDOUT_FINANCE if holdout else FINANCE
    cache.mkdir(parents=True, exist_ok=True)
    if holdout:
        members = sorted((set(codes(HOLDOUT_CODES)) | {HOLDOUT_CONVERSION["to"]}) - FINANCIALS)
    else:
        members = sorted((set(codes(LARGE_CODES)) | set(codes(MID_CODES))) - FINANCIALS)
    paths = []
    for statement in STATEMENTS:
        for offset in range(0, len(members), 15):
            batch = members[offset:offset + 15]
            path = cache / f"{statement.lower()}_{offset:03}.json"
            if not path.exists():
                first = fetch_page(statement, batch, 1)
                rows = first["data"].copy()
                for page in range(2, int(first["pages"]) + 1):
                    time.sleep(.3)
                    rows.extend(fetch_page(statement, batch, page)["data"])
                if len(rows) != int(first["count"]) or not {row["SECURITY_CODE"] for row in rows} <= set(batch):
                    raise ValueError(f"Partial or mismatched financial snapshot: {path.name}")
                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
                temporary.replace(path)
                print(f"{path.name}: {len(rows)} rows", flush=True)
                time.sleep(.3)
            paths.append(path)
    manifest(cache, paths)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("input", choices=["prices", "finance"])
    parser.add_argument("--holdout", action="store_true", help="Use ranks 51–100 of the 2019 mid-cap fund holdings")
    args = parser.parse_args()
    if args.input == "prices" and args.holdout:
        download_holdout_prices()
    elif args.input == "prices":
        download_prices()
    else:
        download_finance(args.holdout)


if __name__ == "__main__":
    main()
