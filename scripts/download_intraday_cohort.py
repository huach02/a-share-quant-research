"""Cache unadjusted BaoStock five-minute bars for the archived 50-name cohort."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import socket
import time

import pandas as pd

from download_panel import CACHE as DAILY_CACHE, CONFIG, ROOT


CACHE = ROOT / "data/raw/baostock_cohort_5min"
DAILY_2026_CACHE = ROOT / "data/raw/cohort_510300_2026_forward"
FIELDS = "date,time,code,open,high,low,close,volume,amount"


def download(bs, path, symbol, start, end, expected):
    result = bs.query_history_k_data_plus(symbol, FIELDS, start_date=start, end_date=end,
                                          frequency="5", adjustflag="3")
    if result.error_code != "0":
        raise RuntimeError(f"{symbol} {start}: {result.error_code} {result.error_msg}")
    rows = []
    while result.next():
        rows.append(result.get_row_data())
    quotes = pd.DataFrame(rows, columns=result.fields)
    if result.error_code != "0" or quotes.empty:
        raise RuntimeError(f"Incomplete or empty response for {symbol} {start}: {result.error_msg}")
    ticks = pd.to_datetime(quotes["time"].str[:14], format="%Y%m%d%H%M%S")
    if ticks.duplicated().any() or not ticks.is_monotonic_increasing:
        raise ValueError(f"Unexpected minute ordering for {symbol} {start}")
    if not quotes["date"].between(start, end).all() or not quotes["code"].eq(symbol).all():
        raise ValueError(f"Unexpected minute dates or code for {symbol} {start}")
    validate_coverage(ticks.dt.normalize().unique(), expected, path.name)
    frame = quotes.drop(columns=["time", "date", "code"]).apply(pd.to_numeric, errors="raise")
    frame.insert(0, "timestamp", ticks)
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False, compression="gzip")
    temporary.replace(path)
    print(f"{path.name}: {len(frame)} rows", flush=True)


def validate_coverage(observed, expected, label):
    missing = expected.difference(pd.DatetimeIndex(observed))
    if len(missing) > max(1, .02 * len(expected)) or expected[-1] not in observed:
        raise ValueError(f"Incomplete minute coverage for {label}: missing {len(missing)}/{len(expected)} dates")


def download_chunks(bs, path, symbol, expected):
    # At 48 bars per session, 34 trading dates fit below the SDK's page size.
    chunk_dir = CACHE / "chunks"
    chunk_dir.mkdir(exist_ok=True)
    parts = []
    for first in range(0, len(expected), 34):
        dates = expected[first:first + 34]
        start, end = str(dates[0].date()), str(dates[-1].date())
        part = chunk_dir / f"{symbol}_{start}_{end}.csv.gz"
        if not part.exists():
            download(bs, part, symbol, start, end, dates)
        parts.append(pd.read_csv(part, parse_dates=["timestamp"]))
    combined = pd.concat(parts, ignore_index=True)
    validate_coverage(combined["timestamp"].dt.normalize().unique(), expected, path.name)
    temporary = path.with_suffix(".tmp")
    combined.to_csv(temporary, index=False, compression="gzip")
    temporary.replace(path)


def expected_dates(task):
    year, code = task
    prefix = "sh" if code.startswith("6") else "sz"
    source = DAILY_2026_CACHE if year == 2026 else DAILY_CACHE
    daily = pd.read_csv(source / f"{prefix}{code}_hfq.csv", parse_dates=["date"], usecols=["date", "volume"])
    return pd.DatetimeIndex(daily.loc[daily["date"].dt.year.eq(year) & daily["volume"].gt(0), "date"])


def checked_cache(task, expected):
    year, code = task
    path = CACHE / f"{year}_{code}.csv.gz"
    if not len(expected):
        return None
    if path.exists():
        timestamps = pd.read_csv(path, usecols=["timestamp"], parse_dates=["timestamp"])["timestamp"]
        try:
            validate_coverage(timestamps.dt.normalize().unique(), expected, path.name)
            return path
        except ValueError:
            return None
    return None


def fetch_task(task):
    import baostock as bs

    year, code = task
    prefix = "sh" if code.startswith("6") else "sz"
    path = CACHE / f"{year}_{code}.csv.gz"
    expected = expected_dates(task)
    cached = checked_cache(task, expected)
    if cached is not None or not len(expected):
        return cached

    socket.setdefaulttimeout(8)
    for attempt in range(3):
        session = bs.login()
        try:
            if session.error_code != "0":
                raise ConnectionError(session.error_msg)
            download_chunks(bs, path, f"{prefix}.{code}", expected)
            return path
        except (ConnectionError, RuntimeError, ValueError) as exc:
            print(f"{code} {year}, attempt {attempt + 1}: {exc}", flush=True)
            if attempt == 2:
                return None
            time.sleep(1 + attempt)
        finally:
            if session.error_code == "0":
                bs.logout()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--first-year", type=int, default=2024, choices=[2023, 2024, 2025, 2026])
    parser.add_argument("--last-year", type=int, default=2026, choices=[2024, 2025, 2026])
    parser.add_argument("--workers", type=int, default=1, choices=[1, 2, 3])
    parser.add_argument("--cache-only", action="store_true", help="Validate available files without connecting to BaoStock")
    parser.add_argument("--bridge-2026", action="store_true", help="Fill prior-session quotes for the frozen first 2026 batch")
    args = parser.parse_args()

    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    codes = pd.read_csv(ROOT / config["cohort"], dtype={"code": str})["code"].tolist()
    CACHE.mkdir(parents=True, exist_ok=True)
    if args.bridge_2026:
        prior_session_bridge()
        return
    if args.first_year > args.last_year:
        parser.error("First year must precede or equal last year")
    retired = config["conversion"]["from"]
    tasks = [(year, code) for year in range(args.last_year, args.first_year - 1, -1)
             for code in codes if (code, year) != (retired, 2026)]
    if args.cache_only:
        paths = {task: checked_cache(task, expected_dates(task)) for task in tasks}
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            paths = dict(zip(tasks, executor.map(fetch_task, tasks), strict=True))
    files = [path for path in paths.values() if path is not None]
    hashes = {path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(files)}
    suffix = "_cache" if args.cache_only else ""
    manifest = CACHE / f"snapshot_{args.first_year}_{args.last_year}{suffix}.json"
    failures = [f"{year}_{code}" for (year, code), path in paths.items() if path is None]
    manifest.write_text(json.dumps({"sha256": hashes, "unavailable": failures}, indent=2), encoding="utf-8")
    print(f"Validated {len(files)}/{len(tasks)} archives. Missing: {failures}")


def prior_session_bridge():
    import baostock as bs

    frozen = ROOT / "reports/local/strategy_2027_intraday/frozen_intents.csv"
    orders = pd.read_csv(frozen, parse_dates=["date"], dtype={"code": str})
    start = orders.loc[orders["date"].dt.year.eq(2026), "date"].min()
    expected = pd.DatetimeIndex(["2025-12-31"])
    files = []
    socket.setdefaulttimeout(8)
    for code in orders.loc[orders["date"].eq(start), "code"].unique():
        path = CACHE / f"bridge_2025-12-31_{code}.csv.gz"
        symbol = ("sh." if code.startswith("6") else "sz.") + code
        for attempt in range(3):
            if path.exists():
                files.append(path)
                break
            session = bs.login()
            try:
                if session.error_code != "0":
                    raise RuntimeError(session.error_msg)
                download(bs, path, symbol, "2025-12-31", "2025-12-31", expected)
                files.append(path)
                break
            except (RuntimeError, ValueError) as exc:
                print(f"Bridge {code}, attempt {attempt + 1}: {exc}", flush=True)
            finally:
                if session.error_code == "0":
                    bs.logout()
    (CACHE / "snapshot_bridge_2026.json").write_text(json.dumps(
        {path.name: sha256(path.read_bytes()).hexdigest() for path in files}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
