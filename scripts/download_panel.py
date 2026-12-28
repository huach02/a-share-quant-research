"""Download the frozen research cohort as a local, checksummed daily snapshot."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import json
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/raw/cohort_510300_2019"
CONFIG = ROOT / "configs/research.json"
URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
LOCK = Lock()
NEXT_REQUEST = 0.0


def fetch(symbol, start, end, adjustment):
    global NEXT_REQUEST
    query = urlencode({"param": f"{symbol},day,{start},{end},640,{adjustment}"})
    request = Request(f"{URL}?{query}", headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(3):
        with LOCK:
            time.sleep(max(0, NEXT_REQUEST - time.monotonic()))
            NEXT_REQUEST = time.monotonic() + .55
        try:
            with urlopen(request, timeout=15) as response:
                payload = json.load(response)
            if payload.get("code") != 0:
                raise RuntimeError(f"provider status {payload.get('code')}: {symbol} {start}")
            return payload.get("data", {}).get(symbol, {})
        except HTTPError as exc:
            if exc.code == 429 or attempt == 2:
                raise
        except (TimeoutError, URLError, json.JSONDecodeError):
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)


def download(task, *, cache=CACHE):
    symbol, adjustment, start, end = task
    name = f"{symbol}_{adjustment or 'raw'}"
    target = cache / f"{name}.csv"
    if target.exists():
        return target
    frames = []
    key = "hfqday" if adjustment else "day"
    for year in range(start.year, end.year + 1, 2):
        left = max(start, date(year, 1, 1) - timedelta(days=21))
        right = min(end, date(year + 1, 12, 31))
        response = fetch(symbol, left, right, adjustment)
        rows = response.get(key)
        if not rows and set(response).intersection({"day", "hfqday", "qfqday"}):
            # Some ended series return their final history outside the requested window.
            alternative = next(response[k] for k in ("day", "hfqday", "qfqday") if response.get(k))
            if any(str(left) <= row[0] <= str(right) for row in alternative):
                raise ValueError(f"{symbol}: provider did not return {key} in window {left}–{right}")
        if rows:
            frame = pd.DataFrame([row[:6] for row in rows], columns=["date", "open", "close", "high", "low", "volume"])
            frame = frame[frame["date"].between(str(left), str(right))]
            if not frame.empty:
                frames.append(frame)
    if not frames:
        raise ValueError(f"{symbol}: no {key} data")
    data = pd.concat(frames, ignore_index=True)
    price = ["open", "close", "high", "low"]
    data[price + ["volume"]] = data[price + ["volume"]].apply(pd.to_numeric, errors="raise")
    duplicates = data.loc[data.duplicated("date", keep=False)]
    if not duplicates.empty and duplicates.groupby("date")[price].nunique().gt(1).any().any():
        raise ValueError(f"{symbol}: overlapping prices disagree")
    if not np.isfinite(data[price + ["volume"]]).all().all():
        raise ValueError(f"{symbol}: non-finite prices or volume")
    if (data[price] <= 0).any().any() or (data["volume"] < 0).any():
        raise ValueError(f"{symbol}: invalid prices or volume")
    if (data["low"] > data[price].min(axis=1) + 1e-8).any() or (data["high"] < data[price].max(axis=1) - 1e-8).any():
        raise ValueError(f"{symbol}: invalid OHLC relationship")
    temporary = target.with_suffix(".tmp")
    data.drop_duplicates("date").sort_values("date").to_csv(temporary, index=False)
    temporary.replace(target)
    return target


def main():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    codes = pd.read_csv(ROOT / config["cohort"], dtype={"code": "string"})["code"].tolist()
    if len(codes) != 50 or len(set(codes)) != len(codes):
        raise ValueError("Expected a unique frozen cohort of 50 securities")
    start, end = (date.fromisoformat(config[k]) for k in ("data_start", "end_date"))
    symbols = [("sh" if code.startswith("6") else "sz") + code for code in codes]
    event = config["conversion"]
    tasks = [(symbol, "hfq", start, end) for symbol in symbols]
    tasks += [("sh000300", "", start, end)]
    tasks += [("sh" + event[k], "", date(2025, 1, 1), date(2025, 4, 1)) for k in ("from", "to")]
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as executor:
        files = list(executor.map(download, tasks))
    summary = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    previous = CACHE / "snapshot.json"
    if previous.exists() and json.loads(previous.read_text(encoding="utf-8"))["sha256"] == summary:
        print(f"Snapshot already recorded: {len(files)} files")
        return
    previous.write_text(json.dumps({"provider": URL, "first_recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                                   "sha256": summary}, indent=2), encoding="utf-8")
    print(f"Snapshot saved: {len(files)} files")


if __name__ == "__main__":
    main()
