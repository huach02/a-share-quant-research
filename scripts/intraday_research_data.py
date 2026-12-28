"""Derive decision-safe windows and tail features from BaoStock five-minute bars."""
import numpy as np
import pandas as pd

from download_intraday_cohort import CACHE


WINDOWS = {"open": ("09:35", "09:45"), "later": ("10:05", "10:15"), "tail": ("14:05", "14:55")}


def read_symbol(code, paths=None):
    if paths is None:
        paths = sorted(CACHE.glob(f"*_{code}.csv.gz"))
    if not paths:
        raise FileNotFoundError(f"No minute files for {code}. Run download_intraday_cohort.py first.")
    bars = pd.concat([pd.read_csv(path, index_col="timestamp", parse_dates=["timestamp"]) for path in paths]).sort_index()
    if not bars.index.is_unique or not bars.index.is_monotonic_increasing:
        raise ValueError(f"Invalid minute chronology for {code}")
    return bars


def window_quotes(bars, start, end):
    window = bars.between_time(start, end)
    dates = window.index.normalize()
    grouped = window.groupby(dates)
    totals = grouped[["volume", "amount"]].sum()
    required = (pd.Timestamp(end) - pd.Timestamp(start)) // pd.Timedelta(minutes=5) + 1
    complete = grouped.size().eq(required) & totals["volume"].gt(0)
    vwap = totals["amount"].div(totals["volume"])
    bounds = grouped.agg(low=("low", "min"), high=("high", "max"))
    valid = complete & vwap.between(bounds["low"] - .02, bounds["high"] + .02)
    return pd.DataFrame({"vwap": vwap, "volume": totals["volume"], "low": bounds["low"], "high": bounds["high"],
                         "open": grouped["open"].first(), "close": grouped["close"].last()}).where(valid, axis=0)


def summarize_minutes(bars):
    first = bars.at_time("09:35")["open"]
    last = bars.at_time("15:00")["close"]
    cutoff = bars.between_time("09:35", "14:30")["close"]
    summary = pd.DataFrame({"first": first.set_axis(first.index.normalize()),
                            "last": last.set_axis(last.index.normalize()),
                            "cutoff": cutoff.groupby(cutoff.index.normalize()).last()})
    for label, (start, end) in WINDOWS.items():
        frame = window_quotes(bars, start, end)
        summary = summary.join(frame.add_prefix(f"{label}_"))
    return summary


def load_minute_panel(bars, valid_paths=None):
    daily = {}
    for code, bar in bars.items():
        paths = None if valid_paths is None else sorted(path for path in valid_paths if path.name.endswith(f"_{code}.csv.gz"))
        if paths == []:
            empty = pd.DataFrame(columns=["first", "last", "cutoff", *(f"{w}_{f}" for w in WINDOWS
                                 for f in ("vwap", "volume", "low", "high", "open", "close"))], index=bar.index, dtype=float)
            raw = empty
        else:
            raw = summarize_minutes(read_symbol(code, paths)).reindex(bar.index)
        raw["previous"] = raw["last"].shift()
        daily[code] = raw
    return daily


def tail_factor(minutes):
    gains = pd.DataFrame({code: np.log(raw["tail_close"].div(raw["tail_open"])) for code, raw in minutes.items()})
    volume = pd.DataFrame({code: raw["tail_volume"] for code, raw in minutes.items()})
    typical = volume.rolling(20, min_periods=12).median().shift(1)
    active = volume.ge(typical * .75) & gains.notna()
    relative = gains.sub(gains.median(axis=1), axis=0)
    positive = relative.gt(0).astype(float).where(active)
    return positive.rolling(20, min_periods=12).mean()
