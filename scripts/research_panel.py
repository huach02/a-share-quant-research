"""Build the historical panel, monthly predictors and research targets."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from download_panel import CACHE, ROOT

FEATURES = ["momentum_12_1", "momentum_6_1", "reversal_1m", "low_idio_vol",
            "high_52w", "volume_change", "low_beta", "overnight_1m"]


def load_bars(config):
    codes = pd.read_csv(ROOT / config["cohort"], dtype={"code": "string"})["code"].tolist()
    index = pd.read_csv(CACHE / "sh000300_raw.csv", index_col="date", parse_dates=["date"])
    calendar = index.index
    if not calendar.is_monotonic_increasing or not calendar.is_unique or calendar[-1] < pd.Timestamp(config["end_date"]):
        raise ValueError("Incomplete or unsorted index calendar for configured dates")
    bars = {}
    for code in codes:
        symbol = ("sh" if code.startswith("6") else "sz") + code
        data = pd.read_csv(CACHE / f"{symbol}_hfq.csv", index_col="date", parse_dates=["date"])
        if len(data.index.difference(calendar)):
            raise ValueError(f"Dates for {code} do not match the index calendar")
        if data.index[-1] < calendar[-20] and code != config["conversion"]["from"]:
            raise ValueError(f"Unexpected end of series for {code}. Verify corporate actions or data coverage.")
        bars[code] = data.reindex(calendar)
    return bars, index["close"]


def conversion_parameters(config, bars, cache=CACHE):
    event = config["conversion"]
    old, new = event["from"], event["to"]
    date = pd.Timestamp(event["date"])
    old_exchange = "sh" if old.startswith("6") else "sz"
    new_exchange = "sh" if new.startswith("6") else "sz"
    old_raw = pd.read_csv(cache / f"{old_exchange}{old}_raw.csv", index_col="date", parse_dates=["date"])["close"]
    new_raw = pd.read_csv(cache / f"{new_exchange}{new}_raw.csv", index_col="date", parse_dates=["date"])["open"]
    last_old = bars[old]["close"].dropna().index.max()
    if last_old >= date:
        raise ValueError("Conversion date precedes the last existing quotation")
    ratio = (bars[old].at[last_old, "close"] / old_raw.loc[last_old]
             * event["shares_per_share"] * new_raw.loc[date] / bars[new].at[date, "open"])
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("Could not map adjusted units across the stock conversion")
    return old, new, date, float(ratio)


def make_features(bars, index_close):
    index_return = index_close.pct_change(fill_method=None)
    feature_frames = {}
    for code, frame in bars.items():
        close = frame["close"].where(frame["volume"].gt(0))
        raw_return = close.pct_change(fill_method=None)
        # Match the index observations to the actual stock return observations.
        matched_index = index_return.where(raw_return.notna())
        variance = matched_index.rolling(60, min_periods=48).var()
        covariance = raw_return.rolling(60, min_periods=48).cov(matched_index)
        idio_variance = raw_return.rolling(60, min_periods=48).var() - covariance.pow(2).div(variance)
        volume = frame["volume"].where(frame["volume"].gt(0))
        feature_frames[code] = pd.DataFrame({
            "momentum_12_1": close.shift(20).div(close.shift(240)) - 1,
            "momentum_6_1": close.shift(20).div(close.shift(120)) - 1,
            "reversal_1m": 1 - close.div(close.shift(20)),
            "low_idio_vol": -np.sqrt(idio_variance.clip(lower=0)),
            "high_52w": close.div(close.rolling(240, min_periods=180).max()) - 1,
            "volume_change": np.log(volume.rolling(20, min_periods=15).median()
                                    .div(volume.rolling(120, min_periods=100).median())),
            "low_beta": -covariance.div(variance),
            "overnight_1m": np.log(frame["open"].where(close.notna()).div(close.shift(1)))
                               .rolling(20, min_periods=15).mean(),
        }).where(close.notna(), axis=0)
    return feature_frames


def rebalance_dates(calendar, period):
    """Pair each period's first session with the preceding trading close."""
    positions = np.flatnonzero(~calendar.to_period(period).duplicated())[1:]
    return pd.DataFrame({"signal": calendar[positions - 1], "execution": calendar[positions]})


def ranked_features(features, signal):
    snapshot = pd.DataFrame({code: values.loc[signal] for code, values in features.items()}).T
    snapshot = snapshot.replace([np.inf, -np.inf], np.nan).dropna()
    if len(snapshot) < 30:
        raise ValueError(f"Too few eligible securities on {signal.date()}: {len(snapshot)}")
    return snapshot.rank(pct=True).sub(.5)


def factor_scores(features):
    momentum = (features["momentum_12_1"] + features["momentum_6_1"]) / 2
    return (momentum + features["reversal_1m"] + features["low_idio_vol"]) / 3


def make_monthly_panel(bars, index_close, config, conversion):
    calendar = index_close.index
    dates = rebalance_dates(calendar, "M")
    dates["exit"] = dates["execution"].shift(-1)
    dates = dates.loc[dates["signal"].ge(pd.Timestamp(config["signal_start"]))]
    opens = pd.DataFrame({code: bar["open"].where(bar["volume"].gt(0)) for code, bar in bars.items()})
    raw = make_features(bars, index_close)
    old, new, conversion_day, ratio = conversion
    snapshots = []
    for signal, execution, exit_date in dates.itertuples(index=False, name=None):
        snapshot = ranked_features(raw, signal)
        snapshot["signal"] = signal
        snapshot["execution"] = execution
        snapshot["exit"] = exit_date
        snapshot["forward_return"] = np.nan
        if pd.notna(exit_date):
            exit_prices = opens.loc[exit_date].copy()
            if execution < conversion_day <= exit_date:
                exit_prices.loc[old] = opens.at[exit_date, new] * ratio
            snapshot["forward_return"] = exit_prices.div(opens.loc[execution]).sub(1).reindex(snapshot.index)
        snapshot["target"] = snapshot["forward_return"] - snapshot["forward_return"].mean()
        snapshots.append(snapshot.rename_axis("code").reset_index())
    return pd.concat(snapshots, ignore_index=True)
