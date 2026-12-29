"""Deterministic synthetic daily bars for exercising the monthly backtest offline."""
import numpy as np
import pandas as pd


SEED = 2027


def demo_market():
    rng = np.random.default_rng(SEED)
    sessions = pd.bdate_range("2019-01-02", "2025-12-31")
    common = rng.normal(.00015, .009, len(sessions))
    market = pd.Series(1000 * np.exp(np.cumsum(common)), index=sessions)
    bars = {}
    for i in range(50):
        initial = 12 + i * 1.5
        bias = rng.uniform(-.00025, .00035)
        beta = rng.uniform(.65, 1.30)
        gap = rng.normal(0, .005, len(sessions))
        move = bias + beta * common + rng.normal(0, .010, len(sessions))
        close = initial * np.exp(np.cumsum(gap + move))
        opening = np.r_[initial, close[:-1]] * np.exp(gap)
        bars[f"DEMO{i + 1:02d}"] = pd.DataFrame(
            {"open": opening, "close": close,
             "high": np.maximum(opening, close) * 1.003, "low": np.minimum(opening, close) * .997,
             "volume": rng.integers(500_000, 2_000_000, len(sessions))},
            index=sessions,
        )
    lots = pd.DataFrame({code: frame["open"] * 100 for code, frame in bars.items()})
    return bars, market, None, lots
