"""Additional close-time predictors from the existing price and volume snapshot."""
import pandas as pd


def market_residual(returns, market):
    matched_market = market.where(returns.notna())
    beta = returns.rolling(60, min_periods=48).cov(matched_market).div(
        matched_market.rolling(60, min_periods=48).var()
    )
    return returns - beta.shift(1) * market


def make_additional_features(bars, index_close):
    market = index_close.pct_change(fill_method=None)
    features = {}
    for code, frame in bars.items():
        volume = frame["volume"].where(frame["volume"].gt(0))
        close = frame["close"].where(volume.notna())
        returns = close.pct_change(fill_method=None)
        residual = market_residual(returns, market)
        price_range = frame["high"] - frame["low"]
        close_location = (2 * close - frame["high"] - frame["low"]).div(price_range.where(price_range.gt(0)))
        close_location = close_location.where(price_range.ne(0), 0).where(volume.notna())
        usual_volume = volume.rolling(20, min_periods=15).median().shift(1)
        pressure = close_location * volume.div(usual_volume).clip(upper=3)
        features[code] = pd.DataFrame({
            "residual_momentum": residual.rolling(100, min_periods=80).sum().shift(20),
            "volume_pressure": pressure.rolling(20, min_periods=15).mean(),
            "residual_reversal": -residual.rolling(5, min_periods=5).sum(),
        }).where(close.notna(), axis=0)
    return features
