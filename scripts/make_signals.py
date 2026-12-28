"""计算收盘后可用的均线信号；此文件不模拟成交或计算策略收益。"""
from pathlib import Path
import argparse
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def build_signals(data, fast, slow):
    if not 0 < fast < slow:
        raise ValueError("均线窗口需满足0 < fast_window < slow_window。")
    data = data.copy()
    data = data.sort_values("date").reset_index(drop=True)
    close = pd.to_numeric(data["close"], errors="raise")
    # 不前向填充停牌、缺失或无效价格；有效窗口不足时保持信号未知。
    usable_status = data["tradestatus"].isin(["1", "unknown"])
    valid_close = close.where(close.gt(0) & usable_status)
    data["ma_fast"] = valid_close.rolling(fast, min_periods=fast).mean()
    data["ma_slow"] = valid_close.rolling(slow, min_periods=slow).mean()
    ready = data[["ma_fast", "ma_slow"]].notna().all(axis=1)
    signal = pd.Series(pd.NA, index=data.index, dtype="Int64")
    signal.loc[ready] = data.loc[ready, "ma_fast"].gt(data.loc[ready, "ma_slow"]).astype(int)
    data["signal_at_close"] = signal
    data["earliest_order_date"] = data["date"].shift(-1)
    # 下一条记录只是候选日期；交易所日历、停牌和涨跌停仍需执行引擎判定。
    cols = ["date", "code", "close", "ma_fast", "ma_slow", "signal_at_close", "earliest_order_date"]
    return data[cols]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/baseline.json")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    path = ROOT / "data/raw" / f"{cfg['symbol']}_qfq.csv"
    data = pd.read_csv(path, dtype={"code": "string", "tradestatus": "string"}, parse_dates=["date"])
    signals = build_signals(data, cfg["fast_window"], cfg["slow_window"])
    output = ROOT / "data/processed/signals.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    signals.to_csv(output, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    print(f"已生成 {len(data)} 行信号记录：{output}")
    print("信号在收盘后形成；earliest_order_date只是下一条观测日期，不代表已经成交。")


if __name__ == "__main__":
    main()
