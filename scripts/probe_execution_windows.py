"""Compare hypothetical executions on a small public five-minute sample."""
from datetime import date
from http.client import RemoteDisconnected
import json
import time
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from download_panel import ROOT


CODES = {"601318": "sh", "600519": "sh", "600036": "sh", "600276": "sh", "000333": "sz", "002475": "sz"}
END = date(2026, 12, 25)
CACHE = ROOT / "data/raw/sina_minute_execution_probe_202612"
OUTPUT = ROOT / "reports/local/minute_execution_probe"
REPORT = ROOT / "reports/minute_execution_probe.md"
SOURCE = "https://quotes.sina.cn/cn/api/jsonp_v2.php/var%20sample=/CN_MarketDataService.getKLineData"
WINDOWS = {"open": ("09:35", "09:45"), "morning": ("10:05", "10:15"), "afternoon": ("13:35", "13:45")}


def load_quotes(code, market):
    path = CACHE / f"{code}.json"
    if not path.exists():
        params = {"symbol": f"{market}{code}", "scale": 5, "ma": "no", "datalen": 1023}
        request = Request(f"{SOURCE}?{urlencode(params)}", headers={"User-Agent": "Mozilla/5.0"})
        for attempt in range(2):
            try:
                with urlopen(request, timeout=8) as response:
                    payload = response.read().decode("utf-8")
                break
            except (RemoteDisconnected, TimeoutError):
                if attempt == 1:
                    raise
                time.sleep(1)
        rows = json.loads(payload[payload.index("["):payload.rindex("]") + 1])
        if not rows:
            raise ValueError(f"No five-minute data for {code}")
        path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    rows = json.loads(path.read_text(encoding="utf-8"))
    fields = ["timestamp", "open", "close", "high", "low", "shares", "amount"]
    quotes = pd.DataFrame(rows).rename(columns={"day": "timestamp", "volume": "shares"})[fields]
    quotes["timestamp"] = pd.to_datetime(quotes["timestamp"])
    quotes = quotes.loc[quotes["timestamp"].dt.date <= END].copy()
    quotes[fields[1:]] = quotes[fields[1:]].apply(pd.to_numeric, errors="raise")
    if not quotes["timestamp"].is_monotonic_increasing or quotes["timestamp"].duplicated().any():
        raise ValueError(f"Nonunique or unsorted minutes for {code}")
    if quotes["timestamp"].dt.date.max() != END:
        raise ValueError(f"Unexpected last trading day for {code}")
    vwap = quotes["amount"].div(quotes["shares"])
    quotes["valid"] = quotes["shares"].gt(0) & vwap.between(quotes["low"] - .02, quotes["high"] + .02)
    return quotes.set_index("timestamp")


def paired_prices(quotes):
    opening = quotes.at_time("09:35")["open"]
    closing = quotes.at_time("15:00")["close"]
    daily = pd.DataFrame({"first_price": opening.set_axis(opening.index.normalize()),
                          "last_price": closing.set_axis(closing.index.normalize())})
    daily["opening_gap"] = daily["first_price"].div(daily["last_price"].shift()).sub(1)
    for name, (start, end) in WINDOWS.items():
        window = quotes.between_time(start, end)
        totals = window.groupby(window.index.normalize())[["amount", "shares", "valid"]].sum()
        daily[name] = totals["amount"].div(totals["shares"]).where(totals["valid"].eq(3))
    return daily.dropna(subset=["opening_gap", *WINDOWS])


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frames, coverage = [], []
    for code, market in CODES.items():
        try:
            quotes = load_quotes(code, market)
        except (RemoteDisconnected, TimeoutError, URLError, ValueError) as exc:
            print(f"{code}: {type(exc).__name__}: {exc}")
            coverage.append(f"| {code} | — | — | 0 |")
            continue
        paired = paired_prices(quotes)
        frames.append(paired.assign(code=code))
        coverage.append(f"| {code} | {quotes.index[0].date()} | {quotes.index[-1].date()} | {len(paired)} |")
    if not frames:
        raise ValueError("None of the requested five-minute files was available")
    combo = pd.concat(frames)
    buy = combo.loc[combo["opening_gap"].ge(.005)].copy()
    sell = combo.loc[combo["opening_gap"].le(-.005)].copy()
    rows = []
    for label, trades, sign in (("高开买入", buy, 1), ("低开卖出", sell, -1)):
        for name, time in (("morning", "10:00–10:15"), ("afternoon", "13:30–13:45")):
            cost = sign * trades[name].div(trades["open"]).sub(1) * 10_000
            rows.append(f"| {label} | {time} | {len(cost)} | {cost.mean():+.1f} | "
                        f"{cost.median():+.1f} | {cost.quantile(.9):+.1f} | {(cost < 0).mean():.0%} |")
    table, source_rows = "\n".join(rows), "\n".join(coverage)
    combo.to_csv(OUTPUT / "paired_windows.csv", index_label="date")
    REPORT.write_text(f"""# 5 分钟成交时段小样本探查

使用新浪公开分钟行情，截至 {END}，单只请求最近 1,023 根 5 分钟线。下表为当前实际覆盖。样本选取原历史股票池中六个沪深标的，目的是检查字段、时间戳和等待成交的价格风险。按成交额除以成交股数检查分钟均价是否落在该根 K 线的价格区间内。

| 代码 | 首日 | 末日 | 三个窗口均可配对的交易日数 |
| --- | --- | --- | ---: |
{source_rows}

基准为 09:30–09:45 的三根 5 分钟线成交额除以成交股数。对照为 10:00–10:15 或 13:30–13:45。假设开盘相比昨收至少上涨 0.5% 时有买单，至少下跌 0.5% 时有卖单。单位为基点。正数代表买贵或卖便宜，负数代表等待后价格更有利。样本只比较窗口价格，未计买卖价差、滑点、实际订单限价、完成率或未完成损失。

| 假设订单 | 等待到 | 配对数 | 平均价差 | 中位价差 | 90 分位价差 | 等待价格更有利的比例 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{table}

这些是按股票和交易日配对的假设订单，包含同日共同波动。用作执行研究的字段和窗口示例。检验策略时应固定实际目标订单、加入未成交的机会成本，并积累足够多的调仓事件。

运行 `python scripts/probe_execution_windows.py` 可复算。逐日窗口价格记录在 `reports/local/minute_execution_probe/paired_windows.csv`。新浪公开查询提供近期分钟线，本次数据快照缓存在本地。 [接口说明](https://akshare-hh.readthedocs.io/en/latest/data/stock/stock.html)
""", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
