"""Evaluate fixed candidate rules on a separate 2026 quote extension."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import partial
from hashlib import sha256
import json

import pandas as pd

from download_panel import CACHE, CONFIG, ROOT, download
from portfolio import simulate
from research_panel import conversion_parameters, load_bars
from run_factor_screen import SETTINGS, make_schedules
from run_research import paired_interval, performance
from trading_costs import TradingCosts


START = date(2026, 1, 1)
END = date(2026, 12, 25)
EXTENSION = ROOT / "data/raw/cohort_510300_2026_forward"
OUTPUT = ROOT / "reports/local/frequency_factor_forward"
REPORT = ROOT / "reports/frequency_factor_forward.md"
CANDIDATES = {
    ("monthly", "original"): "月频原因子",
    ("monthly", "residual_reversal"): "月频＋五日残差反转",
    ("monthly", "volume_pressure"): "月频＋量价强度",
    ("fortnightly", "volume_pressure"): "双周＋量价强度",
    ("monthly", "equal_weight"): "同池月频等权",
}


def merge_quotes(old, recent):
    overlap = recent.index.intersection(old.index)
    if len(overlap) < 10:
        raise ValueError("Too little overlapping history to validate quote adjustments")
    pd.testing.assert_frame_equal(old.loc[overlap, recent.columns], recent.loc[overlap],
                                  check_dtype=False, check_freq=False, rtol=1e-8, atol=1e-8)
    return pd.concat([old, recent.loc[recent.index > old.index[-1]]])


def read_quotes(path):
    return pd.read_csv(path, index_col="date", parse_dates=["date"])


def extend_quotes(bars, converted_code):
    symbols = {code: ("sh" if code.startswith("6") else "sz") + code for code in bars if code != converted_code}
    begin = date(2025, 12, 1)
    tasks = [("sh000300", "", begin, END)] + [(symbol, "hfq", begin, END) for symbol in symbols.values()]
    EXTENSION.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as executor:
        files = list(executor.map(partial(download, cache=EXTENSION), tasks))
    hashes = {path.name: sha256(path.read_bytes()).hexdigest() for path in sorted(files)}
    (EXTENSION / "snapshot.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    index = merge_quotes(read_quotes(CACHE / "sh000300_raw.csv"), read_quotes(files[0]))["close"]
    if index.index[-1] != pd.Timestamp(END):
        raise ValueError(f"Provider calendar ends at {index.index[-1].date()}, expected {END}")
    extended = {converted_code: bars[converted_code].reindex(index.index)}
    for (code, _), path in zip(symbols.items(), files[1:]):
        recent = read_quotes(path)
        if len(recent.index.difference(index.index)) or recent.index[-1] < index.index[-20]:
            raise ValueError(f"Check calendar and final coverage for {code}")
        extended[code] = merge_quotes(bars[code], recent).reindex(index.index)
    return {code: extended[code] for code in bars}, index


def main():
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    research = json.loads(CONFIG.read_text(encoding="utf-8"))
    research["evaluation_start"] = settings["selection_start"]
    research["minimum_weight_change"] = settings["minimum_weight_change"]
    old_bars, _ = load_bars(research)
    conversion = conversion_parameters(research, old_bars)
    bars, index = extend_quotes(old_bars, conversion[0])
    schedules = make_schedules(bars, index, research)
    monthly = schedules["monthly", "original"]
    first_day = index.loc[str(START):].index[0].date()

    rows, intervals = [], []
    for name, scenario in settings["scenarios"].items():
        costs = TradingCosts(settings["commission_bps"], settings["minimum_commission"], scenario["slippage_bps"])
        runs = {}
        for (frequency, factor), label in CANDIDATES.items():
            equal_weight = factor == "equal_weight"
            calendar = monthly if equal_weight else schedules[frequency, factor]
            daily, _ = simulate(bars, calendar, research, conversion, 0, equal_weight=equal_weight,
                                initial_cash=scenario["initial_cash"], trading_costs=costs)
            rows.append({"scenario": name, "strategy": label, **performance(daily, START)})
            runs[frequency, factor] = daily
        comparisons = [(("monthly", "volume_pressure"), ("monthly", "original")),
                       (("monthly", "volume_pressure"), ("monthly", "equal_weight")),
                       (("fortnightly", "volume_pressure"), ("monthly", "volume_pressure"))]
        for candidate, control in comparisons:
            result = paired_interval(runs[candidate], runs[control], str(START))
            intervals.append({"scenario": name, "candidate": CANDIDATES[candidate],
                              "control": CANDIDATES[control], **result})

    metrics = pd.DataFrame(rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUTPUT / "metrics.csv", index=False)
    pd.DataFrame(intervals).to_csv(OUTPUT / "intervals.csv", index=False)
    table = "\n".join(f"| {row.scenario} | {row.strategy} | {row.total_return:.2%} | {row.max_drawdown:.2%} | "
                      f"{row.annual_gross_turnover:.2f} |" for row in metrics.itertuples())
    ranges = "\n".join(f"| {row['scenario']} | {row['candidate']} | {row['control']} | {row['mean']:+.2%} | "
                       f"[{row['lower']:+.2%}, {row['upper']:+.2%}] |" for row in intervals)
    REPORT.write_text(f"""# 因子候选的 2026 年独立时段复核

复核覆盖 {first_day} 至 {END}。候选在查看 2026 年策略收益前固定，沿用 2021 年起算的交易计划，2026 年期初按前一日净值归一并延续持仓。下载文件在 2025 年 12 月与原缓存核对价格、成交量和日期，再追加 2026 年记录。基准为同池月频等权。

成本情景沿用[主报告](frequency_factor_screen.md)。`small`、`base` 和 `large` 分别为初始资金 5 万、20 万、100 万元，单边滑点 5 个基点。`stress` 为 20 万元、单边滑点 15 个基点。

| 情景 | 策略 | 2026 累计净收益 | 最大回撤 | 年化双边换手（倍） |
| --- | --- | ---: | ---: | ---: |
{table}

## 量价强度的配对结果

按同一日历月配对净收益，使用三个月循环区块重抽样。样本约一年，12 月截至 25 日，区间反映短样本下的波动。

| 情景 | 候选 | 对照 | 平均月度净收益差 | 95% 区间 |
| --- | --- | --- | ---: | ---: |
{ranges}

复现命令 `python scripts/run_factor_forward_check.py`。额外行情文件缓存在 `data/raw/cohort_510300_2026_forward/`。日线开盘撮合、滑点和可分割持仓仍采用[主报告](frequency_factor_screen.md)的近似。
""", encoding="utf-8")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
