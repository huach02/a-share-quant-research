"""Test daily proxies for intraday persistence and overnight gap reversals."""
import json

import numpy as np
import pandas as pd

from additional_factors import make_additional_features
from download_panel import CONFIG, ROOT
from portfolio import simulate
from research_panel import conversion_parameters, factor_scores, load_bars, make_features, ranked_features
from run_factor_forward_check import extend_quotes
from run_factor_screen import SETTINGS
from run_rebalance_comparison import comparison_dates
from run_research import performance
from trading_costs import TradingCosts


REPORT = ROOT / "reports/session_factor_check.md"
OUTPUT = ROOT / "reports/local/session_factor_check"
LABELS = {"core": "原量价组合", "intraday": "叠加日内延续", "fade_penalty": "叠加跳空回吐惩罚",
          "equal": "同池月频等权"}
PERIODS = {"2021–2022": ("2021-01-01", "2023-01-01"), "2023–2025": ("2023-01-01", "2026-01-01"),
           "2026": ("2026-01-01", None)}


def make_session_factors(bars):
    close = pd.DataFrame({code: frame["close"].where(frame["volume"].gt(0)) for code, frame in bars.items()})
    opening = pd.DataFrame({code: frame["open"].where(frame["volume"].gt(0)) for code, frame in bars.items()})
    intraday = np.log(close.div(opening))
    overnight = np.log(opening.div(close.shift()))
    day_residual = intraday.sub(intraday.median(axis=1), axis=0)
    gap_residual = overnight.sub(overnight.median(axis=1), axis=0)
    faded_gain = np.minimum(gap_residual.clip(lower=0), (-day_residual).clip(lower=0))
    return {"intraday": day_residual.rolling(20, min_periods=15).mean().where(close.notna()),
            "fade_penalty": -faded_gain.rolling(20, min_periods=15).mean().where(close.notna())}


def schedules_at_close(bars, index, config):
    calendar = comparison_dates(index.index, config)["monthly"]
    original = make_features(bars, index)
    added = make_additional_features(bars, index)
    session = make_session_factors(bars)
    schedules = {name: {} for name in LABELS}
    for signal, execution in calendar.itertuples(index=False, name=None):
        features = ranked_features(original, signal)
        conventional = factor_scores(features)
        volume = pd.Series({code: added[code].at[signal, "volume_pressure"] for code in conventional.index})
        volume = volume.rank(pct=True).sub(.5).fillna(0)
        core = (2 * conventional + volume) / 3
        schedules["core"][execution] = core
        schedules["equal"][execution] = core
        for name, factors in session.items():
            rank = factors.loc[signal].reindex(core.index).rank(pct=True).sub(.5).fillna(0)
            schedules[name][execution] = (2 * core + rank) / 3
    return schedules


def write_report(metrics, states):
    period_rows = "\n".join(f"| {r.scenario} | {r.period} | {LABELS[r.strategy]} | {r.total_return:.2%} | "
                            f"{r.max_drawdown:.2%} | {r.annual_gross_turnover:.2f} |" for r in metrics.itertuples())
    state_rows = "\n".join(f"| {s['period']} | {s['state']} | {s['days']} | {s['intraday']:+.2f} | {s['fade_penalty']:+.2f} |"
                           for s in states)
    REPORT.write_text(f"""# 盘中与隔夜收益拆分的因子复核

用原 50 只历史大盘股和 2026 年 12 月 25 日以前的日线，检查两个能在收盘时计算的信号。沿用月频、前 15 名持仓保留、目标持有 10 只以及最小权重变动 0.5 个百分点。原量价组合为此前的月频原因子加量价强度。

- **日内延续**取最近 20 个交易日开盘到收盘收益减去同池当日中位数，再求均值。检验最近盘中相对强势能否持续。
- **跳空回吐惩罚**按日拆出前收至今开的相对收益和开盘至收盘的相对收益。当股票隔夜相对高开且盘中相对走弱时，取两者幅度中较小者作为回吐量，再对最近 20 日求均值并取反。检验频繁回吐是否使后续持有表现更差。
- 每个新信号单独占三分之一，原量价组合占三分之二。新信号用同一时点的横截面排名，缺失取中性。时间段和规则固定后复算，2026 数据此前已经用于量价组合的检验，本次视为历史诊断。

| 成本情景 | 区间 | 策略 | 累计净收益 | 最大回撤 | 年化双边换手（倍） |
| --- | --- | --- | ---: | ---: | ---: |
{period_rows}

`base` 为 20 万元初始资金及单边 5 个基点滑点，`stress` 把滑点提至 15 个基点，佣金和税费见[成本报告](frequency_factor_screen.md)。日线只能检验选股端的两个代理信号，分钟成交的价格和完成率需要另行测量。

## 市场波动状态

以前一交易日能看到的沪深 300 近 20 日波动率标记状态。波动率超过此前 252 日可观察水平的第 75 百分位时记为高波动。表中是基准成本下，候选相对原量价组合的日收益差均值，单位为基点。状态只用于诊断组合在哪类交易日表现更弱。

| 区间 | 状态 | 交易日数 | 日内延续增量 | 回吐惩罚增量 |
| --- | --- | ---: | ---: | ---: |
{state_rows}

收益拆分的研究动机参考 [Lou、Polk 与 Skouras（2019）](https://www.sciencedirect.com/science/article/pii/S0304405X19300650)。这里的信号用于本股票池的复现研究。

运行 `python scripts/run_session_factor_check.py`。结构化结果写入 `reports/local/session_factor_check/`。
""", encoding="utf-8")


def main():
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    config["evaluation_start"] = settings["selection_start"]
    config["minimum_weight_change"] = settings["minimum_weight_change"]
    bars, _ = load_bars(config)
    conversion = conversion_parameters(config, bars)
    bars, index = extend_quotes(bars, conversion[0])
    schedules = schedules_at_close(bars, index, config)
    metrics, differences = [], {}
    for scenario in ("base", "stress"):
        assumptions = settings["scenarios"][scenario]
        costs = TradingCosts(settings["commission_bps"], settings["minimum_commission"], assumptions["slippage_bps"])
        for name, orders in schedules.items():
            daily, _ = simulate(bars, orders, config, conversion, 0, equal_weight=name == "equal",
                                initial_cash=assumptions["initial_cash"], trading_costs=costs)
            if scenario == "base":
                differences[name] = daily["return"]
            for period, (start, end) in PERIODS.items():
                metrics.append({"scenario": scenario, "strategy": name, "period": period,
                                **performance(daily, start, end)})
    results = pd.DataFrame(metrics)
    returns = pd.DataFrame(differences)
    excess = returns[["intraday", "fade_penalty"]].sub(returns["core"], axis=0)
    volatility = index.pct_change().rolling(20).std()
    high_vol = volatility.gt(volatility.shift().rolling(252).quantile(.75)).shift(1).reindex(returns.index)
    states = []
    for period, (start, end) in PERIODS.items():
        period_mask = returns.index >= start
        if end is not None:
            period_mask &= returns.index < end
        for state, label in ((False, "常态"), (True, "高波动")):
            selected = excess.loc[period_mask & high_vol.eq(state)]
            states.append({"period": period, "state": label, "days": len(selected), **(selected.mean() * 10_000).to_dict()})
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT / "metrics.csv", index=False)
    pd.DataFrame(states).to_csv(OUTPUT / "volatility_states.csv", index=False)
    write_report(results, states)
    print(results[["scenario", "period", "strategy", "total_return", "annual_gross_turnover"]].to_string(index=False))


if __name__ == "__main__":
    main()
