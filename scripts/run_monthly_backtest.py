"""Backtest monthly A-share selection and board-lot execution with BaoStock daily data."""
from argparse import ArgumentParser
from hashlib import sha256
import json

import pandas as pd

from download_fundamental_inputs import HOLDOUT_CACHE, HOLDOUT_CODES, HOLDOUT_CONVERSION, download_holdout_prices
from download_lot_quotes import CACHE, download
from download_panel import CONFIG, ROOT
from portfolio import simulate
from research_panel import conversion_parameters, rebalance_dates
from run_2027_daily_variants import smooth_signals
from run_factor_screen import SETTINGS
from run_fundamental_transfer import midcap_bars
from run_lot_execution import price_coverage, raw_lots
from run_portfolio_refinement import risk_inputs
from run_research import performance
from run_session_factor_check import schedules_at_close
from trading_costs import TradingCosts


START = "2025-01-01"
END = "2025-12-31"
CAPITAL = 100_000
RAW_SAMPLE = "third_2025"
OUTPUT = ROOT / "reports/local/monthly_backtest"
NAMES = {"equal": "同池等权整手", "monthly": "月频量价与下行波动配权", "sell_only": "月频配权加小卖单费用门槛"}


def load_data():
    bars, market = midcap_bars(HOLDOUT_CACHE, HOLDOUT_CODES, HOLDOUT_CONVERSION)
    conversion = conversion_parameters({"conversion": HOLDOUT_CONVERSION}, bars, cache=HOLDOUT_CACHE)
    lots = raw_lots(RAW_SAMPLE, bars)
    return bars, market, conversion, lots


def run(config, settings, bars, market, conversion, lots):
    config = {**config, "evaluation_start": settings["selection_start"],
              "minimum_weight_change": settings["minimum_weight_change"]}
    signals = smooth_signals(schedules_at_close(bars, market, config)["core"])
    calendar = rebalance_dates(market.index, "M")
    sizing, *_ = risk_inputs(bars, market, calendar)
    dates = calendar.set_index("execution")["signal"]
    schedule = {day: scores for day, scores in signals.items() if pd.Timestamp(START) <= day <= pd.Timestamp(END)}
    if not schedule or any(dates.at[day] >= day for day in schedule):
        raise ValueError("Missing or noncausal monthly signals")
    coverage = price_coverage(lots, bars, list(schedule))
    evaluation_bars = {code: frame.loc[:END] for code, frame in bars.items()}
    metrics, daily, orders = [], [], []
    for slippage in (5, 15):
        cost = TradingCosts(settings["commission_bps"], settings["minimum_commission"], slippage)
        for rule in NAMES:
            frame, fills = simulate(evaluation_bars, schedule, config, conversion, 0, initial_cash=CAPITAL, trading_costs=cost,
                                    equal_weight=rule == "equal", sizing=sizing if rule != "equal" else None,
                                    lot_values=lots, maintenance_fee_bps=35 if rule == "sell_only" else None,
                                    maintenance_sides=("sell",))
            daily.append(frame.assign(strategy=rule, slippage=slippage))
            orders.append(fills.assign(strategy=rule, slippage=slippage))
            metrics.append({"strategy": rule, "slippage": slippage, "fees": fills["fee"].sum(),
                            **performance(frame, START)})
    timing = dates.reindex(list(schedule)).rename_axis("execution").to_frame()
    timing["raw_open_coverage"] = coverage
    return pd.DataFrame(metrics), pd.concat(daily), pd.concat(orders, ignore_index=True), timing


def write_report(metrics, timing, config, settings, output):
    rows = "\n".join(f"| {r.slippage} | {NAMES[r.strategy]} | {r.total_return:+.2%} | "
                     f"{r.max_drawdown:.2%} | {r.annual_gross_turnover:.2f} | {r.mean_cash:.2%} | {r.fees:,.2f} |"
                     for r in metrics.itertuples())
    report = output / "report.md"
    report.write_text(f"""# A 股月频整手回测报告

以南方中证 500 ETF 2019 年末公开持仓第 51–100 名作为固定初始样本，行情统一取 BaoStock。使用 2019 年起的历史数据计算量价指标，回测区间为 {START} 至 {END}。共 {len(timing)} 次月度目标计算，活跃股票的不复权开盘价最低覆盖率为 {timing['raw_open_coverage'].min():.1%}。[基金年报](https://www.sse.com.cn/disclosure/fund/announcement/c/2020-03-30/510500_2019_n.pdf#page=149) · [BaoStock API](https://baostock.com/mainContent?file=pythonAPI.md)

账户初始资金为 {CAPITAL:,} 元。每月末用中期趋势、一个月反转、低特异波动和量价压力打分，相邻两期按 2∶1 平滑。月初目标持仓 {config['target_names']} 只，排名前 {config['retain_rank']} 的原持仓优先保留。目标权重为等权和近 63 日下行波动倒数各占一半，下行波动在同池中位数的 0.5–2 倍截尾。同池有效标的等权为参照，只过滤继续入选持仓中成本率超过 35 基点的小卖单是执行候选。

| 单边滑点（bp） | 规则 | 累计净收益 | 最大回撤 | 年化双边换手（倍） | 平均现金占比 | 模拟总费用（元） |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
{rows}

收益均扣模拟佣金（{settings['commission_bps']} 基点，每笔最低 {settings['minimum_commission']:.0f} 元）、适用税费及滑点。交易按不复权开盘价确定整手金额，持仓按复权单位记账。等权基准也受整手约束，资金利用率会影响比较。报表使用固定历史样本，且不足以验证策略未来的盈利能力。模拟按开盘价和数量约束执行，未复现真实盘口与排队。

逐日净值、成交、调仓日历与数据指纹位于 `{output.relative_to(ROOT).as_posix()}/`。
""", encoding="utf-8")
    return report


def main(*, output=OUTPUT):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing BaoStock caches before running")
    args = parser.parse_args()
    manifests = (HOLDOUT_CACHE / "snapshot.json", CACHE / RAW_SAMPLE / "snapshot.json")
    if args.download:
        if not manifests[0].exists():
            download_holdout_prices()
        if not manifests[1].exists():
            download(RAW_SAMPLE)
    if any(not path.is_file() for path in manifests):
        parser.error("Missing BaoStock data. Run this command again with --download.")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    metrics, daily, orders, timing = run(config, settings, *load_data())
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "metrics.csv", index=False)
    daily.to_csv(output / "daily.csv", index_label="date")
    orders.to_csv(output / "orders.csv", index=False)
    timing.to_csv(output / "calendar.csv")
    sources = {path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest() for path in manifests}
    (output / "data_fingerprints.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
    report = write_report(metrics, timing, config, settings, output)
    print(f"Backtest complete for {len(timing)} monthly rebalances. Report: {report.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
