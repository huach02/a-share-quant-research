"""Replay 2025 order batches using only each order date and its prior session."""
import json
import socket
import time

import pandas as pd

from download_intraday_cohort import download
from download_panel import CONFIG, ROOT
from execution_replay import POLICIES
from intraday_research_data import summarize_minutes
from research_panel import load_bars
from run_2027_intraday_study import OUTPUT as PRIOR, execution_summary, paired_execution_robustness, replay
from run_factor_screen import SETTINGS
from trading_costs import TradingCosts


CACHE = ROOT / "data/raw/baostock_frozen_orders_2025"
OUTPUT = ROOT / "reports/local/strategy_2027_execution_2025"
REPORT = ROOT / "reports/strategy_2027_execution_2025.md"


def request_dates(bs, orders, bars, calendar):
    session = None
    available = {}
    missing = []
    try:
        for row in orders.itertuples(index=False):
            previous = calendar[calendar.get_loc(row.date) - 1]
            dates = pd.DatetimeIndex([previous, row.date])
            path = CACHE / f"{row.code}_{row.date.date()}.csv.gz"
            if not path.exists():
                if not bars[row.code].loc[dates, "volume"].gt(0).all():
                    missing.append(path.name)
                    continue
                symbol = ("sh." if row.code.startswith("6") else "sz.") + row.code
                for attempt in range(3):
                    if session is None:
                        session = bs.login()
                    try:
                        if session.error_code != "0":
                            raise RuntimeError(session.error_msg)
                        download(bs, path, symbol, str(previous.date()), str(row.date.date()), dates)
                        break
                    except (RuntimeError, ValueError) as exc:
                        print(f"{path.name}, attempt {attempt + 1}: {exc}", flush=True)
                        if session.error_code == "0":
                            bs.logout()
                        session = None
                        time.sleep(1)
                if not path.exists():
                    missing.append(path.name)
                    continue
            quotes = pd.read_csv(path, index_col="timestamp", parse_dates=["timestamp"])
            available.setdefault(row.code, []).append(quotes)
    finally:
        if session is not None and session.error_code == "0":
            bs.logout()
    return available, missing


def main():
    import baostock as bs

    CACHE.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    orders = pd.read_csv(PRIOR / "frozen_intents.csv", parse_dates=["date"], dtype={"code": str})
    orders = orders.loc[orders["date"].dt.year.eq(2025)]
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    bars, index = load_bars(config)
    socket.setdefaulttimeout(8)
    available, missing = request_dates(bs, orders, bars, index.index)
    panel = {}
    columns = ["first", "previous", "open_vwap", "later_vwap", "cutoff"]
    for code in orders["code"].unique():
        if code in available:
            combined = pd.concat(available[code]).sort_index()
            combined = combined.loc[~combined.index.duplicated()]
            summary = summarize_minutes(combined).reindex(index.index)
            summary["previous"] = summary["last"].shift()
        else:
            summary = pd.DataFrame(index=index.index, columns=columns, dtype=float)
        panel[code] = summary
    fee = TradingCosts(settings["commission_bps"], settings["minimum_commission"], settings["scenarios"]["base"]["slippage_bps"])
    matched, coverage = replay(orders.to_dict("records"), panel, fee, "2025-01-01")
    if matched.empty:
        raise ValueError("No 2025 batches met paired quote coverage")
    metrics = execution_summary(matched)
    paired = paired_execution_robustness(matched)
    rounded, _ = replay(orders.to_dict("records"), panel, fee, "2025-01-01", lot_size=100)
    lot_check = paired_execution_robustness(rounded)
    metrics.to_csv(OUTPUT / "execution_metrics.csv", index=False)
    coverage.to_csv(OUTPUT / "coverage.csv", index=False)
    matched.to_csv(OUTPUT / "matched_orders.csv", index=False)
    paired.to_csv(OUTPUT / "execution_paired.csv", index=False)
    lot_check.to_csv(OUTPUT / "execution_round_lots.csv", index=False)
    (OUTPUT / "missing.csv").write_text("archive\n" + "\n".join(missing), encoding="utf-8")
    totals = metrics.loc[metrics["side"].eq("合计")]
    table = "\n".join(f"| {r.year} | {POLICIES[r.policy]} | {r.batches} | {r.orders} | {r.fill_ratio:.1%} | "
                      f"{r.cost_bps:+.1f} | {r.p90_batch_bps:+.1f} |" for r in totals.itertuples())
    differences = "\n".join(f"| {POLICIES[r.policy]} | {r.delta_bps:+.1f} | {r.cheaper_batches}/{r.batches} | "
                            f"[{r.leave_one_out_min:+.1f}, {r.leave_one_out_max:+.1f}] |" for r in paired.itertuples())
    lots = "\n".join(f"| {POLICIES[r.policy]} | {r.delta_bps:+.1f} | {r.cheaper_batches}/{r.batches} |"
                     for r in lot_check.itertuples())
    REPORT.write_text(f"""# 成交方式的 2025 年补充检验

固定已经写定的 2027 执行规则与两期排名平滑策略，补查每张 2025 年目标订单的调仓日及前一交易日的 BaoStock 5 分钟线。比较的是同一批订单和相同初始现金。实际取数缺失或停牌使 {len(missing)} 份订单日期文件不可用。共 {len(coverage)} 个调仓日，其中 {int(coverage['used'].sum())} 个达到两种窗口及截止价覆盖至少 90% 的要求。

| 区间 | 成交方式 | 调仓批次 | 目标订单数 | 完成比例 | 总成本（基点） | 批次成本90分位（基点） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
{table}

| 方式 | 相对开盘的成本差（基点） | 更便宜的批次 | 每次剔除一批后的差值范围（基点） |
| --- | ---: | ---: | ---: |
{differences}

将拟成交股数向下取 100 股整数倍，重算成交费用和机会成本，得到以下执行敏感性结果。

| 方式 | 整手敏感性下成本差（基点） | 更便宜的批次 |
| --- | ---: | ---: |
{lots}

正成本代表执行结果比当日到达参考价差。成本包含成交费用和未成交数量在共同截止价上的机会成本。滑点、时间窗和参与率参见[主检验报告](strategy_2027_intraday.md)。复现命令 `python scripts/check_2025_execution.py`，结果写入 `reports/local/strategy_2027_execution_2025/`。
""", encoding="utf-8")
    print(totals.to_string(index=False))


if __name__ == "__main__":
    main()
