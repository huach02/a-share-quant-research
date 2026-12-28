"""Check monthly rank smoothing against changes in the available stock pool."""
import json

import pandas as pd

from download_panel import CONFIG, ROOT
from portfolio import simulate
from research_panel import conversion_parameters, load_bars
from run_2027_daily_variants import smooth_signals
from run_factor_forward_check import extend_quotes
from run_factor_screen import SETTINGS
from run_research import performance
from run_session_factor_check import PERIODS, schedules_at_close
from trading_costs import TradingCosts


REPORT = ROOT / "reports/strategy_2027_universe_stress.md"
OUTPUT = ROOT / "reports/local/strategy_2027_universe_stress"


def main():
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    config.update(evaluation_start=settings["selection_start"], minimum_weight_change=settings["minimum_weight_change"])
    bars, _ = load_bars(config)
    conversion = conversion_parameters(config, bars)
    bars, index = extend_quotes(bars, conversion[0])
    assumptions = settings["scenarios"]["base"]
    costs = TradingCosts(settings["commission_bps"], settings["minimum_commission"], assumptions["slippage_bps"])

    rows = []
    interchangeable = [code for code in bars if code not in conversion[:2]]
    for offset in range(5):
        removed = interchangeable[offset::5]
        pool = {code: frame for code, frame in bars.items() if code not in removed}
        core = schedules_at_close(pool, index, config)["core"]
        smoother = smooth_signals(core)
        original = simulate(pool, core, config, conversion, 0, initial_cash=assumptions["initial_cash"], trading_costs=costs)[0]
        smoothed = simulate(pool, smoother, config, conversion, 0, initial_cash=assumptions["initial_cash"], trading_costs=costs)[0]
        for period, (start, end) in PERIODS.items():
            base = performance(original, start, end)
            new = performance(smoothed, start, end)
            rows.append({"mask": offset + 1, "period": period, "stocks": len(pool), "dropped": ",".join(removed),
                         "core_return": base["total_return"], "smooth_return": new["total_return"],
                         "return_delta": new["total_return"] - base["total_return"],
                         "turnover_delta": new["annual_gross_turnover"] - base["annual_gross_turnover"]})
    results = pd.DataFrame(rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT / "results.csv", index=False)
    table = "\n".join(f"| {row.mask} | {row.stocks} | {row.period} | {row.core_return:.2%} | {row.smooth_return:.2%} | "
                      f"{row.return_delta * 100:+.2f} | {row.turnover_delta:+.2f} |" for row in results.itertuples())
    REPORT.write_text(f"""# 2027 候选补充检验：改变股票池

按原基金披露股票顺序，隔五只形成一组。每次省略其中一组，使用剩余股票重新计算因子排名，保留涉及换股的两只股票以维持事件处理。用五种交叉重叠的股票池检验月末排名平滑对收益和换手的敏感性。所有对照沿用基准费率和同一调仓日历。

| 省略组 | 剩余股票数 | 时段 | 原量价净收益 | 平滑净收益 | 收益差（百分点） | 年化双边换手差（倍） |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
{table}

每次移除股票会改变排名和组合持仓。五组来自同一历史股票池，用于成分敏感性诊断。复现命令 `python scripts/run_2027_universe_stress.py`，股票清单记录在 `reports/local/strategy_2027_universe_stress/results.csv`。
""", encoding="utf-8")
    print(results.groupby("period").agg(positive=("return_delta", lambda x: x.gt(0).sum()),
              median_delta=("return_delta", "median"), lower_turnover=("turnover_delta", lambda x: x.lt(0).sum())).to_string())


if __name__ == "__main__":
    main()
