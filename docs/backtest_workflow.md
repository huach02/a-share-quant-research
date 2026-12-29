# 月频回测流程

本实验比较同一历史股票池中的月频量价选股、同池等权和小卖单费用门槛。初始资金为 10 万元，以整手约束、最低佣金和滑点衡量策略结果。[股票池配置](../configs/cohort_510500_2019_rank_51_100.csv) · [结果与数据指纹](../reports/monthly_backtest.md)

## 数据到成交

1. 从基金历史持仓披露中确定样本，下载 BaoStock 复权日线和不复权报价，保存数据文件的哈希。复权日线用于计算信号和估值，不复权开盘价用于计算整手金额。[数据说明](data_sources.md)
2. 在月末收盘后计算横截面排名和目标权重。目标持有 10 只股票，前 15 名内的原持仓优先保留。评分和配权只使用截至信号日的数据。[回测入口](../scripts/run_monthly_backtest.py)
3. 在次月首个交易日用开盘价模拟成交并记入费用。以首期为例，信号日期为 2024 年 12 月 31 日，执行日期为 2025 年 1 月 2 日。`calendar.csv` 记录信号和执行日期，`orders.csv` 记录方向、成交金额和费用。[成交模拟](../scripts/portfolio.py)
4. 比较净收益、最大回撤、双边换手和平均现金。历史股票池、成本和撮合假设共同决定结果。多样本执行实验进一步检查直接费用、成交完成率和收益的关系。[多样本执行复盘](execution_validation_brief.md)

## 复现与成本敏感性

在项目根目录安装依赖后运行。`--download` 只补齐缺少的 BaoStock 数据缓存。缓存齐备时可离线运行。

```powershell
.\.venv\Scripts\python.exe scripts/run_monthly_backtest.py --download
```

输出写入 `reports/local/monthly_backtest/`。

| 文件 | 内容 |
| --- | --- |
| `metrics.csv` | 各规则在不同滑点下的收益、回撤、换手、平均现金和费用 |
| `daily.csv` | 日净值、现金占比、成交与费用汇总 |
| `orders.csv` | 逐笔模拟成交 |
| `calendar.csv` | 信号日期、执行日期和不复权开盘价覆盖率 |
| `data_fingerprints.json` | 行情快照清单的 SHA-256 |
| `report.md` | 汇总结果 |

测试最低佣金的影响时，先保存基准 `metrics.csv`，再单独调整 `minimum_commission` 并重跑。比较两次的净收益、费用、换手和现金占比。如果成交路径随费用变化，可用 `orders.csv` 追溯受影响的订单。[费用配置](../configs/frequency_factor_screen.json)

前向模拟盘采用收盘冻结订单、卖买分日的规则，使用独立账本。[前向模拟说明](paper_trading.md)
