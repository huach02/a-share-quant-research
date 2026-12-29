# A 股量化研究与模拟交易

一个用于研究 A 股横截面选股和交易执行的 Python 项目。使用公开披露构建历史股票池，通过日线计算信号，并在计入整手、佣金、税费和滑点后比较策略。项目还提供本地模拟盘，记录多策略的净值、持仓、订单和费用。

## 研究范围

| 模块 | 方法与输出 |
| --- | --- |
| 月频整手回测 | 中期趋势、一个月反转、低特异波动和量价压力。月末评分，加入持仓保留区间，比较下行波动配权、同池等权和小卖单费用门槛。 |
| 因子与调仓研究 | 测试下跌日抗压、急跌后修复与财务因子，并比较月频、双周、周频和带换仓门槛的周度检查。 |
| 成交执行研究 | 比较整手取整、有限补仓和买单重试对成交率、闲置现金和成本的影响。 |
| 组合构建 | 在同一套量价评分下，检验下行协方差配权和整手可成交性筛选，估算现金仓位对收益差的影响。 |
| 前向模拟 | 独立虚拟账户按交易日收盘更新，账本保存在本机。看板汇总前向记录、历史回放和对照实验。 |

## 快速开始

以下命令在 Windows PowerShell 中从仓库根目录运行。项目在 Python 3.13 下验证。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-research.txt -r requirements.txt
.\.venv\Scripts\python.exe scripts/run_monthly_backtest.py --download
```

首次回测从 BaoStock 下载缺少的行情。缓存齐备后，去掉 `--download` 即可离线运行。收益指标、日净值、逐笔成交、调仓日历和数据指纹写入 `reports/local/monthly_backtest/`。[回测流程与输出](docs/backtest_workflow.md)

启动本地模拟盘。

```powershell
.\.venv\Scripts\python.exe scripts/run_paper.py serve
```

服务监听本机 `127.0.0.1:8766`。前向行情使用腾讯证券日线。历史回放和对照实验读取独立生成的本地结果，复现需要各自的行情归档。[模拟盘运行说明](docs/paper_trading.md)

在另一个终端运行测试。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

## 已复现的结果

- **月频整手回测。** 在固定历史股票池的 2025 年回测中，单边滑点 5 个基点时，量价选股与下行波动配权的净收益为 11.81%，同池等权为 15.15%。两组平均现金占比分别为 6.27% 和 32.46%。[月频回测报告](reports/monthly_backtest.md)
- **整手补仓。** 在五段回放、单边滑点 10 个基点的情景下，有限补一手将买入意向完成率的差值中位数提高 7.23 个百分点，最大回撤加深 0.57 个百分点。[执行复盘](docs/paper_execution_upgrade.md)
- **调仓频率。** 2026 年，中盘样本周频净收益高于月频，大盘样本月频净收益高于周频。前向模拟保留了月频基准和带门槛的周度检查账户。[频率研究](docs/paper_rebalance_frequency.md)
- **组合构建。** 整手可成交性筛选降低了六段回放的平均现金占比，在 2026 年大盘组提高净收益，在中盘组加深亏损。前向看板增加现金暴露估算。[组合构建回放](docs/paper_portfolio_construction.md)

历史实验使用固定股票池和简化成交代理。回放结果与前向模拟盘的账本分别记录。[数据来源与口径](docs/data_sources.md) · [因子研究](docs/2027_market_research.md)

## 仓库结构

| 目录 | 内容 |
| --- | --- |
| `scripts/` | 行情采集、因子与组合计算、回测、虚拟成交和看板 |
| `configs/` | 固定股票池、研究参数和披露数据格式 |
| `docs/` | 研究方法、数据口径和运行说明 |
| `reports/` | 回测汇总报告与研究图表 |
| `tests/` | 信号时点、成本、组合约束、执行与账本测试 |

原始行情和前向账本保存在本机。机器学习、基础信号和盘中执行等早期实验的命令见[研究归档](docs/research_archive.md)。
