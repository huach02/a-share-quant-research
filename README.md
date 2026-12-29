# A 股量化研究与模拟交易

使用免费可获取的 A 股历史日线研究横截面量价选股。项目从 ETF 历史持仓披露构建固定股票池，将月末信号、整手成交、费用和收盘记账连成一套可复查的流程。仓库提供可离线执行的回测演示，以及随版本发布的真实历史实验汇总。

## 策略

前向研究基准为**月频等权量价组合**。月末使用中期趋势、一个月反转、低特异波动和量价压力评分，当月与上月评分按 2∶1 平滑。以 10 万元虚拟资金起步，目标持有 10 只股票，股票目标仓位 95%。原持仓仍在前 15 名时优先保留。收盘冻结股数，随后分两个交易日模拟卖出和买入，按整手、价格保护线和可用现金检查，扣除模拟佣金、税费与滑点。[前向规则与账本](docs/paper_trading.md)

## 历史结果

以相同股票池、月度目标换股数和撮合规则构建每段 32 组随机对照。下表是 2026 年截至 12 月 25 日、10 基点单边滑点的扣费结果。

| 样本 | 等权量价 | 随机对照中位数 | 等权量价最大回撤 |
| --- | ---: | ---: | ---: |
| 大盘组 | +10.47% | −2.66% | −5.16% |
| 中盘组 | −20.61% | −10.53% | −24.89% |

扣除按宽基指数估算的现金暴露项后，与随机组合配对的日收益差累计中位数仍呈现大盘领先、中盘落后。提高调仓频率、提高整手资金利用率和动态调整因子权重均未在两个股票池中同时取得稳定改善。前向盘保留月频基准，候选按各自已验证的范围用于对照。固定历史股票池和日线开盘成交代理限制了结论的适用范围，后续有效性依靠独立前向样本检验。[选股复核](docs/paper_strategy_review.md) · [频率对照](docs/paper_rebalance_frequency.md) · [组合构建](docs/paper_portfolio_construction.md) · [成交实验](docs/paper_execution_upgrade.md)

## 快速开始

在仓库根目录使用 Python 3.13。以下命令适用于 Windows PowerShell。macOS 或 Linux 可用 `python3.13 -m venv .venv` 建环境，并将命令中的解释器路径替换为 `.venv/bin/python`。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-research.txt -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe scripts/run_monthly_backtest.py --demo
```

**离线演示**用固定种子生成合成行情，通过正式回测入口生成 12 次月度调仓的指标、净值、成交、日历和报告。查看 `reports/local/monthly_demo/report.md`。演示收益仅用于验证程序。

**查看随版本发布的真实历史研究**可启动只读看板。打开 [本机研究看板](http://127.0.0.1:8766/?view=review)，用页面下拉菜单切换样本和成本。该模式读取版本内的汇总 JSON。

```powershell
.\.venv\Scripts\python.exe scripts/run_paper.py serve --archive-only
```

**复跑历史日线回测**时，使用 BaoStock 获取固定历史池的日线。命令补齐缺少的缓存，之后可去掉 `--download` 离线重跑。此次 2025 年实验在次月首个交易日按开盘代理交易，供比较整手配权与小卖单过滤。

```powershell
.\.venv\Scripts\python.exe scripts/run_monthly_backtest.py --download
```

结果写入 `reports/local/monthly_backtest/`，含两个输入快照清单的哈希。价格归档可能随供应方修订，随版本报告记录了本次研究使用的快照。更多历史实验需要各自的行情归档。[2025 年回测报告](reports/monthly_backtest.md) · [数据来源](docs/data_sources.md) · [实验归档](docs/research_archive.md)

**开启前向模拟**使用 `scripts/run_paper.py serve`。服务绑定本机地址，按交易日收盘后更新腾讯日线和虚拟账本。历史汇总与本机账本独立保存。[模拟盘运行说明](docs/paper_trading.md)

## 仓库结构

| 目录 | 内容 |
| --- | --- |
| `scripts/` | 行情采集、因子与组合计算、回测、虚拟成交和看板 |
| `configs/` | 固定股票池、研究参数和披露数据格式 |
| `docs/` | 研究方法、数据口径和运行说明 |
| `reports/` | 回测汇总报告、研究图表和可离线查看的历史实验快照 |
| `tests/` | 信号时点、成本、组合约束、执行与账本测试 |

原始行情和前向账本保存在本机。提交版本可在 GitHub 的 [Releases](https://github.com/huach02/a-share-quant-research/releases) 查看。[验证范围](docs/verification.md)
