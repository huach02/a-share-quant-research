# A 股量化研究｜月频选股与整手模拟

用公开披露确定历史股票池，用 BaoStock 免费日线实现一套可复现的月频策略。研究从月末评分做到次月首个交易日模拟成交，逐笔计入整手限制、最低佣金、税费和滑点，再与同池等权比较。

## 数据与规则

- **股票池**　取南方中证 500 ETF 在 2019 年末披露持仓的第 51–100 名，保留历史样本和适用的换股事件。后复权日线用于计算信号和记账，不复权开盘价用于整手计算。[基金年报](https://www.sse.com.cn/disclosure/fund/announcement/c/2020-03-30/510500_2019_n.pdf#page=149) · [数据说明](docs/data_sources.md)
- **策略**　用中期趋势、短期反转、低特异波动和量价压力做横截面排序。月末打分，月初目标持仓 10 只，前 15 名内的原持仓优先保留。目标权重结合等权和下行波动倒数。[信号计算](scripts/run_session_factor_check.py) · [回测入口](scripts/run_submission.py)
- **对照**　用同一股票池的有效标的等权作为参照，比较是否过滤继续入选股票的高费率小卖单，并对单边 5 和 15 基点滑点分别测试。两档滑点是模拟参数。[成本模型](scripts/trading_costs.py)

## 2025 年回测

初始资金 10 万元。单边滑点 5 个基点时，主策略扣费后收益 **11.81%**，最大回撤 **−11.62%**。同池等权同期收益 **15.15%**，最大回撤 **−9.71%**。小卖单门槛节省约 33 元费用，对最终净收益影响很小。完整表格包含滑点压力情景、现金占比和换手率。[提交版结果](reports/submission.md)

同池等权的换手更低，平均现金占比也更高。七个历史样本的执行复核继续用原月频策略作研究主对照，把省费和提高新仓完成率作为两个独立的执行目标。[执行复盘](docs/execution_validation_brief.md) · [完整实验](reports/execution_validation.md)

## 复现

在仓库根目录运行以下 PowerShell 命令。项目在 Python 3.13 下验证。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-research.txt -r requirements.txt
.\.venv\Scripts\python.exe scripts/run_submission.py --download
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

第一次下载需要连接 BaoStock 行情服务。缓存齐备后可去掉 `--download` 离线运行。若服务暂时超时，待恢复后可使用同一命令继续，程序会复用已经下载完成的单个文件。回测将指标、日净值、成交明细、调仓日期与数据指纹写入 `reports/local/submission/`。

BaoStock 的 Python SDK 以 BSD 许可发布，历史行情可以免费查询。仓库提交代码、历史股票池配置和汇总报告。原始行情、逐日净值和逐笔成交明细留在本地。[BaoStock API](https://baostock.com/mainContent?file=pythonAPI.md) · [SDK 许可](https://pypi.org/project/baostock/0.9.4/)

## 代码导读

[带教演示与复现实验](docs/submission_walkthrough.md)从一组可核对的调仓日期和成交讲起。[早期实验归档](docs/research_archive.md)收录机器学习、财务因子、频率和盘中执行等扩展实验的运行命令。

## 模拟盘研究分支

新版在三个独立的虚拟账户中比较同目标股票的等权与下行波动配权，并加入换股数匹配的对照。前向账本订阅收盘日线，历史回放单独展示。[模拟盘说明与结果](docs/paper_trading.md)

[2027 年前向研究](docs/2027_market_research.md)记录年末市场判断、因子定义与同口径压力回放。前向模拟盘并行记录下跌日抗压和急跌后修复组合，订单兑现组合在可核验披露满足要求后启动。

[执行复盘](docs/paper_execution_upgrade.md)比较整手补仓和一次买单重试，并保存前向执行对照的运行方法。

[调仓频率研究](docs/paper_rebalance_frequency.md)比较月频、两种双周起始相位、周频和有换仓门槛的周度检查。
