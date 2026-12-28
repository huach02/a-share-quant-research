# 早期实验与复现命令

用历史披露锁定 50 只 A 股，同池比较因子打分、岭回归、浅层梯度提升树和等权基准。每月按时间向前训练，月底收盘打分、下月首日开盘尝试调仓，并记录成本与成交限制。

详见[研究报告](../reports/research_report.md)和[实验设计](cross_section.md)。旧版双均线脚本保留为时序练习。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-research.txt
.\.venv\Scripts\python.exe scripts/download_panel.py
.\.venv\Scripts\python.exe scripts/run_research.py
.\.venv\Scripts\python.exe scripts/make_research_report.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

从项目根目录执行。首次下载会分段请求并生成校验摘要，之后复用 `data/raw/cohort_510300_2019/` 的本地缓存。预测、成交及日净值保存在 `reports/local/cross_section/`。Git 可提交代码、公开披露的股票池代码和汇总结果，`.gitignore` 排除了行情缓存、逐日记录及本地环境。

## 月频与周频调仓对照

同一套量价因子从同一交易日开始运行。月频在月末打分，周频在每周最后一个交易日打分，都在下一交易期首个交易日尝试调仓。已下载日线后运行：

```powershell
.\.venv\Scripts\python.exe scripts/run_rebalance_comparison.py
```

查看[调仓频率对照报告](../reports/rebalance_comparison.md)。逐日净值、模拟成交、调仓日期和指标在 `reports/local/rebalance_comparison/`。

## 分项交易成本和因子筛选

按资金和滑点情景测试月频、双周、周频与四种因子组合。佣金、最低收费和冲击近似可在 `configs/frequency_factor_screen.json` 中调整。复用日线缓存，在项目根目录运行：

```powershell
.\.venv\Scripts\python.exe scripts/run_factor_screen.py
```

查看[因子与调仓频率筛选报告](../reports/frequency_factor_screen.md)。CSV 记录在 `reports/local/frequency_factor_screen/`。固定候选在 2026 年 12 月 25 日前的数据上复核，运行 `python scripts/run_factor_forward_check.py` 可生成[独立时段报告](../reports/frequency_factor_forward.md)。

## 2027 年选股与盘中执行研究

[策略设计](2027_strategy_design.md)保留月频选股，并在既定调仓日比较分钟成交窗口。日线因子和分钟样本可分别复现。

```powershell
.\.venv\Scripts\python.exe scripts/run_session_factor_check.py
.\.venv\Scripts\python.exe scripts/probe_execution_windows.py
```

查看[新版策略与迭代结论](2027_strategy_iteration_results.md)。程序依次执行月频换手、股票池敏感性、尾盘因子检验和订单重放。分钟层使用 BaoStock，原数据缓存和交易日志均由 `.gitignore` 排除。以下命令从项目根目录运行。

```powershell
.\.venv\Scripts\python.exe scripts/run_2027_daily_variants.py
.\.venv\Scripts\python.exe scripts/run_2027_universe_stress.py
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/download_intraday_cohort.py --first-year 2026
.\.venv\Scripts\python.exe scripts/run_2027_intraday_study.py
.\.venv\Scripts\python.exe scripts/download_intraday_cohort.py --bridge-2026
.\.venv\Scripts\python.exe scripts/run_2027_intraday_study.py
.\.venv\Scripts\python.exe scripts/check_2025_execution.py
```

## 财务因子与跨股票池验证

基于公开的历史 ETF 持仓建立中盘样本，对比按公告日期重建的财务因子和旧量价策略。完整结果见[研究简报](fundamental_factor_brief.md)、[主实验](../reports/fundamental_transfer.md)、[财报日期压力检验](../reports/fundamental_transfer_version_aware.md)和[持仓数量压力检验](../reports/fundamental_transfer_wide.md)。

```powershell
.\.venv\Scripts\python.exe scripts/download_fundamental_inputs.py prices
.\.venv\Scripts\python.exe scripts/download_fundamental_inputs.py finance
.\.venv\Scripts\python.exe scripts/run_fundamental_transfer.py
.\.venv\Scripts\python.exe scripts/run_fundamental_transfer.py --version-aware
.\.venv\Scripts\python.exe scripts/run_fundamental_transfer.py --wide
.\.venv\Scripts\python.exe scripts/run_fundamental_transfer.py --version-aware --wide
```

沿用前述大盘和日线扩展缓存。下载脚本校验新样本快照，日线净值和回测明细保存在对应的 `reports/local/` 实验目录。

第三组使用同一中证 500 ETF 年报持仓的第 51 至 100 名。复核固定财务组合时先安装 BaoStock，再运行以下命令。[第三组股票复核](../reports/fundamental_holdout.md)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/download_fundamental_inputs.py prices --holdout
.\.venv\Scripts\python.exe scripts/download_fundamental_inputs.py finance --holdout
.\.venv\Scripts\python.exe scripts/run_fundamental_holdout.py
```

三组财务和行情缓存齐备后，可以复算报表可用时点、财务过滤、持仓配权、波动预算与连续残差趋势的对照。[组合优化报告](../reports/portfolio_refinement.md)

```powershell
.\.venv\Scripts\python.exe scripts/run_portfolio_refinement.py
```

## 参考量化私募的组合构建实验

复用三组日线和原大盘 2026 年的分钟快照。实验从同池等权和披露净值的 ETF 双基准出发，复算跟踪误差、换手惩罚、动态因子、贝塔分层，以及百股整手对资金利用率的影响。[组合验证报告](../reports/institutional_strategy.md)

```powershell
.\.venv\Scripts\python.exe scripts/run_institutional_strategy.py --download-etfs
.\.venv\Scripts\python.exe scripts/run_institutional_strategy.py
```

逐日收益、每月训练截止日期、优化目标风险和整手检验记录保存在 `reports/local/institutional_strategy/`。

## 整手下单与存量小单费用

沿用前三种组合信号和 2026 年大盘分钟缓存，再下载大盘 2025 年和中盘 2026 年的不复权日线。每段从年初现金开始，复算整手补单、目标仓位偏差和小单费用门槛。[整手执行报告](../reports/lot_execution.md)

```powershell
.\.venv\Scripts\python.exe scripts/download_lot_quotes.py large_2025
.\.venv\Scripts\python.exe scripts/download_lot_quotes.py mid_2026
.\.venv\Scripts\python.exe scripts/run_lot_execution.py
```

同一批订单的执行对照与各规则的闭环回测分别保存在 `reports/local/lot_execution/`。

进一步按买卖方向、冻结目标、延后开盘与隔月调仓复核费用门槛，再用两段新的整手回放检验卖单与新仓资金的关系。[存量订单验证报告](../reports/execution_validation.md)

```powershell
.\.venv\Scripts\python.exe scripts/download_lot_quotes.py large_2024
.\.venv\Scripts\python.exe scripts/download_lot_quotes.py third_2025
.\.venv\Scripts\python.exe scripts/download_lot_quotes.py large_2023
.\.venv\Scripts\python.exe scripts/download_lot_quotes.py mid_2025
.\.venv\Scripts\python.exe scripts/run_execution_validation.py
```

逐单记录、模拟成交后的净值和合并日历月的成对收益差在 `reports/local/execution_validation/` 中。

---

## 双均线入门练习

这一节是单标的旧练习，环境与命令独立于上面的横截面研究。旧练习的数据验证记录见 [早期验证记录](verification.md)。

## 1. 建立独立环境（Windows PowerShell）

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

无需激活环境，直接使用该环境的python即可。如果本机没有Python 3.12，先安装再运行。

## 2. 下载数据并生成信号

```powershell
.\.venv\Scripts\python.exe scripts/download_data.py
.\.venv\Scripts\python.exe scripts/make_signals.py
```

当前环境已验证成功的备用下载方式（腾讯公开日线端点，独立客户端）：

```powershell
.\.venv\Scripts\python.exe scripts/download_tencent.py
.\.venv\Scripts\python.exe scripts/make_signals.py
```

BaoStock在本次环境连接成功但查询超时；两个下载命令二选一。备用源的停牌／ST状态及成交额等缺失，后续回测前需要补齐。
先阅读 `configs/baseline.json`，再决定是否修改标的和研究日期。
一次只取一个标的，保留本地缓存。服务出错应检查错误信息，勿反复高频请求。

输出：

- `data/raw/`：供应商原始CSV或JSON响应，以及转换后的未复权／前复权CSV。
- `data/processed/signals.csv`：收盘后信号、均线和下一条观测日期；没有模拟成交。
- `reports/local/data_manifest.json`：版本、采集参数、行数、日期、缺失和哈希。
