# 带教演示与复现实验

## 五分钟怎么讲

1. **先讲问题。** 同样是 10 万元小账户，如果把月底选股信号变成能实际下单的整手订单，加入最低佣金和滑点后，还有多少优势？选用 2019 年末公开披露的股票池，可以说明样本在回测前怎么确定。[样本清单](../configs/cohort_510500_2019_rank_51_100.csv)
2. **现场看一组日期。** `calendar.csv` 的首行是 2024 年 12 月 31 日收盘打分、2025 年 1 月 2 日开盘模拟下单。打开 `orders.csv` 看当天成交。评分和风险配权只能用信号日及以前的行情。模拟在开盘根据价格与现金折算股数，买入按百股整手处理。用开盘价成交是简化假设。[策略入口](../scripts/run_submission.py) · [成交模拟](../scripts/portfolio.py)
3. **解释结果和下一轮。** 主策略在这一年跑输同池等权，小卖单门槛确实减少费用，但组合收益变化很小。等权和主策略的现金占比差异较大，下一轮可以在接近的资金利用率下做对照，再检验选股与成本各贡献多少。[结果表](../reports/submission.md) · [七组样本复核](execution_validation_brief.md)

## 自己动手验证一次

先按 [README](../README.md) 跑主策略，保存本地 `metrics.csv`。再开一条分支，单独改变可解释的配置，例如将佣金最低收费从 5 元改成 3 元作为压力测试。其他条件全部固定。跑完比较两个方案的费用、净收益、换手、现金占比和订单笔数，简要记录哪些指标变动能解释，哪些还要查成交明细。

```powershell
git switch -c experiment/commission-floor
# 编辑 configs/frequency_factor_screen.json 内的 minimum_commission
.\.venv\Scripts\python.exe scripts/run_submission.py
git diff -- configs/frequency_factor_screen.json
git add -- configs/frequency_factor_screen.json
git commit -m "experiment: test a lower minimum commission"
```

提交到自己的分支前先配置本人的 Git 提交身份。本仓库的初始整理提交由 Codex 生成。向带教说明自己运行、修改和核对过哪些部分即可。
