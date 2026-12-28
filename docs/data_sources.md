# 数据说明

## 交付版回测

[运行入口](../scripts/run_submission.py)仅使用 BaoStock 行情。历史股票池来自南方中证 500 ETF 2019 年末公开持仓的第 51–100 名。后复权股票日线和中证 500 指数日线保存在 `data/raw/cohort_510500_2019_rank_51_100/`，2025 年不复权开盘价保存在 `data/raw/lot_quotes/third_2025/`。脚本读入时校验各文件的 SHA-256，并记录两个快照清单的哈希。[基金年报](https://www.sse.com.cn/disclosure/fund/announcement/c/2020-03-30/510500_2019_n.pdf#page=149) · [BaoStock API](https://baostock.com/mainContent?file=pythonAPI.md)

BaoStock 接口连接状态与供应方更新会影响首次下载及历史快照的一致性。仓库中的报告保存本次运行的数据指纹。该股票池用于固定样本研究，代表性限于这组历史持仓。[结果与快照](../reports/submission.md)

## 当前选择

首选接口为 BaoStock `query_history_k_data_plus`，示例使用日线 `frequency="d"`：

- `adjustflag="3"`：未复权，保留真实报价层面的价格。
- `adjustflag="2"`：前复权，用于简单相对价格指标的研究。
- 每次下载均记录版本、参数、采集时间和本地文件SHA-256，重跑研究时先使用同一份缓存。
- 前复权历史价格可能因后续公司行动重新缩放，因此应冻结研究快照，并检查指标对缩放的敏感性。

原始字段包含日期、代码、开高低收、前收盘、成交量、成交额、复权标记、换手、交易状态、涨跌幅及ST标记。
单位依 BaoStock 当前字段说明；不要把其他平台的“手／股”口径直接套用。

下载脚本检查空数据、重复主键、日期、代码一致性、正常交易日OHLC和负量价。
它保留停牌记录，尚未做完整交易日历核对或跨源交叉验证。

## 本次可用的备用数据源

`scripts/download_tencent.py`是用Python标准库编写的腾讯公开日线客户端，未调用AKShare SDK。
按年度分段请求，检查重叠日期的收盘价一致性，并保留原始JSON响应。
接口数据类型参考AKShare的腾讯历史行情文档：
https://akshare.akfamily.xyz/data/stock/stock_quote.html

该备用客户端仅规范化OHLC。ST及停牌标记保持未知，未提供的成交额、前收盘等字段保持缺失。
供应方成交量保存在 `volume_provider`，在单位交叉核验前不填入标准 `volume`。
不能把没有返回的交易日直接认定为非交易日，也不能用本客户端完成的基础检查替代正式回测前的数据核验。


## 开源接口与数据授权

BaoStock SDK的开源许可、AKShare代码的开源许可，并不自动构成其全部行情数据的公开再分发许可。
当前模板默认Git管理代码、规则与说明；行情文件和本地数据报告被忽略。公开原始行情前应核对供应方的授权范围。
如果mentor明确要求“许可允许再分发的开放数据集”，需要单独确认这一要求，不能只用免费API替代概念。

## 参考

- BaoStock官方SDK与示例：https://pypi.org/project/baostock/
- BaoStock官网：https://www.baostock.com/
- AKShare项目概览：https://akshare.akfamily.xyz/introduction.html
- AKShare股票接口：https://akshare.akfamily.xyz/data/stock/stock.html
- Tushare接口权限：https://tushare.pro/document/1?doc_id=290
