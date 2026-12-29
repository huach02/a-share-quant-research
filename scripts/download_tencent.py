"""备用下载：用Python标准库访问腾讯公开日线端点，保存本地研究快照。

仅用于小规模学习研究。数据使用范围仍取决于供应方条款。
此文件为独立客户端，未调用AKShare；行情类型参考AKShare腾讯接口说明。
"""
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import argparse
import hashlib
import json
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd
from download_data import ROOT, check_and_convert

ENDPOINT = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"


def get_year(symbol, start, end, adjustment):
    query = urlencode({"param": f"{symbol},day,{start},{end},640,{adjustment}"})
    request = Request(ENDPOINT + "?" + query, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=20) as response:
        payload = json.load(response)
    if payload.get("code") != 0:
        raise RuntimeError(f"腾讯日线端点返回错误：{payload.get('code')} {payload.get('msg')}")
    series = payload.get("data", {}).get(symbol, {})
    key = "qfqday" if adjustment == "qfq" else "day"
    rows = series.get(key)
    if not rows:
        raise RuntimeError(f"{symbol} {start}—{end}没有返回所请求的{key}记录。")
    frame = pd.DataFrame([row[:6] for row in rows], columns=["date", "open", "close", "high", "low", "volume_provider"])
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame["close"] = pd.to_numeric(frame["close"], errors="raise")
    return frame, payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/baseline.json")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    symbol = cfg["symbol"].replace(".", "")
    if not (symbol.startswith("sh") or symbol.startswith("sz")):
        raise ValueError("当前日线客户端支持沪深证券代码。")
    start, end = date.fromisoformat(cfg["start_date"]), date.fromisoformat(cfg["end_date"])
    if start > end:
        raise ValueError("开始日期不能晚于结束日期。")
    output = ROOT / "data/raw"
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "provider": "Tencent public daily endpoint (independent standard-library client)",
        "endpoint": ENDPOINT,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "pandas_version": pd.__version__,
        "config": cfg,
        "datasets": {},
        "limitations": [
            "本接口不提供ST和停牌状态，均保持未知；后续须用交易日历与证券状态核验。",
            "原始成交量保留为volume_provider，单位未交叉核验；不写入标准volume字段。",
            "不能根据复权价格确定真实股数、现金或涨跌停；尚未计算策略收益。",
        ],
    }
    for name, adjustment in [("unadjusted", ""), ("qfq", "qfq")]:
        collected = []
        payloads = []
        for year in range(start.year, end.year + 1):
            # 加入上一年末的短重叠区间，用来检查分段复权锚点的一致性。
            left = max(start, date(year, 1, 1) - timedelta(days=20))
            right = min(end, date(year, 12, 31))
            frame, payload = get_year(symbol, left.isoformat(), right.isoformat(), adjustment)
            frame = frame.loc[frame["date"].between(pd.Timestamp(left), pd.Timestamp(right))]
            if frame.empty:
                raise ValueError(f"请求区间{left}—{right}无有效数据。")
            if collected:
                prior = pd.concat(collected).drop_duplicates("date").set_index("date")["close"]
                current = frame.set_index("date")["close"]
                overlap = prior.index.intersection(current.index)
                if len(overlap) == 0:
                    raise ValueError("年度数据没有重叠，无法检查分段一致性。")
                if ((prior.loc[overlap] - current.loc[overlap]).abs() > 1e-8).any():
                    raise ValueError("重叠日期价格不同，需核对复权锚点，不能直接拼接。")
            collected.append(frame)
            payloads.append({"request_start": str(left), "request_end": str(right), "response": payload})
            time.sleep(0.35)
        provider = output / f"{cfg['symbol']}_{name}_provider.json"
        provider.write_text(json.dumps(payloads, ensure_ascii=False), encoding="utf-8")
        combined = pd.concat(collected).drop_duplicates("date").sort_values("date").reset_index(drop=True)
        combined["code"] = cfg["symbol"]
        combined["adjustflag"] = "2" if adjustment == "qfq" else "3"
        combined["tradestatus"] = "unknown"
        combined["isST"] = pd.NA
        for column in ["preclose", "volume", "amount", "turn", "pctChg"]:
            combined[column] = pd.NA
        combined, summary = check_and_convert(combined, cfg["symbol"])
        path = output / f"{cfg['symbol']}_{name}.csv"
        combined.to_csv(path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
        summary.update({
            "file": str(path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "status_fields_available": False,
            "year_overlap_prices_consistent": True,
        })
        manifest["datasets"][name] = summary
    report = ROOT / "reports/local/data_manifest.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
