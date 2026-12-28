"""下载一个固定标的的原始、前复权日线；保存本地文件及数据质量摘要。"""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import socket
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIELDS = "date,code,open,high,low,close,preclose,volume,amount,adjustflag,turn,tradestatus,pctChg,isST"
NUMERIC = ["open", "high", "low", "close", "preclose", "volume", "amount", "turn", "pctChg"]


def check_and_convert(frame, symbol):
    if frame.empty:
        raise ValueError("数据为空，请检查代码、日期和数据服务状态。")
    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    if frame.duplicated(["date", "code"]).any():
        raise ValueError("出现重复的日期和证券代码，保留原始响应后排查，不能直接删除。")
    if set(frame["code"]) != {symbol}:
        raise ValueError("返回的证券代码与请求不一致。")
    for column in NUMERIC:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.sort_values("date").reset_index(drop=True)
    if frame["tradestatus"].astype(str).eq("unknown").any():
        # 备用接口不提供交易状态；对其返回的价格记录逐行检查，不能宣称已核验停牌。
        active = pd.Series(True, index=frame.index)
    else:
        active = frame["tradestatus"].astype(str).eq("1")
    prices = frame.loc[active, ["open", "high", "low", "close"]]
    if prices.isna().any().any() or (prices <= 0).any().any():
        raise ValueError("正常交易日存在缺失或非正价格。")
    if ((prices["high"] + 1e-8 < prices.max(axis=1)) |
            (prices["low"] - 1e-8 > prices.min(axis=1))).any():
        raise ValueError("OHLC价格关系异常。")
    if (frame[["volume", "amount"]] < 0).any().any():
        raise ValueError("出现负成交量或成交额。")
    summary = {
        "rows": len(frame),
        "first_date": frame["date"].min().date().isoformat(),
        "last_date": frame["date"].max().date().isoformat(),
        "ohlc_checked_rows": int(active.sum()),
        "active_rows": None if frame["tradestatus"].astype(str).eq("unknown").any() else int(active.sum()),
        "suspended_rows": None if frame["tradestatus"].astype(str).eq("unknown").any() else int(frame["tradestatus"].astype(str).eq("0").sum()),
        "unknown_status_rows": int(frame["tradestatus"].astype(str).eq("unknown").sum()),
        "missing_by_column": {k: int(v) for k, v in frame.isna().sum().items()},
        "calendar_completeness_checked": False,
    }
    # 停牌记录保留；完整交易日历对齐是后续回测前的独立工作。
    return frame, summary


def fetch(symbol, start, end, flag):
    import baostock as bs
    result = bs.query_history_k_data_plus(
        symbol, FIELDS, start_date=start, end_date=end,
        frequency="d", adjustflag=flag,
    )
    if result.error_code != "0":
        raise RuntimeError(f"BaoStock查询失败：{result.error_code} {result.error_msg}")
    rows = []
    while result.next():
        rows.append(result.get_row_data())
    if result.error_code != "0":
        raise RuntimeError(f"BaoStock结果读取失败：{result.error_code} {result.error_msg}")
    return pd.DataFrame(rows, columns=result.fields)


def main():
    import baostock as bs
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/baseline.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    socket.setdefaulttimeout(25)
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"BaoStock连接失败：{login.error_code} {login.error_msg}")
    output = ROOT / "data/raw"
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "provider": "BaoStock",
        "interface": "query_history_k_data_plus",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "baostock_version": importlib.metadata.version("baostock"),
        "pandas_version": pd.__version__,
        "config": config,
        "datasets": {},
    }
    try:
        for name, flag in [("unadjusted", "3"), ("qfq", "2")]:
            raw = fetch(config["symbol"], config["start_date"], config["end_date"], flag)
            # 供应商原始文本字段另存，便于回溯类型转换前的响应。
            raw_path = output / f"{config['symbol']}_{name}_provider.csv"
            raw.to_csv(raw_path, index=False, encoding="utf-8-sig")
            frame, summary = check_and_convert(raw, config["symbol"])
            path = output / f"{config['symbol']}_{name}.csv"
            frame.to_csv(path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
            summary["file"] = str(path.relative_to(ROOT)).replace("\\", "/")
            summary["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest["datasets"][name] = summary
    finally:
        bs.logout()
    report = ROOT / "reports/local/data_manifest.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError) as exc:
        print(f"下载未完成：{exc}", file=sys.stderr)
        sys.exit(1)
