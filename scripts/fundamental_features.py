"""Publication-date-gated quarterly and trailing financial factors."""
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from download_fundamental_inputs import FINANCE, FINANCIALS, KEYS, STATEMENTS


FEATURES = ["cash", "gross", "earnings"]
EXTRA_FEATURES = ["cash_persistence", "asset_discipline", "sue"]


def load_financials(*, version_aware=False, cache=FINANCE):
    hashes = json.loads((cache / "snapshot.json").read_text(encoding="utf-8"))
    tables = {}
    for statement, fields in STATEMENTS.items():
        rows = []
        for filename, expected_hash in hashes.items():
            if filename.startswith(statement.lower() + "_"):
                payload = (cache / filename).read_bytes()
                if sha256(payload).hexdigest() != expected_hash:
                    raise ValueError(f"Financial snapshot changed: {filename}")
                rows.extend(json.loads(payload))
        table = pd.DataFrame(rows)[KEYS + fields].drop_duplicates()
        table["NOTICE_DATE"] = pd.to_datetime(table["NOTICE_DATE"], errors="coerce").dt.normalize()
        table["UPDATE_DATE"] = pd.to_datetime(table["UPDATE_DATE"], errors="coerce").dt.normalize()
        table["REPORT_DATE"] = pd.to_datetime(table["REPORT_DATE"], errors="coerce").dt.normalize()
        table = table.loc[table["NOTICE_DATE"].ge(table["REPORT_DATE"]) & table["REPORT_DATE"].dt.is_quarter_end].copy()
        if version_aware:
            table = table.dropna(subset=["UPDATE_DATE"])
            table["NOTICE_DATE"] = table[["NOTICE_DATE", "UPDATE_DATE"]].max(axis=1)
        table["quarter"] = pd.PeriodIndex(table["REPORT_DATE"], freq="Q-DEC")
        table[fields] = table[fields].apply(pd.to_numeric, errors="coerce")
        if statement == "INCOME":
            table["CORE_REVENUE"] = table["OPERATE_INCOME"].fillna(table["TOTAL_OPERATE_INCOME"])
        table = table.sort_values(["NOTICE_DATE", "REPORT_DATE", "UPDATE_DATE"], kind="stable")
        tables[statement] = dict(tuple(table.groupby("SECURITY_CODE", sort=False)))
    return tables


def available_table(table, cutoff):
    known = table.loc[table["NOTICE_DATE"].le(cutoff)]
    # Keep the last version visible in the snapshot at the signal cutoff.
    return known.drop_duplicates("quarter", keep="last").set_index("quarter")


def cell(table, quarter, field):
    return float(table.at[quarter, field]) if quarter in table.index else np.nan


def trailing(table, quarter, field):
    current = cell(table, quarter, field)
    if quarter.quarter == 4:
        return current
    return current + cell(table, quarter - quarter.quarter, field) - cell(table, quarter - 4, field)


def one_quarter(table, quarter, field):
    value = cell(table, quarter, field)
    return value if quarter.quarter == 1 else value - cell(table, quarter - 1, field)


def cash_to_assets(cashflow, balance, quarter):
    assets = (cell(balance, quarter, "TOTAL_ASSETS") + cell(balance, quarter - 4, "TOTAL_ASSETS")) / 2
    if not np.isfinite(assets) or assets <= 0:
        return np.nan
    cash = trailing(cashflow, quarter, "NETCASH_OPERATE") - trailing(cashflow, quarter, "CONSTRUCT_LONG_ASSET")
    return cash / assets


def seasonal_profit_change(income, quarter):
    return one_quarter(income, quarter, "PARENT_NETPROFIT") - one_quarter(income, quarter - 4, "PARENT_NETPROFIT")


def standardized_surprise(income, quarter, current):
    past = np.array([seasonal_profit_change(income, quarter - lag) for lag in range(1, 9)])
    past = past[np.isfinite(past)]
    if past.size < 4:
        return np.nan
    deviation = past.std(ddof=1)
    return (current - past.mean()) / deviation if deviation > 0 else np.nan


def company_snapshot(code, tables, cutoff, max_age=200):
    if code in FINANCIALS or any(code not in table for table in tables.values()):
        return None
    income = available_table(tables["INCOME"][code], cutoff)
    cashflow = available_table(tables["CASHFLOW"][code], cutoff)
    balance = available_table(tables["BALANCE"][code], cutoff)
    matching = income.index.intersection(cashflow.index).intersection(balance.index)
    if matching.empty:
        return None
    quarter = matching.max()
    reported = quarter.end_time.normalize()
    if cutoff - reported > pd.Timedelta(days=max_age):
        return None
    current_assets = cell(balance, quarter, "TOTAL_ASSETS")
    prior_assets = cell(balance, quarter - 4, "TOTAL_ASSETS")
    assets = (current_assets + prior_assets) / 2
    if not np.isfinite(assets) or assets <= 0:
        return None

    cash = cash_to_assets(cashflow, balance, quarter)
    previous_cash = cash_to_assets(cashflow, balance, quarter - 4)
    gross = trailing(income, quarter, "CORE_REVENUE") - trailing(income, quarter, "OPERATE_COST")
    surprise = seasonal_profit_change(income, quarter)
    latest_notice = max(table["NOTICE_DATE"].max() for table in (income, cashflow, balance))
    return {"cash": cash, "gross": gross / assets, "earnings": surprise / assets,
            "cash_persistence": np.minimum(cash, previous_cash),
            "asset_discipline": 1 - current_assets / prior_assets if prior_assets > 0 else np.nan,
            "sue": standardized_surprise(income, quarter, surprise),
            "last_notice": latest_notice, "report_date": reported}


def financial_snapshot(members, tables, cutoff, max_age=200):
    results = {code: result for code in members if (result := company_snapshot(code, tables, cutoff, max_age)) is not None}
    columns = [*FEATURES, *EXTRA_FEATURES, "last_notice", "report_date"]
    frame = pd.DataFrame.from_dict(results, orient="index").reindex(index=members, columns=columns)
    for column in ("last_notice", "report_date"):
        frame[column] = pd.to_datetime(frame[column])
    return frame
