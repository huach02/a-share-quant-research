"""Shared prospective signals and validation for manually verified disclosures."""
import csv
from datetime import date, datetime, time, timedelta
from math import isfinite
from urllib.parse import urlparse

import pandas as pd

from additional_factors import market_residual
from download_panel import ROOT


OVERLAY_COVERAGE = .80
DISCLOSURES = ROOT / 'data/raw/paper_disclosures'
OFFICIAL_SITES = ('cninfo.com.cn', 'sse.com.cn', 'szse.cn')
EVENT_COLUMNS = ('code', 'event_id', 'published_at', 'status', 'attributed_yuan', 'months', 'source_url')
COVERAGE_COLUMNS = ('code', 'review_from', 'review_through', 'revenue_ttm_yuan', 'revenue_published_at', 'source_url')


def close_matrix(adjusted):
    return pd.DataFrame({code: frame.close.where(frame.volume.gt(0)) for code, frame in adjusted.items()})


def market_state(closes, volume):
    average = closes.rolling(20, min_periods=20).mean()
    participation = closes.gt(average).where(closes.notna() & average.notna())
    breadth = participation.mean(axis=1).where(participation.count(axis=1).ge(35))
    turnover = volume.rolling(5, min_periods=5).median() / volume.rolling(60, min_periods=60).median()
    breadth_5 = breadth.rolling(5, min_periods=5).mean()
    return pd.DataFrame({'breadth': breadth, 'breadth_5': breadth_5, 'volume_ratio': turnover,
                         'weak': breadth_5.lt(.50) & turnover.lt(.90)})


def shock_factors(closes, market):
    market_return = market.pct_change(fill_method=None)
    residual = closes.pct_change(fill_method=None).apply(market_residual, args=(market_return,))
    shock = market_return.le(-.01)
    # The three subsequent close observations must already exist. Count clustered shocks once.
    new_shock = shock & ~shock.shift(1, fill_value=False).rolling(3, min_periods=1).max().astype(bool)
    recovery = residual.rolling(3, min_periods=3).sum().where(new_shock.shift(3, fill_value=False), axis=0)
    resistance = residual.where(market_return.lt(0), axis=0)
    return {'resilience': resistance.rolling(60, min_periods=12).mean(),
            'repair': recovery.rolling(63, min_periods=2).mean()}


def overlay(base, factor):
    eligible = factor.reindex(base.index)
    if eligible.count() < OVERLAY_COVERAGE * len(base):
        return base
    return (2 * base + eligible.rank(pct=True).sub(.5).fillna(0.)) / 3


def read_disclosures(path, required):
    if not path.is_file():
        return []
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError(f'{path.name} 缺少必需列')
        rows = list(reader)
    for row in rows:
        url = urlparse(row['source_url'])
        hostname = url.hostname or ''
        if url.scheme != 'https' or not any(hostname == site or hostname.endswith('.' + site) for site in OFFICIAL_SITES):
            raise ValueError(f'{path.name} 含非交易所或巨潮资讯披露链接')
        if len(row['code']) != 6 or not row['code'].isascii() or not row['code'].isdigit():
            raise ValueError(f'{path.name} 含无效股票代码')
    return rows


def china_time(value):
    timestamp = datetime.fromisoformat(value)
    if timestamp.utcoffset() != timedelta(hours=8) or 'T' not in value:
        raise ValueError('披露时间需包含时分和 +08:00 时区')
    return timestamp.replace(tzinfo=None)


def positive(value):
    number = float(value)
    if not isfinite(number) or number <= 0:
        raise ValueError('披露金额和履约期需为正数')
    return number


def contract_intensity(codes, day, folder=DISCLOSURES):
    """A verified zero is distinct from an unaudited or unpublished observation."""
    coverage = read_disclosures(folder / 'coverage.csv', COVERAGE_COLUMNS)
    events = read_disclosures(folder / 'contracts.csv', EVENT_COLUMNS)
    first = day - timedelta(days=89)
    cutoff = datetime.combine(day, time(15))
    window_start = datetime.combine(first, time())
    latest_revenue = {}
    for row in coverage:
        ticker = row['code']
        release = china_time(row['revenue_published_at'])
        if (ticker in codes and date.fromisoformat(row['review_from']) <= first and
                china_time(row['review_through']) >= cutoff and release <= cutoff and
                release.date() >= day - timedelta(days=365)):
            previous = latest_revenue.get(ticker)
            if previous is None or release > previous[0]:
                latest_revenue[ticker] = (release, positive(row['revenue_ttm_yuan']))
    latest_event = {}
    first_signed = {}
    observed = set()
    for row in events:
        stamp = china_time(row['published_at'])
        ticker = row['code']
        if ticker not in latest_revenue or stamp > cutoff:
            continue
        key = (ticker, row['event_id'])
        version = (*key, stamp)
        if not key[1] or version in observed or row['status'] not in {'signed', 'cancelled'}:
            raise ValueError('合同记录重复、缺少事件编号或状态无效')
        observed.add(version)
        if row['status'] == 'signed':
            first_signed[key] = min(stamp, first_signed.get(key, stamp))
        if key not in latest_event or stamp > latest_event[key][0]:
            latest_event[key] = (stamp, row)
    result = dict.fromkeys(latest_revenue, 0.)
    for key, (_, row) in latest_event.items():
        ticker, _ = key
        if row['status'] == 'signed' and first_signed[key] >= window_start:
            result[ticker] += positive(row['attributed_yuan']) * min(1., 12 / positive(row['months']))
    return pd.Series({ticker: amount / latest_revenue[ticker][1] for ticker, amount in result.items()}, dtype=float)
