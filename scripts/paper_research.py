"""Historical input and account setup shared by the paper studies."""
from hashlib import sha256
import json

import pandas as pd

from download_intraday_cohort import CACHE as MINUTES
from download_panel import CONFIG
from paper_strategy import initial_state, new_account
from research_panel import load_bars
from run_factor_forward_check import extend_quotes
from run_forward_research import CASES, read_sample


SAMPLES = [*CASES, 'large_2026']
SLIPPAGES = (10, 20)


def study_states(start, mode, executions):
    states = {}
    for slip in SLIPPAGES:
        books = {name: {**new_account(execution), 'slippage_bps': slip} for name, execution in executions.items()}
        states[slip] = initial_state(start, mode, books=books)
    return states


def raw_from_minutes(adjusted):
    snapshot = MINUTES / 'snapshot_2026_2026.json'
    hashes = json.loads(snapshot.read_text(encoding='utf-8'))['sha256']
    raw = {}
    for name, expected in hashes.items():
        code = name.removeprefix('2026_').removesuffix('.csv.gz')
        if code not in adjusted:
            continue
        path = MINUTES / name
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Minute archive checksum failed for {name}')
        frame = pd.read_csv(path, parse_dates=['timestamp'])
        if frame.timestamp.duplicated().any() or not frame.timestamp.is_monotonic_increasing:
            raise ValueError(f'Unexpected minute chronology for {name}')
        session = frame.timestamp.dt.normalize()
        grouped = frame.groupby(session)
        daily = grouped.agg(open=('open', 'first'), close=('close', 'last'), volume=('volume', 'sum'))
        first = grouped.timestamp.first().dt.strftime('%H:%M')
        last = grouped.timestamp.last().dt.strftime('%H:%M')
        raw[code] = daily.loc[first.eq('09:35') & last.eq('15:00')].reindex(adjusted[code].index)
    if len(raw) < 45:
        raise ValueError('Large-cap review has an incomplete minute cohort')
    active = pd.DataFrame({code: frame.open.notna() & frame.volume.gt(0) for code, frame in adjusted.items()})
    known = pd.DataFrame({code: frame.open.notna() & frame.close.notna() & frame.volume.gt(0) for code, frame in raw.items()})
    rate = (known.reindex(columns=active.columns, fill_value=False) & active).sum(axis=1) / active.sum(axis=1)
    if rate.loc['2026'].lt(.90).any():
        raise ValueError('Large-cap review has an incomplete opening/closing quote session')
    return raw


def sample_data(sample):
    if sample != 'large_2026':
        raw, adjusted, market, _ = read_sample(sample)
        return raw, adjusted, market
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    adjusted, market = extend_quotes(load_bars(config)[0], config['conversion']['from'])
    return raw_from_minutes(adjusted), adjusted, market
