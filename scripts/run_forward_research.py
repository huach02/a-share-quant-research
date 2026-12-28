"""Compare two shock-related signals and a market breadth rule, without submitting orders."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import json

import numpy as np
import pandas as pd

from additional_factors import market_residual
from download_fundamental_inputs import MID_CACHE
from download_panel import CACHE, CONFIG, ROOT
from paper_data import MEMBERS, SAMPLES, archived_raw, online_series, previous_month_signal, replay_quotes, session_quotes, symbol
from paper_strategy import CAPITAL, EXPOSURE, NAME_COUNT, advance, date_ranks, factor_inputs, initial_state
from research_panel import load_bars
from run_factor_forward_check import read_quotes


OUTPUT = ROOT / 'reports/local/forward_research'
CASES = ['large_2023', 'large_2024', *SAMPLES]
VARIANTS = ['base', 'resilience', 'repair', 'breadth_gate', 'fixed_85']
FIXED_EXPOSURES = {'base': EXPOSURE, 'resilience': EXPOSURE, 'repair': EXPOSURE, 'fixed_85': .85}
INDICES = {'csi300': 'sh000300', 'csi500': 'sh000905', 'csi1000': 'sh000852', 'chinext': 'sz399006', 'star50': 'sh000688'}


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
    # Count clustered selloffs once. The recovery observation is known only after the third close.
    shock = market_return.le(-.01)
    new_shock = shock & ~shock.shift(1, fill_value=False).rolling(3, min_periods=1).max().astype(bool)
    recovery = residual.rolling(3, min_periods=3).sum().where(new_shock.shift(3, fill_value=False), axis=0)
    resistance = residual.where(market_return.lt(0), axis=0)
    return {'resilience': resistance.rolling(60, min_periods=12).mean(),
            'repair': recovery.rolling(63, min_periods=2).mean()}


def read_sample(sample):
    if sample.startswith('large'):
        config = json.loads(CONFIG.read_text(encoding='utf-8'))
        adjusted, market = load_bars(config)
        raw = archived_raw(sample, adjusted)
        volume = read_quotes(CACHE / 'sh000300_raw.csv').volume
    else:
        raw, adjusted, market = replay_quotes(sample)
        volume = read_quotes(MID_CACHE / 'sh000905_raw.csv').volume
    return raw, adjusted, market, volume.reindex(market.index)


def single_book(start):
    state = initial_state(start, 'research')
    state['books'] = {'candidate': state['books']['candidate']}
    return state


def overlay(base, factor):
    eligible = factor.reindex(base.index)
    if eligible.count() < .80 * len(base):
        return base
    return (2 * base + eligible.rank(pct=True).sub(.5).fillna(0.)) / 3


def study(sample):
    raw, adjusted, market, volume = read_sample(sample)
    closes = close_matrix(adjusted)
    states = market_state(closes, volume)
    factors = shock_factors(closes, market)
    inputs = factor_inputs(adjusted, market)
    dates = market.index[market.index.year == int(sample[-4:])]
    books = {name: single_book(str(dates[0].date())) for name in VARIANTS}
    observations = []
    for index, day in enumerate(dates):
        month_end = index + 1 < len(dates) and dates[index + 1].month != day.month
        ranks = {}
        if month_end:
            core, risk = date_ranks(inputs, day, previous_month_signal(day, market.index))
            ranks = dict.fromkeys(VARIANTS, (core, risk))
            for key, factor in factors.items():
                values = factor.loc[day]
                ranks[key] = (overlay(core, values), risk)
                coverage = float(values.reindex(core.index).notna().mean())
                observations.append({'sample': sample, 'date': day, 'factor': key,
                                     'coverage': coverage, 'used': coverage >= .80})
        raws, adjs = session_quotes(raw, day), session_quotes(adjusted, day)
        shared = None
        for name, state in books.items():
            if name == 'breadth_gate':
                exposure = .75 if states.at[day, 'weak'] else EXPOSURE
            else:
                exposure = FIXED_EXPOSURES[name]
            names = shared if name in {'breadth_gate', 'fixed_85'} else None
            advance(state, str(day.date()), raws, adjs, ranks.get(name), exposure=exposure, selected=names)
            if month_end and name == 'base':
                targets = state['books']['candidate']['targets']
                shared = pd.Series(1 / NAME_COUNT, index=list(targets))
    curves = []
    rows = []
    for name, state in books.items():
        frame = pd.DataFrame([{'date': point['date'], **point['books']['candidate']} for point in state['history']])
        equity = pd.concat([pd.Series([CAPITAL]), frame.nav], ignore_index=True)
        rows.append({'sample': sample, 'strategy': name, 'net': equity.iloc[-1] / CAPITAL - 1,
                     'drawdown': (equity / equity.cummax() - 1).min(), 'cash': (frame.cash / frame.nav).mean(),
                     'turnover': frame.turnover.mean() * 252, 'fees': sum(row['fee'] for row in state['orders']),
                     'risk_months': sum(states.at[day, 'weak'] for day in dates[:-1] if dates[dates.get_loc(day) + 1].month != day.month)})
        curves.append(frame.assign(sample=sample, strategy=name))
    return pd.DataFrame(rows), pd.concat(curves, ignore_index=True), pd.DataFrame(observations)


def compare_months(daily):
    accounts = daily.pivot(index=['sample', 'date'], columns='strategy', values='nav')
    previous = accounts.groupby(level='sample').shift().fillna(CAPITAL)
    log_returns = np.log(accounts / previous)
    monthly = log_returns.groupby([accounts.index.get_level_values('sample'),
                                   accounts.index.get_level_values('date').str[:7]]).sum()
    excess = monthly.drop(columns='base').sub(monthly.base, axis=0)
    rows = []
    for sample, frame in excess.groupby(level='sample'):
        for strategy in frame:
            comparison = frame[strategy]
            largest_lift = max(0., comparison.max())
            rows.append({'sample': sample, 'strategy': strategy, 'positive_months': int(comparison.gt(0).sum()),
                         'log_excess': comparison.sum(), 'best_month': comparison.idxmax()[1],
                         'best_month_lift': largest_lift, 'without_best_month': comparison.sum() - largest_lift})
    return pd.DataFrame(rows)


def snapshot_stats(indices, adjusted, day, source):
    index = indices['csi500']
    if any(len(frame) < 61 or frame.index[-1] != day for frame in indices.values()):
        raise ValueError('Cannot verify all included indices on the requested close')
    closes = close_matrix(adjusted)
    observed = market_state(closes, index.volume).loc[day]
    if closes.loc[day].count() < 45 or observed.isna().any():
        raise ValueError('Incomplete stock-pool breadth observation')
    market_stats = {}
    for key, frame in indices.items():
        market_stats[key] = {'close': float(frame.close.iloc[-1]),
                             **{f'return_{n}': float(frame.close.iloc[-1] / frame.close.iloc[-1-n] - 1)
                                for n in (5, 20, 60)}}
    return {'asof': str(day.date()), 'source': source, 'indices': market_stats,
            'cohort_valid_closes': int(closes.loc[day].count()), 'cohort_breadth_above_20d': float(observed.breadth),
            'cohort_breadth_5d': float(observed.breadth_5), 'csi500_volume_5d_to_60d': float(observed.volume_ratio),
            'scenario': 'weak' if observed.weak else 'normal'}


def market_snapshot(asof, archived):
    day = pd.Timestamp(asof)
    if archived:
        from run_factor_forward_check import EXTENSION, merge_quotes

        _, adjusted, _ = replay_quotes('third_2025')
        large = merge_quotes(read_quotes(CACHE / 'sh000300_raw.csv'), read_quotes(EXTENSION / 'sh000300_raw.csv'))
        indices = {'csi300': large.loc[:day], 'csi500': read_quotes(MID_CACHE / 'sh000905_raw.csv').loc[:day]}
        return snapshot_stats(indices, adjusted, day, '本地历史行情归档')

    first = asof - timedelta(days=185)
    indices = {name: online_series(ticker, first, asof) for name, ticker in INDICES.items()}
    index = indices['csi500']

    def stock(code):
        return code, online_series(symbol(code), first, asof, 'hfq').reindex(index.index)

    with ThreadPoolExecutor(max_workers=3) as executor:
        adjusted = dict(executor.map(stock, MEMBERS))
    return snapshot_stats(indices, adjusted, day, '腾讯证券历史日线')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['replay', 'snapshot'])
    parser.add_argument('--asof', type=date.fromisoformat, help='Confirmed trading session for snapshot')
    parser.add_argument('--archive', action='store_true', help='Read the local index and cohort snapshot')
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.command == 'snapshot':
        if args.asof is None:
            parser.error('snapshot requires --asof YYYY-MM-DD')
        snapshot = json.dumps(market_snapshot(args.asof, args.archive), indent=2, ensure_ascii=False, allow_nan=False)
        (OUTPUT / 'market.json').write_text(snapshot, encoding='utf-8')
        print(snapshot)
    else:
        reports, curves, coverage = [], [], []
        for sample in CASES:
            metrics, daily, observed = study(sample)
            print(metrics.to_string(index=False, float_format=lambda value: f'{value:.4f}'), flush=True)
            reports.append(metrics)
            curves.append(daily)
            coverage.append(observed)
        for name, frames in [('replay_metrics', reports), ('replay_daily', curves), ('factor_coverage', coverage)]:
            pd.concat(frames, ignore_index=True).to_csv(OUTPUT / f'{name}.csv', index=False)
        compare_months(pd.concat(curves, ignore_index=True)).to_csv(OUTPUT / 'paired_months.csv', index=False)


if __name__ == '__main__':
    main()
