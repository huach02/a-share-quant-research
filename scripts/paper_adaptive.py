"""Weight monthly factor families using only fully realized rank evidence."""
import pandas as pd

from paper_strategy import MIN_SIGNAL_NAMES, VOLUME_FACTOR, factor_ranks


BASE_WEIGHTS = pd.Series({'trend': 2 / 9, 'reversal': 2 / 9, 'low_vol': 2 / 9, 'volume': 1 / 3})


def factor_groups(ranks):
    return pd.DataFrame({'trend': ranks[['momentum_12_1', 'momentum_6_1']].mean(axis=1),
                         'reversal': ranks['reversal_1m'], 'low_vol': ranks['low_idio_vol'],
                         'volume': ranks[VOLUME_FACTOR]})


def adaptive_weights(evidence, signal):
    observed = evidence.loc[:signal].tail(12).dropna()
    count = len(observed)
    if count < 6:
        return BASE_WEIGHTS.copy(), count
    shrunken_ic = observed.mean() * count / (count + 6)
    scale = 1 + (shrunken_ic / .10).clip(-.50, .50)
    weights = BASE_WEIGHTS * scale
    return weights / weights.sum(), count


def rank_evidence(groups, outcome):
    paired = groups.join(outcome.rename('realized')).dropna()
    if len(paired) < 30:
        return pd.Series(float('nan'), index=BASE_WEIGHTS.index)
    ranked = paired.rank()
    return ranked[BASE_WEIGHTS.index].corrwith(ranked['realized'])


def adaptive_schedule(adjusted, calendar, inputs):
    """Return signal-close rankings and the dated weights used by each ranking."""
    ends = [i for i in range(len(calendar) - 1) if calendar[i].month != calendar[i + 1].month]
    opening = pd.DataFrame({code: frame.open.where(frame.volume.gt(0)) for code, frame in adjusted.items()})
    opening = opening.reindex(calendar)
    previous = None
    snapshots = {}
    for position in ends:
        day = calendar[position]
        ranks = factor_ranks(inputs, day, minimum=0)
        # Early archive months may predate the factor warm-up.
        if len(ranks) < MIN_SIGNAL_NAMES:
            previous = None
            continue
        groups = factor_groups(ranks)
        smoothed = groups if previous is None else (2 * groups + previous.reindex(groups.index).fillna(groups)) / 3
        snapshots[position] = smoothed
        previous = groups

    observations = {}
    for start, end in zip(ends, ends[1:]):
        if start not in snapshots or end + 2 >= len(calendar):
            continue
        # Both legs use the original two-session entry lag. This observation is born at the second opening.
        outcome = opening.iloc[end + 2].div(opening.iloc[start + 2]).sub(1)
        observations[calendar[end + 2]] = rank_evidence(snapshots[start], outcome)
    evidence = pd.DataFrame.from_dict(observations, orient='index', columns=BASE_WEIGHTS.index).sort_index()
    evidence.index = pd.DatetimeIndex(evidence.index)
    scores, records = {}, {}
    for position, groups in snapshots.items():
        day = calendar[position]
        weights, count = adaptive_weights(evidence, day)
        scores[day] = groups @ weights
        records[day] = {'date': str(day.date()), 'evidence_months': count, **weights.to_dict()}
    return scores, records
