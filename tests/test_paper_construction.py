from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from paper_construction import bounded_risk_weights, forward_attribution, lot_aware_targets, target_risk
from paper_strategy import new_account
from run_construction_study import decision


class PortfolioConstructionTest(unittest.TestCase):
    def test_risk_weights_are_bounded_and_ignore_future_returns(self):
        dates = pd.bdate_range('2025-01-01', periods=155)
        rng = np.random.default_rng(17)
        codes = [f'{n:06d}' for n in range(10)]
        market = pd.Series(rng.normal(0, .01, len(dates)), index=dates)
        noise = pd.DataFrame(rng.normal(0, 1., (len(dates), len(codes))), index=dates, columns=codes)
        noise *= np.linspace(.004, .03, len(codes))
        returns = noise.add(market, axis=0)
        reference = pd.Series(.095, index=codes)
        day = dates[130]
        original = (returns, market, noise.clip(upper=0))
        weights, covariance, accepted = bounded_risk_weights(reference, original, day)
        self.assertTrue(accepted)
        self.assertAlmostEqual(weights.sum(), .95)
        self.assertTrue(weights.between(.95 * .07 - 1e-8, .95 * .13 + 1e-8).all())
        self.assertLess(target_risk(weights, covariance), target_risk(reference, covariance))
        altered = tuple(values.copy() for values in original)
        for values in altered:
            values.loc[values.index > day] *= 30
        pd.testing.assert_series_equal(weights, bounded_risk_weights(reference, altered, day)[0])

    def test_lot_screen_protects_existing_names_and_caps_substitutes(self):
        codes = [f'{n:06d}' for n in range(25)]
        scores = pd.Series(range(25, 0, -1), index=codes)
        quotes = dict.fromkeys(codes, 50.) | dict.fromkeys(codes[10:15], 9.)
        account = new_account()
        account['units'][codes[9]] = 100
        account['marks'][codes[9]] = 50
        account['cash'] -= 5000
        selected, switched = lot_aware_targets(scores, account, quotes, .95, 10, 15)
        self.assertEqual(switched, 2)
        self.assertEqual(len(selected), 10)
        self.assertIn(codes[9], selected.index)
        self.assertAlmostEqual(selected.sum(), .95)
        self.assertEqual(len(set(selected.index) & set(codes[10:15])), 2)

    def test_stronger_late_sample_cannot_override_development_selection(self):
        rows = []
        cases = [('development', 'dev', {'baseline': .04, 'downside_mix': .05, 'lot_aware': .03}),
                 ('review', 'late_a', {'baseline': .04, 'downside_mix': .06, 'lot_aware': .09}),
                 ('review', 'late_b', {'baseline': .04, 'downside_mix': .02, 'lot_aware': .08})]
        for stage, sample, results in cases:
            rows.extend({'stage': stage, 'sample': sample, 'slippage': slip, 'strategy': strategy, 'net': result}
                        for slip in (10, 20) for strategy, result in results.items())
        result = decision(rows)
        self.assertEqual(result['candidate'], 'downside_mix')
        self.assertFalse(result['qualified'])

    def test_forward_attribution_uses_prior_cash_and_requires_a_paired_close(self):
        def point(date, base, alternate, benchmark=None):
            def book(nav, cash):
                return {'nav': nav, 'cash': cash, 'positions': int(nav > cash)}

            return {'date': date, 'benchmark_return': benchmark,
                    'books': {'candidate': book(*base), 'alternate': book(*alternate)}}

        cash = (100, 100)
        history = [point('2027-01-05', cash, cash),
                   point('2027-01-06', cash, cash, .04),
                   point('2027-01-07', (100, 20), (100, 10)),
                   point('2027-01-08', (101, 50), (103, 60), .05)]
        result = forward_attribution(history)['alternate']
        self.assertEqual(result['days'], 1)
        self.assertEqual(result['last'], '2027-01-08')
        self.assertAlmostEqual(result['relative'], .02)
        self.assertAlmostEqual(result['cash_proxy'], .005)
        self.assertAlmostEqual(result['remainder'], .015)


if __name__ == '__main__':
    unittest.main()
