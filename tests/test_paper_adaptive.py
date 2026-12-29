from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from paper_adaptive import BASE_WEIGHTS, adaptive_weights, factor_groups, rank_evidence
from paper_strategy import combined


class AdaptiveFactorTest(unittest.TestCase):
    def test_default_groups_reproduce_the_existing_composite(self):
        ranks = pd.DataFrame({'momentum_12_1': [.1, .2], 'momentum_6_1': [.3, -.1],
                              'reversal_1m': [.4, -.2], 'low_idio_vol': [.2, .3],
                              'volume_pressure': [-.4, .4]})
        pd.testing.assert_series_equal(factor_groups(ranks) @ BASE_WEIGHTS, combined(ranks))

    def test_future_evidence_cannot_change_past_weights(self):
        dates = pd.to_datetime(['2025-02-05', '2025-03-05', '2025-04-03', '2025-05-07',
                                '2025-06-04', '2025-07-03', '2025-08-04'])
        evidence = pd.DataFrame([[.20, -.20, 0, 0]] * len(dates), columns=BASE_WEIGHTS.index, index=dates)
        day = pd.Timestamp('2025-07-31')
        weights, used = adaptive_weights(evidence, day)
        self.assertEqual(used, 6)
        self.assertGreater(weights['trend'], BASE_WEIGHTS['trend'])
        self.assertLess(weights['reversal'], BASE_WEIGHTS['reversal'])
        self.assertAlmostEqual(weights.sum(), 1.)
        evidence.loc['2025-08-04'] = [-1, 1, 1, 1]
        pd.testing.assert_series_equal(adaptive_weights(evidence, day)[0], weights)
        pd.testing.assert_series_equal(adaptive_weights(evidence, pd.Timestamp('2025-06-30'))[0], BASE_WEIGHTS)

    def test_rank_evidence_requires_thirty_pairs(self):
        outcome = pd.Series(range(30), dtype=float)
        groups = pd.DataFrame({'trend': outcome, 'reversal': -outcome, 'low_vol': outcome, 'volume': -outcome})
        evidence = rank_evidence(groups, outcome)
        self.assertAlmostEqual(evidence['trend'], 1.)
        self.assertAlmostEqual(evidence['reversal'], -1.)
        self.assertTrue(rank_evidence(groups, outcome.iloc[:-1]).isna().all())


if __name__ == '__main__':
    unittest.main()
