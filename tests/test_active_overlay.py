from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from active_overlay import compact_target, completed_ic_weights, optimize_target


class ActiveOverlayTest(unittest.TestCase):
    def test_constraints_hold_and_cost_penalty_reduces_requested_trading(self):
        names = [f"A{i:02}" for i in range(40)]
        scores = pd.Series(np.arange(40), index=names)
        reference = pd.Series(1 / 40, index=names)
        covariance = pd.DataFrame(np.diag(np.linspace(.15, .20, 40)), index=names, columns=names)
        beta = pd.Series(np.linspace(.7, 1.3, 40), index=names)
        vol = pd.Series(np.linspace(.3, .6, 40), index=names)
        trial = optimize_target(scores, reference, (covariance, beta, vol), 0)
        reduced, audit = optimize_target(scores, reference, (covariance, beta, vol), .016)
        self.assertAlmostEqual(reduced.sum(), 1)
        self.assertTrue(reduced.between(0, .060001).all())
        self.assertLessEqual(audit["target_te"], .060001)
        self.assertLessEqual(abs(audit["target_beta"]), .100001)
        self.assertLessEqual(abs(audit["volatility_tilt"]), .200001)
        self.assertLess(audit["target_turnover"], trial[1]["target_turnover"])

    def test_ic_training_excludes_unfinished_returns(self):
        ends = pd.date_range("2022-01-01", periods=15, freq="MS")
        data = pd.DataFrame({"exit": ends, "slow": .01, "fast": -.01})
        prior = pd.Series({"slow": .5, "fast": .5})
        known, last = completed_ic_weights(data, ends[12], prior)
        data.loc[data.exit.gt(last), "slow"] = -.8
        pd.testing.assert_series_equal(known, completed_ic_weights(data, ends[12], prior)[0])
        self.assertEqual(last, ends[12])

    def test_compact_portfolio_retains_risk_bucket_budgets(self):
        names = [f"A{i:02}" for i in range(40)]
        scores = pd.Series(np.arange(40), index=names)
        held = pd.Series({"A05": .04})
        compact = compact_target(scores, held, scores)
        self.assertIn("A05", compact)
        self.assertEqual(len(compact), 16)
        for bucket in np.array_split(names, 4):
            self.assertAlmostEqual(compact.reindex(bucket).sum(), .25)
