from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_portfolio_refinement import risk_inputs


class PortfolioRefinementTest(unittest.TestCase):
    def test_close_time_risk_and_cash_estimate_ignore_future_rows(self):
        index = pd.bdate_range("2024-01-01", periods=340)
        close = pd.Series(np.exp(np.sin(np.arange(len(index)) / 3) * .03), index=index)
        bars = {"A": pd.DataFrame({"close": close, "volume": 100})}
        signals = pd.DataFrame({"signal": index[[260, 280, 300]], "execution": index[[261, 281, 301]]})
        sizing, risk, control, lagged = risk_inputs(bars, close, signals)
        altered = close.copy()
        altered.loc[index[301]:] *= 8
        newer = risk_inputs({"A": bars["A"].assign(close=altered)}, altered, signals)
        pd.testing.assert_series_equal(sizing[index[301]], newer[0][index[301]])
        self.assertEqual(risk, newer[1])
        self.assertEqual(control, newer[2])
        self.assertEqual(lagged, newer[3])
        self.assertEqual(control[index[301]], (risk[index[261]] + risk[index[281]]) / 2)
        self.assertEqual(lagged[index[301]], risk[index[281]])
