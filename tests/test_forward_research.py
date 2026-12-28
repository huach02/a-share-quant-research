import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from run_forward_research import market_state, shock_factors


class ForwardResearchTest(unittest.TestCase):
    def test_recovery_uses_the_third_close_and_no_future_inputs(self):
        dates = pd.bdate_range('2025-01-01', periods=125)
        returns = pd.Series(np.resize([.003, -.002, .002, -.003], len(dates)), index=dates)
        returns.iloc[[79, 99]] = -.025
        market = 100 * (1 + returns).cumprod()
        stock_return = .7 * returns + .0005
        stock_return.iloc[100:103] += .012
        prices = pd.DataFrame({'000001': 10 * (1 + stock_return).cumprod()})

        original = shock_factors(prices, market)
        self.assertTrue(pd.isna(original['repair'].iloc[101, 0]))
        self.assertTrue(pd.notna(original['repair'].iloc[102, 0]))
        altered = prices.copy()
        altered.iloc[103:] *= 2
        changed = shock_factors(altered, market)
        for name in original:
            pd.testing.assert_frame_equal(original[name].iloc[:103], changed[name].iloc[:103])

    def test_weak_market_requires_both_conditions(self):
        dates = pd.bdate_range('2025-01-01', periods=75)
        prices = pd.DataFrame(np.tile(np.arange(100., 25., -1.)[:, None], (1, 40)), index=dates)
        volume = pd.Series(100., index=dates)
        self.assertFalse(market_state(prices, volume).weak.iloc[-1])
        volume.iloc[-5:] = 80
        self.assertTrue(market_state(prices, volume).weak.iloc[-1])
        self.assertFalse(market_state(200 - prices, volume).weak.iloc[-1])


if __name__ == '__main__':
    unittest.main()
