from pathlib import Path
import sys
import unittest
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_signals import build_signals


class SignalTimingTest(unittest.TestCase):
    def sample(self):
        return pd.DataFrame({
            "date": pd.bdate_range("2020-01-01", periods=100),
            "code": "sh.600000", "close": [10 + i * .1 for i in range(100)],
            "tradestatus": "1",
        })

    def test_future_prices_do_not_change_past_signals(self):
        original = self.sample()
        changed = original.copy()
        changed.loc[80:, "close"] *= 3
        left = build_signals(original, 20, 60)
        right = build_signals(changed, 20, 60)
        pd.testing.assert_frame_equal(left.loc[:79], right.loc[:79])

    def test_warmup_not_filled_and_order_date_after_signal(self):
        result = build_signals(self.sample(), 20, 60)
        self.assertTrue(result.loc[:58, "signal_at_close"].isna().all())
        self.assertEqual(result.loc[59, "signal_at_close"], 1)
        self.assertTrue((result["earliest_order_date"].dropna() > result["date"].iloc[:-1]).all())
        self.assertTrue(pd.isna(result.iloc[-1]["earliest_order_date"]))


if __name__ == "__main__":
    unittest.main()
