from pathlib import Path
import sys
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from research_panel import rebalance_dates
from run_rebalance_comparison import comparison_dates


class RebalanceCalendarTest(unittest.TestCase):
    def test_weekly_execution_uses_actual_sessions_over_holidays(self):
        calendar = pd.to_datetime(["2024-09-27", "2024-09-30", "2024-10-08", "2024-10-09",
                                   "2024-10-11", "2024-10-14"])
        pairs = rebalance_dates(calendar, "W-SUN")
        self.assertEqual(pairs["execution"].tolist(), list(calendar[[1, 2, 5]]))
        self.assertEqual(pairs["signal"].tolist(), list(calendar[[0, 1, 4]]))

    def test_both_frequencies_start_at_same_midweek_monthly_rebalance(self):
        calendar = pd.to_datetime(["2024-07-30", "2024-07-31", "2024-08-01", "2024-08-02", "2024-08-05"])
        config = {"evaluation_start": "2024-08-01", "signal_start": "2020-04-01"}
        dates = comparison_dates(calendar, config)
        pd.testing.assert_series_equal(dates["monthly"].iloc[0], dates["weekly"].iloc[0])
        self.assertEqual(dates["weekly"]["execution"].tolist(), list(calendar[[2, 4]]))
        self.assertEqual(dates["weekly"]["signal"].tolist(), list(calendar[[1, 3]]))


if __name__ == "__main__":
    unittest.main()
