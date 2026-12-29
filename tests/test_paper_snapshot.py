import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

import run_paper


class PaperSnapshotTest(unittest.TestCase):
    def test_bundle_includes_every_study_and_cash_adjusted_controls(self):
        data = run_paper.study_snapshot()
        self.assertEqual(data.keys(), run_paper.STUDIES.keys())
        review = data['strategy_review']
        self.assertEqual(review['controls_per_case'], 32)
        self.assertEqual(len(review['results']), 12)
        self.assertTrue(all('control_residual' in row for row in review['results']))

    def test_local_study_overrides_only_its_bundled_table(self):
        bundled = run_paper.study_snapshot()
        fresh = {'metrics': []}
        with TemporaryDirectory() as directory, patch.object(run_paper, 'OUTPUT', Path(directory)):
            path = Path(directory) / run_paper.STUDIES['frequency']
            path.write_text(json.dumps(fresh), encoding='utf-8')
            result = run_paper.local_studies(bundled)
        self.assertEqual(result['frequency'], fresh)
        self.assertEqual(result['strategy_review'], bundled['strategy_review'])


if __name__ == '__main__':
    unittest.main()
