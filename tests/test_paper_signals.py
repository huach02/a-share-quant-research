from contextlib import closing
from copy import deepcopy
from datetime import date
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from paper_signals import contract_intensity
from paper_frequency import FORWARD_FREQUENCY
from paper_strategy import SIGNAL_BOOKS, advance, initial_state
import run_paper


class PaperSignalTest(unittest.TestCase):
    def test_forward_overlays_use_own_ranks_and_wait_for_funded_disclosures(self):
        codes = [f'{number:06d}' for number in range(50)]
        base = pd.Series(range(50), index=codes)
        price = {code: (10., 10.) for code in codes}
        risk = pd.Series(1., index=codes)
        state = initial_state('2026-12-31', 'forward')
        variants = {'resilience': -base, 'repair': base}
        advance(state, '2026-12-31', price, price, (base, risk), signal_ranks=variants)
        books = state['books']
        self.assertEqual(set(books['candidate']['targets']), set(codes[-10:]))
        self.assertEqual(set(books['resilience']['targets']), set(codes[:10]))
        self.assertEqual(set(books['repair']['targets']), set(codes[-10:]))
        self.assertEqual(books['contracts']['pending'], [])
        advance(state, '2027-01-04', price, price)
        advance(state, '2027-01-05', price, price)
        self.assertEqual({row['book'] for row in state['orders']}, set(books) - {'contracts'} - FORWARD_FREQUENCY.keys())
        with patch.object(run_paper, 'contract_intensity', return_value=base.iloc[:40].astype(float)):
            accepted, status = run_paper.contract_observation(codes, date(2027, 1, 29))
        self.assertEqual(status['mode'], '启用')
        variants['contracts'] = accepted
        advance(state, '2027-01-29', price, price, (base, risk), signal_ranks=variants)
        self.assertEqual(len(books['contracts']['pending']), 10)

    def test_migration_preserves_history_and_does_not_retroactively_trade(self):
        old = initial_state('2026-12-24', 'replay')
        old['mode'] = 'forward'
        advance(old, '2026-12-24', {}, {})
        advance(old, '2026-12-25', {}, {})
        with TemporaryDirectory() as temp, patch.object(run_paper, 'OUTPUT', Path(temp)):
            with closing(run_paper.database()) as db:
                run_paper.persist(db, old, None)
            new = run_paper.adapt_forward_state()
            self.assertEqual(new['history'][0], old['history'][0])
            self.assertEqual(new['orders'], [])
            self.assertEqual(new['books']['candidate'], old['books']['candidate'])
            self.assertTrue(set(SIGNAL_BOOKS) <= new['history'][-1]['books'].keys())
            self.assertEqual(run_paper.adapt_forward_state(), deepcopy(new))

    def test_contract_cutoff_handles_duplicates_cancellations_and_unknown_coverage(self):
        official = 'https://www.cninfo.com.cn/new/index'
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            coverage = ('code,review_from,review_through,revenue_ttm_yuan,revenue_published_at,source_url\n' +
                        ''.join(f'{ticker},2026-10-01,2026-12-31T15:00:00+08:00,1000000,2026-10-30T18:00:00+08:00,{official}\n'
                                for ticker in ['000001', '000002', '000003']))
            (folder / 'coverage.csv').write_text(coverage, encoding='utf-8')
            events = [
                ('000001', 'eligible', '2026-12-10T12:00:00', 'signed', 200000, 24),
                ('000001', 'eligible', '2026-12-31T16:00:00', 'cancelled', '', ''),
                ('000002', 'cancelled', '2026-12-10T12:00:00', 'signed', 300000, 12),
                ('000002', 'cancelled', '2026-12-31T14:59:59', 'cancelled', '', ''),
                ('000003', 'old', '2026-09-01T12:00:00', 'signed', 300000, 12),
                ('000003', 'old', '2026-12-20T12:00:00', 'signed', 400000, 12),
            ]
            header = 'code,event_id,published_at,status,attributed_yuan,months,source_url\n'
            text = ''.join(f'{code},{event},{when}+08:00,{status},{amount},{months},{official}\n'
                           for code, event, when, status, amount, months in events)
            path = folder / 'contracts.csv'
            path.write_text(header + text, encoding='utf-8')
            codes = ('000001', '000002', '000003', '000004')
            values = contract_intensity(codes, date(2026, 12, 31), folder)
            self.assertEqual(values.to_dict(), {'000001': .10, '000002': 0., '000003': 0.})
            path.write_text(header + text + text.splitlines(keepends=True)[0], encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '重复'):
                contract_intensity(codes, date(2026, 12, 31), folder)


if __name__ == '__main__':
    unittest.main()
