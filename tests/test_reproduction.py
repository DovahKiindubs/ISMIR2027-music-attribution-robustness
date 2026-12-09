import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from music_attribution.analysis.summarize import aggregate, load_run


class ResultIntegrityTest(unittest.TestCase):
    def fixture(self, directory):
        rows = [dict(segment_id='a', status='ok', manifest_sha256='hash', scorer='proto',
                     target_class='near', budget_db='12', manifest_rank_match='True',
                     before_target_rank='2', after_target_rank='1', attack_success='True',
                     snr_db='8', kernel_l2_sq='.1'),
                dict(segment_id='b', status='skipped_target_missing')]
        self.write_rows(directory, rows)
        (directory / 'run.json').write_text(json.dumps(dict(num_requested=2,
            num_completed=1, num_success=1, scorer='proto', target_class='near',
            budget_db=12, manifest_sha256='hash')))
        return rows

    def write_rows(self, directory, rows):
        with (directory / 'summary.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)

    def load(self, directory):
        return load_run(directory, scorer='proto', budget=12, expected_segments=2)[0]

    def test_skipped_attacks_stay_in_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp); self.fixture(directory)
            summary = aggregate(self.load(directory))
            self.assertEqual(summary['asr_percent'], 50)
            self.assertEqual(summary['median_snr_db'], 8)

    def test_partial_duplicate_mixed_and_false_success_are_rejected(self):
        for mutation in ('partial', 'duplicate', 'manifest', 'success'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp); rows = self.fixture(directory)
                if mutation == 'partial': rows.pop()
                elif mutation == 'duplicate': rows[1]['segment_id'] = 'a'
                elif mutation == 'manifest': rows[0]['manifest_sha256'] = 'changed'
                else: rows[0]['after_target_rank'] = '2'
                self.write_rows(directory, rows)
                with self.assertRaises(ValueError): self.load(directory)

    def test_zero_success_has_no_distortion_median(self):
        result = aggregate([dict(status='ok', success=False)])
        self.assertEqual(result['asr_percent'], 0)
        self.assertIsNone(result['median_snr_db'])
