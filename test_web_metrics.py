import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import web_app


class EvaluationMetricsTest(unittest.TestCase):
    def test_verdicts_labels_and_formulas(self):
        records = [{'results': [
            {'verdict': 'REJECT_GATE1', 'ground_truth': 'faulty'},
            {'verdict': 'REJECT_GATE2', 'ground_truth': 'golden'},
            {'verdict': 'REJECT_MODEL', 'ground_truth': 'faulty'},
            {'verdict': 'REJECT', 'ground_truth': 'golden'},
            {'verdict': 'PASS', 'ground_truth': 'faulty'},
            {'verdict': 'PASS', 'ground_truth': 'golden'},
            {'verdict': 'REJECT_GATE2'},
            {'verdict': 'ERROR', 'ground_truth': 'faulty'},
        ]}]
        m = web_app.metrics_from_records(records)
        self.assertEqual([m[k] for k in ('true_positive', 'false_positive', 'true_negative', 'false_negative')], [2, 2, 1, 1])
        self.assertEqual((m['labeled'], m['pending'], m['errors']), (6, 1, 1))
        self.assertAlmostEqual(m['precision'], 1/2)
        self.assertAlmostEqual(m['recall'], 2/3)
        self.assertAlmostEqual(m['accuracy'], 1/2)
        self.assertAlmostEqual(m['f1'], 4/7)

    def test_evaluation_and_csv_use_same_counts_after_relabel(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(web_app, 'EVAL_ROOT', Path(tmp)):
            record = {'inspection_id': 'a' * 32, 'mode': 'ssim', 'sample_id': '1',
                      'results': [{'index': 1, 'verdict': 'REJECT_GATE2'}]}
            web_app.write_json(Path(tmp) / 'ssim' / 'inspections' / ('a' * 32 + '.json'), record)
            web_app.label_result({'inspection_id': 'a' * 32, 'index': 1, 'truth': 'golden'})
            m = web_app.evaluation_metrics('ssim', '1')
            self.assertEqual(m['counts']['false_positive'], 1)
            self.assertEqual(m['accuracy'], 0)
            self.assertIn('overall,,0,1,0,0,1,0,0', (Path(tmp) / 'ssim' / 'performance.csv').read_text())
            web_app.label_result({'inspection_id': 'a' * 32, 'index': 1, 'truth': 'faulty'})
            m = web_app.evaluation_metrics('ssim')
            self.assertEqual(m['counts']['true_positive'], 1)
            self.assertEqual(m['counts']['false_positive'], 0)
            self.assertEqual(m['f1'], 1)

    def test_undefined_metrics(self):
        m = web_app.metrics_from_records([{'results': [{'verdict': 'PASS', 'ground_truth': 'golden'}]}])
        self.assertIsNone(m['precision'])
        self.assertIsNone(m['recall'])
        self.assertIsNone(m['f1'])
        self.assertEqual(m['accuracy'], 1)


if __name__ == '__main__':
    unittest.main()
