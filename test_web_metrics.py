import json
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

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

    def test_timing_csv_preserves_each_detection_and_old_records(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(web_app, 'EVAL_ROOT', Path(tmp)):
            record = {'inspection_id': 'a' * 32, 'sample_id': '1', 'results': [
                {'index': 1, 'verdict': 'PASS', 'computation_time_ms': 12.5},
                {'index': 2, 'verdict': 'PASS', 'computation_time_ms': 7.25},
                {'index': 3, 'verdict': 'PASS'},
            ]}
            web_app.write_json(Path(tmp) / 'convnext' / 'inspections' / ('a' * 32 + '.json'), record)
            web_app.update_csv_reports('convnext')
            with (Path(tmp) / 'pairnet' / 'sample_1' / 'computation_times.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row['detection'] for row in rows], ['1', '2', '3'])
            self.assertEqual([row['computation_time_ms'] for row in rows], ['12.5', '7.25', ''])


class DatasetCropTest(unittest.TestCase):
    def files(self, root):
        return sorted(str(p.relative_to(root)) for p in root.rglob('*') if p.is_file())

    def test_crops_are_filed_by_sample_and_truth_and_move_on_relabel(self):
        iid = 'b' * 32
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(web_app, 'EVAL_ROOT', root / 'eval'), \
                 patch.object(web_app, 'CROP_ROOT', root / 'crops'), \
                 patch.object(web_app, 'DATASET_ROOT', root / 'new_dataset'), \
                 patch.object(web_app, 'BASE', root):
                for index in (1, 2):
                    web_app.save_crop(iid, index, np.full((20, 30, 3), 40 * index, dtype=np.uint8))
                record = {'inspection_id': iid, 'mode': 'ssim', 'sample_id': '7',
                          'results': [{'index': 1, 'verdict': 'PASS'}, {'index': 2, 'verdict': 'REJECT'}]}
                web_app.write_json(root / 'eval' / 'ssim' / 'inspections' / (iid + '.json'), record)

                web_app.label_result({'inspection_id': iid, 'index': 1, 'truth': 'golden'})
                web_app.label_result({'inspection_id': iid, 'index': 2, 'truth': 'faulty'})
                self.assertEqual(self.files(root / 'new_dataset'),
                                 [f'sample_7/faulty/{iid}_2.jpg', f'sample_7/golden/{iid}_1.jpg'])

                # Changing the answer moves the crop instead of leaving it in both classes.
                web_app.label_result({'inspection_id': iid, 'index': 2, 'truth': 'golden'})
                self.assertEqual(self.files(root / 'new_dataset'),
                                 [f'sample_7/golden/{iid}_1.jpg', f'sample_7/golden/{iid}_2.jpg'])

    def test_unlabelled_crops_stay_out_of_the_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(web_app, 'CROP_ROOT', root / 'crops'), \
                 patch.object(web_app, 'DATASET_ROOT', root / 'new_dataset'):
                web_app.save_crop('c' * 32, 1, np.zeros((10, 10, 3), dtype=np.uint8))
                self.assertFalse((root / 'new_dataset').exists())
                self.assertIsNone(web_app.file_crop('', 'c' * 32, 1, 'golden'))
                self.assertIsNone(web_app.file_crop('7', 'c' * 32, 1, 'maybe'))
                self.assertFalse((root / 'new_dataset').exists())


class AtomicInspectionTest(unittest.TestCase):
    """A method that errors must leave every pipeline untouched."""

    def frame(self):
        import cv2
        img = np.full((900, 700, 3), 45, np.uint8)
        for x, y in ((150, 180), (420, 180)):
            tile = np.full((400, 170, 3), 228, np.uint8)
            for r in range(6):
                cv2.putText(tile, 'LABEL TEXT', (12, 60 + r * 55), cv2.FONT_HERSHEY_SIMPLEX, .5, (30, 30, 30), 1)
            img[y:y + 400, x:x + 170] = tile
        return img

    def test_a_failed_method_records_nothing_anywhere(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'golden').mkdir()
            with patch.object(web_app, 'BASE', root), \
                 patch.object(web_app, 'EVAL_ROOT', root / 'eval'), \
                 patch.object(web_app, 'CROP_ROOT', root / 'crops'), \
                 patch.object(web_app, 'DATASET_ROOT', root / 'new_dataset'), \
                 patch.object(web_app, 'pairnet', side_effect=RuntimeError('simulated model failure')):
                web_app.inspect_image(self.frame(), 'golden', sample_id='77')
                result = web_app.inspect_image(self.frame(), 'sample', sample_id='77')

                self.assertFalse(result['recorded'])
                self.assertEqual(result['failed_methods'], ['convnext', 'gvf'])
                for detection in result['results']:
                    for method in web_app.MODES:
                        self.assertGreaterEqual(detection['methods'][method]['computation_time_ms'], 0)
                self.assertIsNone(result['saved'])
                # SSIM succeeded, but nothing may be stored for it either.
                for mode in web_app.MODES:
                    self.assertEqual(web_app.load_records(mode), [])
                self.assertEqual(list((root / 'crops').rglob('*.jpg')), [])
                self.assertFalse((root / 'results' / 'web').exists())
                self.assertEqual(web_app.known_samples(), [])


class PendingCaptureTest(unittest.TestCase):
    """A capture is staged until it is kept or discarded."""

    def frame(self):
        import cv2
        img = np.full((900, 700, 3), 45, np.uint8)
        for x, y in ((150, 180), (420, 180)):
            tile = np.full((400, 170, 3), 228, np.uint8)
            for r in range(6):
                cv2.putText(tile, 'LABEL TEXT', (12, 60 + r * 55), cv2.FONT_HERSHEY_SIMPLEX, .5, (30, 30, 30), 1)
            img[y:y + 400, x:x + 170] = tile
        return img

    def inspect(self, root):
        web_app.PENDING.clear()
        web_app.inspect_image(self.frame(), 'golden', sample_id='9')
        return web_app.inspect_image(self.frame(), 'sample', sample_id='9')

    def roots(self, root):
        return (patch.object(web_app, 'BASE', root),
                patch.object(web_app, 'EVAL_ROOT', root / 'results' / 'live_evaluation'),
                patch.object(web_app, 'CROP_ROOT', root / 'results' / 'crops'),
                patch.object(web_app, 'DATASET_ROOT', root / 'results' / 'new_dataset'),
                patch.object(web_app, 'pairnet', side_effect=RuntimeError('no model in this test')))

    def test_discard_leaves_nothing_behind(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'golden').mkdir()
            ctxs = self.roots(root)
            # PairNet is stubbed out, so use the records path directly instead of a full inspect.
            with ctxs[0], ctxs[1], ctxs[2], ctxs[3]:
                iid = 'd' * 32
                web_app.save_crop(iid, 1, np.zeros((10, 10, 3), dtype=np.uint8))
                frame = web_app.CROP_ROOT / iid / 'frame.jpg'
                records = {m: {'inspection_id': iid, 'mode': m, 'sample_id': '9',
                               'results': [{'index': 1, 'verdict': 'PASS'}]} for m in web_app.MODES}
                web_app.remember_pending(iid, records, 'name', frame, '9')
                self.assertIn(iid, web_app.PENDING)

                web_app.discard_inspection(iid)
                self.assertNotIn(iid, web_app.PENDING)
                self.assertFalse((web_app.CROP_ROOT / iid).exists())
                for mode in web_app.MODES:
                    self.assertEqual(web_app.load_records(mode), [])
                self.assertFalse((root / 'results' / 'new_dataset').exists())
                with self.assertRaises(ValueError):
                    web_app.discard_inspection(iid)

    def test_keep_writes_every_pipeline_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'golden').mkdir()
            ctxs = self.roots(root)
            with ctxs[0], ctxs[1], ctxs[2], ctxs[3]:
                iid = 'e' * 32
                web_app.save_crop(iid, 1, np.zeros((10, 10, 3), dtype=np.uint8))
                frame = web_app.CROP_ROOT / iid / 'frame.jpg'
                import cv2
                cv2.imwrite(str(frame), np.zeros((10, 10, 3), dtype=np.uint8))
                records = {m: {'inspection_id': iid, 'mode': m, 'sample_id': '9',
                               'results': [{'index': 1, 'verdict': 'PASS'}]} for m in web_app.MODES}
                web_app.remember_pending(iid, records, 'frame_name', frame, '9')

                web_app.commit_inspection(iid)
                for mode in web_app.MODES:
                    self.assertEqual(len(web_app.load_records(mode)), 1)
                self.assertTrue((root / 'results' / 'web' / 'frame_name.jpg').exists())
                self.assertNotIn(iid, web_app.PENDING)

                # Labelling it now files the crop, and keeping it twice is refused.
                web_app.label_result({'inspection_id': iid, 'index': 1, 'truth': 'faulty'})
                self.assertTrue((root / 'results' / 'new_dataset' / 'sample_9' / 'faulty').exists())
                with self.assertRaises(ValueError):
                    web_app.commit_inspection(iid)


class RawFrameTest(unittest.TestCase):
    """results/raw_frames keeps the frame with no boxes drawn on it."""

    def test_browser_bytes_are_stored_verbatim_and_discard_removes_them(self):
        import cv2
        iid = 'f' * 32
        image = np.full((40, 60, 3), 200, dtype=np.uint8)
        sent = cv2.imencode('.jpg', image)[1].tobytes()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(web_app, 'BASE', root), \
                 patch.object(web_app, 'EVAL_ROOT', root / 'results' / 'live_evaluation'), \
                 patch.object(web_app, 'CROP_ROOT', root / 'results' / 'crops'), \
                 patch.object(web_app, 'RAW_ROOT', root / 'results' / 'raw_frames'), \
                 patch.object(web_app, 'DATASET_ROOT', root / 'results' / 'new_dataset'):
                self.assertEqual(web_app.raw_suffix(sent), '.jpg')
                self.assertEqual(web_app.raw_suffix(b'\x89PNG\r\n\x1a\n' + b'x'), '.png')
                self.assertIsNone(web_app.raw_suffix(b'not an image'))

                raw = web_app.stage_raw_frame(iid, image, sent)
                self.assertEqual(raw.read_bytes(), sent)      # no re-encode
                frame = web_app.CROP_ROOT / iid / 'frame.jpg'
                cv2.imwrite(str(frame), image)
                records = {m: {'inspection_id': iid, 'mode': m, 'sample_id': '5',
                               'results': [{'index': 1, 'verdict': 'PASS'}]} for m in web_app.MODES}

                web_app.remember_pending(iid, records, 'shot', frame, '5', raw)
                web_app.commit_inspection(iid)
                kept = root / 'results' / 'raw_frames' / 'shot.jpg'
                self.assertTrue(kept.exists())
                self.assertEqual(kept.read_bytes(), sent)
                self.assertEqual(web_app.load_records('ssim')[0]['raw_image'], str(kept))

                # A discarded capture leaves no unannotated frame behind.
                web_app.remember_pending(iid, records, 'shot2', frame,
                                         '5', web_app.stage_raw_frame(iid, image, sent))
                web_app.discard_inspection(iid)
                self.assertFalse((root / 'results' / 'raw_frames' / 'shot2.jpg').exists())
                self.assertFalse((web_app.CROP_ROOT / iid).exists())


if __name__ == '__main__':
    unittest.main()
