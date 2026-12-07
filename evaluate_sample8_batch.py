#!/usr/bin/env python3
"""Run the web app's three inspection methods on saved sample_8* label crops.

One seeded golden reference is selected per sample. Every golden crop from
that sample is labeled golden; every golden crop from another sample and
every crop in any sample's faulty folder is labeled faulty relative to that
reference. The reference itself is included unless --exclude-reference is set.

Outputs use the web app's inspection JSON, metrics and CSV schemas, in a
separate results/batch_evaluation/RUN directory. The source paths and the
batch origin are recorded explicitly; existing live results are not changed.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def image_files(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)


def make_plan(dataset: Path, seed: int, exclude_reference: bool):
    samples = sorted(p for p in dataset.glob('sample_8*') if p.is_dir())
    if not samples:
        raise ValueError(f'No sample_8* folders found in {dataset}')
    groups = {p.name: {'golden': image_files(p / 'golden'), 'faulty': image_files(p / 'faulty')}
              for p in samples}
    for name, group in groups.items():
        if not group['golden']:
            raise ValueError(f'{name} has no golden images')
    rng = random.Random(seed)
    plan = []
    for name, group in groups.items():
        reference = rng.choice(group['golden'])
        candidates = []
        for other, images in groups.items():
            for image in images['golden']:
                if exclude_reference and image == reference:
                    continue
                candidates.append((image, 'golden' if other == name else 'faulty', other, 'golden'))
            for image in images['faulty']:
                candidates.append((image, 'faulty', other, 'faulty'))
        plan.append((name, reference, candidates))
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, default=BASE / 'results' / 'new_dataset')
    parser.add_argument('--seed', type=int, default=42, help='Reference selection seed (default: 42)')
    parser.add_argument('--exclude-reference', action='store_true', help='Do not evaluate a reference against itself')
    parser.add_argument('--output', type=Path, help='New empty output directory inside the project')
    parser.add_argument('--dry-run', action='store_true', help='Show the plan without loading models or writing results')
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    if not dataset.is_dir():
        parser.error(f'Dataset not found: {dataset}')
    try:
        plan = make_plan(dataset, args.seed, args.exclude_reference)
    except ValueError as exc:
        parser.error(str(exc))
    for name, reference, candidates in plan:
        print(f'{name}: reference={reference.name}; comparisons={len(candidates)} '
              f'(golden={sum(t == "golden" for _, t, _, _ in candidates)}, '
              f'faulty={sum(t == "faulty" for _, t, _, _ in candidates)})', flush=True)
    if args.dry_run:
        return 0
    output = (args.output or BASE / 'results' / 'batch_evaluation' /
              time.strftime('%Y%m%d_%H%M%S')).resolve()
    if not output.is_relative_to(BASE) or output == BASE:
        parser.error('Output must be a new directory inside the project')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f'Output directory must be empty: {output}')
    try:
        import cv2
        import web_app as web
        from gvf_onnx import GvfClassifier
    except ImportError as exc:
        parser.error(f'Missing dependency: {exc}. Install the project requirements in its Python environment.')
    A = web.pipeline()
    output.mkdir(parents=True, exist_ok=True)
    web.EVAL_ROOT = output / 'live_evaluation'
    web.CROP_ROOT = output / 'crops'
    web.RAW_ROOT = output / 'raw_frames'
    # The dataset already contains crops saved by the app. A full-image box
    # reproduces its comparison path without detecting a label a second time.
    A.detect = lambda image: [{'box': [0, 0, image.shape[1], image.shape[0]],
                               'confidence': 1.0, 'class_name': A.PREFER_CLASS}]
    web.select_version('1')
    web.STATE['pairnet'] = web.pairnet(A)
    web.STATE['models'][('sample', 'default')] = GvfClassifier(variant='sample', num_threads=4)
    manifest = {'origin': 'batch evaluation of saved crops', 'dataset': str(dataset), 'seed': args.seed,
                'reference_included': not args.exclude_reference,
                'positive_class_in_web_metrics': 'faulty', 'references': {}, 'failures': []}
    manifest_path = output / 'batch_manifest.json'
    completed = 0
    try:
        for name, reference, candidates in plan:
            sample_id = name.removeprefix('sample_')
            manifest['references'][name] = str(reference)
            image = cv2.imread(str(reference))
            if image is None or min(image.shape[:2]) < A.MIN_CROP_DIM:
                manifest['failures'].append({'reference': str(reference), 'error': 'Unreadable or too small'})
                print(f'Skipping {name}: reference unreadable or too small', file=sys.stderr, flush=True)
                continue
            try:
                golden = A.normalize(image)
                inspector, _ = A.build_inspector(golden)
                A.calibrate_thresholds(inspector, golden, reference, 'golden_live')
                web.STATE.update(golden=golden, inspector=inspector, golden_tokens=None, sample_id=sample_id)
            except Exception as exc:
                manifest['failures'].append({'reference': str(reference), 'error': str(exc)})
                print(f'Skipping {name}: calibration failed: {exc}', file=sys.stderr, flush=True)
                continue
            for idx, (path, truth, source_sample, source_class) in enumerate(candidates, 1):
                inspection_id = None
                try:
                    source = path.read_bytes()
                    candidate = cv2.imread(str(path))
                    if candidate is None or min(candidate.shape[:2]) < A.MIN_CROP_DIM:
                        raise ValueError('Image unreadable or too small')
                    result = web.inspect_image(candidate, 'sample', variant='sample', recall='default',
                                               version='1', sample_id=sample_id, source=source)
                    inspection_id = result['inspection_id']
                    if not result.get('pending'):
                        raise RuntimeError(result.get('message', 'Inspection failed'))
                    pending = web.PENDING.pop(inspection_id)
                    frame_dir = output / 'web'
                    frame_dir.mkdir(parents=True, exist_ok=True)
                    frame_path = frame_dir / (pending['name'] + '.jpg')
                    shutil.move(str(pending['frame']), str(frame_path))
                    raw_path = pending['raw_frame']
                    web.RAW_ROOT.mkdir(parents=True, exist_ok=True)
                    raw_target = web.RAW_ROOT / (pending['name'] + Path(raw_path).suffix)
                    shutil.move(str(raw_path), str(raw_target))
                    for mode, record in pending['records'].items():
                        record.update(saved_image=str(frame_path), raw_image=str(raw_target),
                                      origin='batch', reference_image=str(reference),
                                      source_image=str(path), source_sample=source_sample,
                                      source_class=source_class)
                        for item in record['results']:
                            item['ground_truth'] = truth
                        web.write_json(web.EVAL_ROOT / mode / 'inspections' / (inspection_id + '.json'), record)
                    completed += 1
                except Exception as exc:
                    if inspection_id in web.PENDING:
                        web.drop_pending(inspection_id)
                    manifest['failures'].append({'reference': str(reference), 'candidate': str(path), 'error': str(exc)})
                    print(f'ERROR {name} / {path}: {exc}', file=sys.stderr, flush=True)
                print(f'\r{name}: {idx}/{len(candidates)}', end='', flush=True)
            print(flush=True)
    finally:
        manifest['completed_inspections'] = completed
        web.write_json(manifest_path, manifest)
        if completed:
            for mode in web.MODES:
                web.evaluation_metrics(mode)
                for name, _, _ in plan:
                    sample_id = name.removeprefix('sample_')
                    if web.load_records(mode, sample_id):
                        web.evaluation_metrics(mode, sample_id)
                web.update_csv_reports(mode)
        print(f'Results: {output} ({completed} inspections, {len(manifest["failures"])} failures)', flush=True)
    return 1 if manifest['failures'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
