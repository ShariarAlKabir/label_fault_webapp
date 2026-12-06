#!/usr/bin/env python3
"""Evaluate the web app's SSIM/rule pipeline on saved, labeled crops.

Faulty is the positive class. One golden image per sample is chosen as the
reference and, by default, is also evaluated as requested. Use
--exclude-reference for an evaluation that does not compare it with itself.
"""
import argparse
from contextlib import redirect_stdout
import io
from pathlib import Path
import random
import sys


def images(folder):
    extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in extensions)


def format_rate(numerator, denominator):
    return f'{100 * numerator / denominator:.2f}%' if denominator else 'N/A'


def print_metrics(name, counts):
    tp, tn, fp, fn = (counts[k] for k in ('TP', 'TN', 'FP', 'FN'))
    print(f'\n{name}')
    print('                     Predicted faulty   Predicted golden')
    print(f'  Actual faulty      {tp:16}   {fn:16}')
    print(f'  Actual golden      {fp:16}   {tn:16}')
    print(f'  TP={tp}  TN={tn}  FP={fp}  FN={fn}')
    print(f'  Accuracy:    {format_rate(tp + tn, tp + tn + fp + fn)}')
    print(f'  Precision:   {format_rate(tp, tp + fp)}')
    print(f'  Recall:      {format_rate(tp, tp + fn)}')
    print(f'  Specificity: {format_rate(tn, tn + fp)}')
    print(f'  F1 score:    {format_rate(2 * tp, 2 * tp + fp + fn)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path(__file__).resolve().parent / 'results' / 'new_dataset',
                        help='Directory containing sample_*/golden and sample_*/faulty')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for choosing references (default: 42)')
    parser.add_argument('--exclude-reference', action='store_true', help='Do not score the reference against itself')
    args = parser.parse_args()
    if not args.dataset.is_dir():
        parser.error(f'Dataset directory does not exist: {args.dataset}')
    samples = sorted(p for p in args.dataset.iterdir() if p.is_dir() and p.name.startswith('sample_'))
    if not samples:
        parser.error(f'No sample_* directories found in {args.dataset}')

    # The pipeline prints settings and detailed per-image diagnostics; the
    # evaluator reports just the requested metrics and progress/errors.
    with redirect_stdout(io.StringIO()):
        import app22_onnx as pipeline

    rng = random.Random(args.seed)
    total = dict.fromkeys(('TP', 'TN', 'FP', 'FN'), 0)
    failed = False
    print(f'Seed: {args.seed} | Reference image included in evaluation: {not args.exclude_reference}')
    for sample in samples:
        golden_dir, faulty_dir = sample / 'golden', sample / 'faulty'
        if not golden_dir.is_dir() or not faulty_dir.is_dir():
            print(f'ERROR: {sample.name}: expected golden and faulty directories', file=sys.stderr)
            failed = True
            continue
        golden_images, faulty_images = images(golden_dir), images(faulty_dir)
        if not golden_images:
            print(f'ERROR: {sample.name}: no golden reference images', file=sys.stderr)
            failed = True
            continue
        reference = rng.choice(golden_images)
        print(f'Evaluating {sample.name} (reference: {reference.name})...', file=sys.stderr, flush=True)
        try:
            with redirect_stdout(io.StringIO()):
                golden = pipeline.load(reference)
                inspector, _ = pipeline.build_inspector(golden)
                pipeline.calibrate_thresholds(inspector, golden, reference, 'golden_live')
        except Exception as exc:
            print(f'ERROR: {sample.name}: reference/calibration failed: {exc}', file=sys.stderr)
            failed = True
            continue
        counts = dict.fromkeys(total, 0)
        for truth, paths in (('golden', golden_images), ('faulty', faulty_images)):
            for path in paths:
                if args.exclude_reference and path == reference:
                    continue
                try:
                    with redirect_stdout(io.StringIO()):
                        candidate = pipeline.load(path)
                        report, _ = pipeline.best_match_report(inspector, [golden], candidate)
                    if report.verdict not in ('PASS', 'REJECT_GATE1', 'REJECT_GATE2'):
                        raise ValueError(f'unexpected verdict {report.verdict!r}')
                except Exception as exc:
                    print(f'ERROR: {path}: {exc}', file=sys.stderr)
                    failed = True
                    continue
                predicted_faulty = report.verdict != 'PASS'
                key = ('TP' if predicted_faulty else 'FN') if truth == 'faulty' else ('FP' if predicted_faulty else 'TN')
                counts[key] += 1
        print_metrics(f'{sample.name} (reference: {reference.name})', counts)
        for key in total:
            total[key] += counts[key]
    print_metrics('Overall', total)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
