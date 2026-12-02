"""Local-network web interface for the existing label inspection pipeline."""
from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import os
import re
import uuid
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("MPLBACKEND", "Agg")
BASE = Path(__file__).resolve().parent
LOCK = threading.Lock()
STATE = {'golden': None, 'inspector': None, 'golden_tokens': None, 'pairnet': None, 'models': {}, 'debug_jobs': {}, 'inspection_id': None}
VERSION_STATES = {'1': STATE, '2': dict(STATE, goldens=[], calibrations=[])}
MAX_BODY = 20 * 1024 * 1024

def select_version(version):
    global STATE
    if version not in VERSION_STATES:
        raise ValueError('Invalid version.')
    STATE = VERSION_STATES[version]

def version_status():
    state = VERSION_STATES['2']
    return {'v1_ready': VERSION_STATES['1']['golden'] is not None,
            'v2_count': len(state['goldens']), 'analysis': state.get('analysis'),
            'v2_severity': state['inspector'].gate2.severity_frac_reject_threshold if state['inspector'] else None,
            'v2_diff': state['inspector'].gate2.diff_severity_frac_reject_threshold if state['inspector'] else None}


def pipeline():
    import app22_onnx as A
    return A


def image_url(image):
    ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError('Could not encode image')
    return 'data:image/jpeg;base64,' + base64.b64encode(data).decode('ascii')


def pairnet(A):
    if STATE['pairnet'] is None:
        from pairnet_onnx import PairNetComparator
        pn = PairNetComparator(str(BASE), threshold=A.PAIRNET_THRESHOLD, prefer_int8=A.PAIRNET_INT8, num_threads=4)
        if not pn.available:
            raise RuntimeError('PairNet unavailable: ' + str(pn.reason))
        STATE['pairnet'] = pn
    return STATE['pairnet']


def get_settings():
    A = pipeline()
    from gvf_onnx import available_variants
    try:
        app = json.loads((BASE / 'gvf_app_settings.json').read_text()).get('settings', {})
    except (OSError, ValueError):
        app = {}
    return {'specs': [dict(key=s.key, group=s.group, label=s.label, description=s.description,
                           kind=s.kind, default=s.default, minimum=s.minimum, maximum=s.maximum,
                           step=s.step, value=getattr(A, s.key, s.default)) for s in A.SETTING_SPECS],
            'cropper': A.CROPPER_MODE, 'pairnet_threshold': A.PAIRNET_THRESHOLD,
            'mode': app.get('COMPARE_MODE', 'gvf'), 'variant': app.get('GVF_VARIANT') or 'sample',
            'recall': app.get('GVF_RECALL', 'default'), 'available': available_variants()}


def apply_settings(payload):
    A = pipeline()
    specs = {s.key: s for s in A.SETTING_SPECS}
    values = payload.get('values', {})
    if not isinstance(values, dict) or any(k not in specs for k in values):
        raise ValueError('Unknown threshold setting.')
    parsed = {}
    for key, value in values.items():
        spec = specs[key]
        if spec.kind == 'bool':
            if not isinstance(value, bool):
                raise ValueError(f'{spec.label} must be enabled or disabled.')
            parsed[key] = value
        else:
            try:
                number = float(value)
                if not math.isfinite(number):
                    raise ValueError()
                parsed[key] = int(round(number)) if spec.kind == 'int' else number
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f'{spec.label} needs a valid {spec.kind} value.')
    cropper = payload.get('cropper', A.CROPPER_MODE)
    mode = payload.get('mode', 'gvf')
    variant = payload.get('variant', 'sample')
    recall = payload.get('recall', 'default')
    if cropper not in ('onnx', 'classical') or mode not in ('ssim', 'convnext', 'gvf') or variant not in ('sample', 'capture') or recall not in ('default', '0.9', '0.95', '0.98', '0.99', '1.0'):
        raise ValueError('Invalid mode, variant, or operating point.')
    try:
        threshold = float(payload.get('pairnet_threshold', A.PAIRNET_THRESHOLD))
        if not math.isfinite(threshold):
            raise ValueError()
        threshold = max(0.0, min(1.0, threshold))
    except (TypeError, ValueError):
        raise ValueError('PairNet threshold must be a number.')
    for key, value in parsed.items():
        setattr(A, key, value)
    A.CROPPER_MODE = cropper
    A.COMPARE_MODE = 'convnext' if mode == 'convnext' else 'ssim'
    A.PAIRNET_THRESHOLD = threshold
    for version, state in VERSION_STATES.items():
        if state['golden'] is not None:
            state['inspector'], _ = A.build_inspector(state['golden'])
            if version == '2' and state['calibrations']:
                state['inspector'].gate2.severity_frac_reject_threshold = sum(c['adaptive_severity'] for c in state['calibrations']) / len(state['calibrations'])
                state['inspector'].gate2.diff_severity_frac_reject_threshold = sum(c['adaptive_diff'] for c in state['calibrations']) / len(state['calibrations'])
                state['analysis'] = analyze_goldens(A, state['goldens'], state['calibrations'], state['inspector'])
        state['golden_tokens'] = None
    if not A.save_settings('web settings'):
        raise RuntimeError('Settings applied, but settings.json could not be saved.')
    from app_gvf import save_gvf_settings
    if not save_gvf_settings(mode, variant, recall, 'web settings'):
        raise RuntimeError('Settings applied, but gvf_app_settings.json could not be saved.')
    return get_settings()


def scalar_parameters(obj):
    """Expose measured scalar values without shipping image buffers or masks."""
    if obj is None:
        return None
    result = {}
    for key, value in vars(obj).items():
        if isinstance(value, (bool, str)) or value is None:
            result[key] = value
        elif isinstance(value, (int, float, np.integer, np.floating)):
            number = float(value)
            result[key] = number if math.isfinite(number) else None
        elif isinstance(value, dict):
            result[key] = {str(k): (float(v) if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) and math.isfinite(float(v)) else v if isinstance(v, (str, bool)) or v is None else None) for k, v in value.items()}
        elif key == 'reasons' and isinstance(value, (list, tuple)):
            result[key] = [str(x) for x in value]
    return result


def analyze_goldens(A, goldens, calibrations, inspector):
    comparisons = []
    for i in range(len(goldens)):
        for j in range(i + 1, len(goldens)):
            try:
                report, _ = A.best_match_report(inspector, [goldens[i]], goldens[j], early_exit=False)
                gate2 = report.gate2
                forced = gate2 is None
                if forced:
                    gate2 = inspector.gate2.inspect(goldens[i], goldens[j])
                comparisons.append({'reference': i + 1, 'sample': j + 1,
                                    'verdict': report.verdict, 'gate1': scalar_parameters(report.gate1),
                                    'gate2': scalar_parameters(gate2), 'gate2_forced': forced,
                                    'registered': bool(gate2 is not None and getattr(gate2, 'homography', None) is not None)})
            except Exception as exc:
                comparisons.append({'reference': i + 1, 'sample': j + 1, 'error': str(exc)})
    observed = {}
    for key in ('severity_frac', 'diff_severity_frac', 'ssim_score', 'peak_intensity'):
        values = [p['gate2'][key] for p in comparisons if p.get('registered') and p.get('gate2') and isinstance(p['gate2'].get(key), (int, float))]
        if values:
            observed[key] = {'min': min(values), 'max': max(values), 'mean': sum(values) / len(values), 'count': len(values)}
    return {'samples': [{'number': i + 1, 'calibration': c} for i, c in enumerate(calibrations)],
            'pairs': comparisons, 'observed_registered_pairs': observed,
            'final_thresholds': {'severity_frac_reject_threshold': inspector.gate2.severity_frac_reject_threshold,
                                 'diff_severity_frac_reject_threshold': inspector.gate2.diff_severity_frac_reject_threshold},
            'note': 'Observed ranges describe registered golden pairs; they do not change the averaged calibration thresholds.'}


EVAL_ROOT = BASE / 'results' / 'live_evaluation'
MODES = ('ssim', 'gvf', 'convnext')


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def evaluation_metrics(mode, sample_id=None):
    if mode not in MODES:
        raise ValueError('Invalid comparison mode.')
    folder = EVAL_ROOT / mode if sample_id is None else EVAL_ROOT / 'samples' / sample_id / mode
    counts = {'true_positive': 0, 'false_positive': 0, 'true_negative': 0, 'false_negative': 0}
    pending = 0
    for path in (folder / 'inspections').glob('*.json'):
        record = json.loads(path.read_text(encoding='utf-8'))
        for item in record['results']:
            truth = item.get('ground_truth')
            if item.get('verdict') not in ('PASS', 'REJECT'):
                continue
            if truth is None:
                pending += 1
                continue
            predicted_faulty = item['verdict'] != 'PASS'
            key = ('true_positive' if predicted_faulty else 'false_negative') if truth == 'faulty' else ('false_positive' if predicted_faulty else 'true_negative')
            counts[key] += 1
    tp, fp, tn, fn = (counts[k] for k in ('true_positive', 'false_positive', 'true_negative', 'false_negative'))
    def ratio(a, b):
        return a / b if b else None
    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    metrics = {'mode': mode, 'positive_class': 'faulty', 'counts': counts, 'labeled': tp + fp + tn + fn,
               'pending': pending, 'precision': precision, 'recall': recall,
               'accuracy': ratio(tp + tn, tp + fp + tn + fn), 'f1': ratio(2 * tp, 2 * tp + fp + fn),
               'specificity': ratio(tn, tn + fp), 'false_reject_rate': ratio(fp, tn + fp),
               'false_accept_rate': ratio(fn, tp + fn)}
    write_json(folder / 'metrics.json', metrics)
    return metrics


def metrics_from_records(records):
    counts = dict(true_positive=0, false_positive=0, true_negative=0, false_negative=0)
    pending = errors = 0
    for record in records:
        for item in record['results']:
            verdict, truth = item.get('verdict'), item.get('ground_truth')
            if verdict not in ('PASS', 'REJECT'):
                errors += 1
            elif truth not in ('golden', 'faulty'):
                pending += 1
            else:
                key = ('true_positive' if verdict == 'REJECT' else 'false_negative') if truth == 'faulty' else ('false_positive' if verdict == 'REJECT' else 'true_negative')
                counts[key] += 1
    tp, fp, tn, fn = (counts[k] for k in ('true_positive', 'false_positive', 'true_negative', 'false_negative'))
    def div(a, b):
        return a / b if b else None
    return dict(**counts, labeled=tp+fp+tn+fn, pending=pending, errors=errors,
                precision=div(tp,tp+fp), recall=div(tp,tp+fn), accuracy=div(tp+tn,tp+fp+tn+fn),
                f1=div(2*tp,2*tp+fp+fn), specificity=div(tn,tn+fp),
                false_reject_rate=div(fp,tn+fp), false_accept_rate=div(fn,tp+fn))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def update_csv_reports(mode):
    records = [json.loads(path.read_text(encoding='utf-8')) for path in (EVAL_ROOT / mode / 'inspections').glob('*.json')]
    folder = EVAL_ROOT / ('pairnet' if mode == 'convnext' else mode)
    samples = sorted({r['sample_id'] for r in records if r.get('sample_id')})
    overall = [dict(scope='overall', excluded_sample='', **metrics_from_records(records))]
    for sample in samples:
        subset = [r for r in records if r.get('sample_id') == sample]
        sample_folder = folder / ('sample_' + sample)
        write_csv(sample_folder / 'performance.csv', [dict(scope='sample', sample_id=sample, **metrics_from_records(subset))])
        rows = []
        for record in subset:
            for item in record['results']:
                rows.append(dict(inspection_id=record['inspection_id'], timestamp=record.get('timestamp'), detection=item['index'],
                    version=record.get('version'), verdict=item.get('verdict'), ground_truth=item.get('ground_truth'),
                    probability=item.get('probability'), threshold=item.get('threshold'),
                    severity_threshold=item.get('severity_threshold'), diff_threshold=item.get('diff_threshold'),
                    parameters=json.dumps(item, ensure_ascii=False, allow_nan=False)))
        if rows:
            write_csv(sample_folder / 'threshold values' / 'inspections.csv', rows)
        overall.append(dict(scope='excluding_sample', excluded_sample=sample,
                            **metrics_from_records([r for r in records if r.get('sample_id') != sample])))
    write_csv(folder / 'performance.csv', overall)


def label_result(payload):
    inspection_id, truth = payload.get('inspection_id'), payload.get('truth')
    if truth not in ('golden', 'faulty') or not isinstance(inspection_id, str) or not re.fullmatch(r'[0-9a-f]{32}', inspection_id):
        raise ValueError('Invalid result label request.')
    paths = [EVAL_ROOT / mode / 'inspections' / (inspection_id + '.json') for mode in MODES]
    paths = [path for path in paths if path.exists()]
    if not paths:
        raise ValueError('Inspection not found.')
    for path in paths:
        record = json.loads(path.read_text(encoding='utf-8'))
        item = next((x for x in record['results'] if x['index'] == payload.get('index')), None)
        if item is None:
            raise ValueError('Detection not found.')
        item['ground_truth'] = truth
        write_json(path, record)
        if record.get('sample_id'):
            write_json(EVAL_ROOT / 'samples' / record['sample_id'] / record['mode'] / 'inspections' / path.name, record)
    for mode in MODES:
        evaluation_metrics(mode)
        if record.get('sample_id'):
            evaluation_metrics(mode, record['sample_id'])
        update_csv_reports(mode)
    return {'ok': True}


def inspect_image(image, action, mode='gvf', variant='sample', recall='default', version='1', sample_id=''):
    A = pipeline()
    if not isinstance(sample_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', sample_id):
        raise ValueError('Enter a sample number using letters, numbers, underscores or hyphens.')
    if STATE.get('sample_id') not in (None, sample_id) and (action == 'sample' or (version == '2' and STATE.get('goldens'))):
        raise ValueError('The current golden belongs to another sample number. Clear Version 2 goldens or capture a new Version 1 golden.')
    detections = A.detect(image)
    if not detections:
        raise ValueError('No label detected. Reposition the label and try again.')
    if action == 'golden':
        preferred = [d for d in detections if d['class_name'] == A.PREFER_CLASS]
        det = max(preferred or detections, key=lambda d: d['confidence'])
        crop = A.crop_of(image, det['box'])
        if crop.size == 0 or min(crop.shape[:2]) < A.MIN_CROP_DIM:
            raise ValueError('The detected golden label is too small.')
        golden = A.normalize(crop)
        inspector, _ = A.build_inspector(golden)
        # Calibrate before replacing the current reference so a failure is recoverable.
        path = BASE / 'golden' / ('web_golden.jpg' if version == '1' else 'web_v2_' + uuid.uuid4().hex + '.jpg')
        if not cv2.imwrite(str(path), crop):
            raise RuntimeError('Could not save golden image.')
        calibration = A.calibrate_thresholds(inspector, golden, path, 'golden_live')
        if version == '2':
            goldens = STATE['goldens'] + [golden]
            calibrations = STATE['calibrations'] + [calibration]
            reference = goldens[0]
            inspector, _ = A.build_inspector(reference)
            inspector.gate2.severity_frac_reject_threshold = sum(c['adaptive_severity'] for c in calibrations) / len(calibrations)
            inspector.gate2.diff_severity_frac_reject_threshold = sum(c['adaptive_diff'] for c in calibrations) / len(calibrations)
            analysis = analyze_goldens(A, goldens, calibrations, inspector)
            STATE.update(golden=reference, inspector=inspector, golden_tokens=None, goldens=goldens, calibrations=calibrations, analysis=analysis)
            message = f"{len(goldens)} golden samples captured. " + ('Add at least one more before inspecting.' if len(goldens) < 2 else 'Averaged thresholds are ready.')
        else:
            STATE.update(golden=golden, inspector=inspector, golden_tokens=None)
            message = 'Golden reference captured and calibrated.'
        STATE['sample_id'] = sample_id
        return {'message': message, 'image': image_url(STATE['golden']), 'status': version_status()}
    if STATE['golden'] is None:
        raise ValueError('Capture a golden reference first.')
    if version == '2' and len(STATE['goldens']) < 2:
        raise ValueError('Version 2 requires at least two golden samples.')
    golden, inspector = STATE['golden'], STATE['inspector']
    if variant not in ('sample', 'capture') or recall not in ('default', '0.9', '0.95', '0.98', '0.99', '1.0'):
        raise ValueError('Invalid GVF variant or operating point.')
    pn = model = None
    pn_error = model_error = None
    try:
        pn = pairnet(A)
        if STATE['golden_tokens'] is None:
            STATE['golden_tokens'] = pn.encode_golden(golden)
    except Exception as exc:
        pn_error = str(exc)
    try:
        from gvf_onnx import GvfClassifier, features_from_report
        key = (variant, recall)
        if key not in STATE['models']:
            kwargs = {} if recall == 'default' else {'target_recall': float(recall)}
            STATE['models'][key] = GvfClassifier(variant=variant, num_threads=4, **kwargs)
        model = STATE['models'][key]
    except Exception as exc:
        model_error = str(exc)
    annotated, results, jobs = image.copy(), [], {}
    by_mode = {m: [] for m in MODES}
    inspection_id = uuid.uuid4().hex
    for i, det in enumerate(detections, 1):
        crop = A.crop_of(image, det['box'])
        common = {'index': i, 'confidence': float(det['confidence']), 'box': [float(x) for x in det['box']]}
        methods = {}
        thumbnail = None
        if crop.size:
            scale = min(1.0, 600.0 / max(crop.shape[:2]))
            thumbnail = image_url(cv2.resize(crop, None, fx=scale, fy=scale) if scale < 1 else crop)
        if crop.size == 0 or min(crop.shape[:2]) < A.MIN_CROP_DIM:
            methods = {m: {'verdict': 'REJECT', 'warning': 'Crop too small'} for m in MODES}
        else:
            candidate = A.normalize(crop)
            report = g2 = None
            try:
                report, _ = A.best_match_report(inspector, [golden], candidate)
                g2 = report.gate2
                methods['ssim'] = {'verdict': report.verdict, 'gate1': scalar_parameters(report.gate1), 'gate2': scalar_parameters(g2),
                    'settings': A.collect_settings(), 'severity_threshold': float(inspector.gate2.severity_frac_reject_threshold), 'diff_threshold': float(inspector.gate2.diff_severity_frac_reject_threshold)}
            except Exception as exc:
                methods['ssim'] = {'verdict': 'ERROR', 'error': str(exc)}
            score = None
            try:
                if pn_error:
                    raise RuntimeError(pn_error)
                score = float(pn.score_pair(STATE['golden_tokens'], candidate))
                pnreport = A.convnext_report(score, A.PAIRNET_THRESHOLD)
                methods['convnext'] = {'verdict': pnreport.verdict, 'probability': score, 'threshold': float(A.PAIRNET_THRESHOLD)}
            except Exception as exc:
                methods['convnext'] = {'verdict': 'ERROR', 'error': str(exc)}
            try:
                if model_error:
                    raise RuntimeError(model_error)
                if report is None:
                    raise RuntimeError('Rule pipeline failed; GVF inputs unavailable.')
                if score is None:
                    raise RuntimeError('PairNet score unavailable; GVF inputs incomplete.')
                forced = g2 is None
                if forced:
                    g2 = inspector.gate2.inspect(golden, candidate)
                feats = features_from_report(report, g2, pairnet_p_faulty=score)
                out = model.predict_from_gate2(golden, g2, candidate, feats)
                methods['gvf'] = {'verdict': out.verdict, 'probability': float(out.p_faulty), 'threshold': float(out.threshold), 'variant': variant, 'recall': recall,
                    'pairnet_probability': score, 'features': {str(k): (float(v) if v is not None and math.isfinite(float(v)) else None) for k,v in feats.items()},
                    'gate2_forced': forced, 'used_maps': bool(out.used_maps), 'missing_features': list(out.missing_features), 'gate2': scalar_parameters(g2)}
            except Exception as exc:
                methods['gvf'] = {'verdict': 'ERROR', 'error': str(exc)}
            if report is not None:
                job_path = A.DEBUG_DIR / f'debug_web_{inspection_id}_{i}.png'
                jobs[i] = A.DebugJob(set_name=f'Web inspection — detection #{i}', golden_bgr=golden, candidate_bgr=candidate,
                    report=A.trim_report_for_debug(report), out_path=job_path,
                    golden_label=f"Severity {inspector.gate2.severity_frac_reject_threshold:.5f}; diff {inspector.gate2.diff_severity_frac_reject_threshold:.5f}",
                    candidate_label=f"GVF {methods['gvf'].get('probability', 'n/a')} / {methods['gvf'].get('threshold', 'n/a')}")
        for m in MODES:
            by_mode[m].append(dict(common, **methods[m]))
        item = dict(common, methods=methods, thumbnail=thumbnail, debug_available=i in jobs)
        results.append(item)
        A.draw_verdict_box(annotated, det['box'], methods['gvf']['verdict'] == 'PASS', f"#{i} GVF {methods['gvf']['verdict']}")
    output_dir = BASE / 'results' / 'web'
    output_dir.mkdir(parents=True, exist_ok=True)
    name = time.strftime('%Y%m%d_%H%M%S') + '_' + inspection_id[:8]
    if not cv2.imwrite(str(output_dir / (name + '.jpg')), annotated):
        raise RuntimeError('Could not save result image.')
    for m in MODES:
        record = {'inspection_id': inspection_id, 'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S'), 'version': version,
                  'sample_id': sample_id, 'mode': m, 'variant': variant if m == 'gvf' else None,
                  'recall': recall if m == 'gvf' else None, 'saved_image': str(output_dir / (name + '.jpg')), 'results': by_mode[m]}
        write_json(EVAL_ROOT / m / 'inspections' / (inspection_id + '.json'), record)
        write_json(EVAL_ROOT / 'samples' / sample_id / m / 'inspections' / (inspection_id + '.json'), record)
        evaluation_metrics(m)
        evaluation_metrics(m, sample_id)
        update_csv_reports(m)
    STATE['debug_jobs'], STATE['inspection_id'] = jobs, inspection_id
    return {'results': results, 'image': image_url(annotated), 'saved': name, 'sample_id': sample_id, 'inspection_id': inspection_id}


class Handler(BaseHTTPRequestHandler):
    def send_json(self, status, obj):
        data = json.dumps(obj, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == '/api/metrics':
            try:
                with LOCK:
                    result = {mode: evaluation_metrics(mode) for mode in MODES}
                    sample_root = EVAL_ROOT / 'samples'
                    result['samples'] = {p.name: {mode: evaluation_metrics(mode, p.name) for mode in MODES} for p in sample_root.iterdir() if p.is_dir() and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', p.name)} if sample_root.exists() else {}
                self.send_json(200, result)
            except Exception as exc:
                self.send_json(500, {'error': str(exc)})
            return
        if self.path == '/api/status':
            with LOCK:
                result = version_status()
            self.send_json(200, result)
            return
        if self.path == '/api/settings':
            try:
                with LOCK:
                    result = get_settings()
                self.send_json(200, result)
            except Exception as exc:
                self.send_json(500, {'error': str(exc)})
            return
        if self.path != '/':
            self.send_error(404)
            return
        data = (BASE / 'web_app.html').read_bytes()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path not in ('/api/inspect', '/api/settings', '/api/debug', '/api/reset-v2', '/api/label'):
            self.send_error(404)
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length <= 0 or length > MAX_BODY:
                raise ValueError('Image request is empty or exceeds 20 MB.')
            payload = json.loads(self.rfile.read(length))
            if self.path == '/api/label':
                with LOCK:
                    result = label_result(payload)
                self.send_json(200, result)
                return
            if self.path == '/api/reset-v2':
                with LOCK:
                    state = VERSION_STATES['2']
                    state.update(golden=None, inspector=None, golden_tokens=None, goldens=[], calibrations=[], analysis=None, sample_id=None, debug_jobs={}, inspection_id=None)
                    result = version_status()
                self.send_json(200, result)
                return
            if self.path == '/api/settings':
                with LOCK:
                    result = apply_settings(payload)
                self.send_json(200, result)
                return
            if self.path == '/api/debug':
                with LOCK:
                    select_version(str(payload.get('version', '1')))
                    if payload.get('inspection_id') != STATE['inspection_id']:
                        raise ValueError('This inspection is no longer current. Inspect the sample again.')
                    job = STATE['debug_jobs'].get(int(payload.get('index', 0)))
                    if job is None:
                        raise ValueError('No diagnostic plot for this detection.')
                    path = job.render()
                    data = 'data:image/png;base64,' + base64.b64encode(path.read_bytes()).decode('ascii')
                self.send_json(200, {'image': data, 'filename': path.name})
                return
            action = payload.get('action')
            if action not in ('golden', 'sample'):
                raise ValueError('Invalid action.')
            raw = base64.b64decode(payload['image'].split(',', 1)[-1], validate=True)
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError('Could not read image.')
            with LOCK:
                version = str(payload.get('version', '1'))
                select_version(version)
                result = inspect_image(image, action, payload.get('mode', 'gvf'), payload.get('variant', 'sample'), payload.get('recall', 'default'), version, payload.get('sample_id', ''))
            self.send_json(200, result)
        except Exception as exc:
            self.send_json(400, {'error': str(exc)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    print(f'Open http://localhost:{args.port} on this PC or http://<PC-LAN-IP>:{args.port} on your phone', flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
