"""GVF LabelMIL inference wrapper — reference-aware golden-vs-faulty scoring.

The model does NOT classify a raw camera frame. It scores a *comparison*:

    images   [N,3,256,640]  = [aligned_candidate, reference_golden, ssim_anomaly]
    tabular  [N,30]         = 15 Gate-1/Gate-2 numbers, standardised, + 15 missing flags
    ->  probabilities [N,2] in model_meta["classes"] order == ["golden","faulty"]
        defect_map    [N,1,16,40]

Channels 1 and 3 and all 15 numbers are produced by app22_onnx.py's Gate 2, which
already computes them on every inspection. This module only packs them into the
exact tensors the model was trained on and runs the session.

Typical use, next to the app's own pipeline:

    import app22_onnx as A
    from gvf_onnx import GvfClassifier, features_from_report

    gvf      = GvfClassifier()                      # active variant from gvf_models.json
    golden   = A.load(golden_path)                  # or A.normalize(captured_frame)
    insp, _  = A.build_inspector(golden)
    A.calibrate_thresholds(insp, golden, golden_path, "live")

    report, _ = A.best_match_report(insp, [golden], candidate)
    g2 = report.gate2
    if g2 is None:                                  # Gate 1 rejected -> force Gate 2 for the maps
        try:    g2 = insp.gate2.inspect(golden, candidate)
        except Exception: g2 = None

    feats = features_from_report(report, g2, pairnet_p_faulty=pn_score)
    out   = gvf.predict_from_gate2(golden, g2, candidate, feats)
    print(out.verdict, out.p_faulty)

Switching variants is just a different session + threshold; both share one input
contract (verified by check_deploy.py), so nothing else changes:

    gvf = GvfClassifier(variant="capture")
    gvf = GvfClassifier(variant="sample", target_recall=0.95)

Preprocessing mirrors the training notebook (gvf_make_notebook.py, sections 7 and
14) exactly: grayscale uint8 per channel -> landscape (rot90 if portrait) ->
aspect-preserving resize with centred zero pad -> (x/255 - mean)/std per channel
-> padding forced back to exactly 0. Any deviation degrades accuracy silently,
so this file is deliberately literal about it.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import onnxruntime as ort

BASE_DIR = Path(__file__).resolve().parent
MANIFEST = BASE_DIR / "gvf_models.json"

# Gate-2 attribute -> tabular feature name. The feature ORDER is taken from
# model_meta.json, never from this dict.
_G2_ATTRS = {
    "g2_ssim_score":                "ssim_score",
    "g2_severity_frac":             "severity_frac",
    "g2_diff_severity_frac":        "diff_severity_frac",
    "g2_peak_intensity":            "peak_intensity",
    "g2_hotspot_area_frac":         "hotspot_area_frac",
    "g2_max_hotspot_area_frac":     "max_hotspot_area_frac",
    "g2_missing_content_area_frac": "missing_content_area_frac",
    "g2_sharpness_ratio":           "sharpness_ratio",
    "g2_num_good_matches":          "num_good_matches",
    "g2_local_refine_rms_px":       "local_refine_rms_px",
}


@dataclass
class GvfResult:
    p_faulty: float
    p_golden: float
    verdict: str                      # "PASS" | "REJECT_MODEL"
    threshold: float
    variant: str
    defect_map: np.ndarray            # [16,40] float, 0..1, padding already zeroed
    used_maps: bool                   # False = Gate 2 produced nothing, degraded input
    missing_features: list = field(default_factory=list)

    def heatmap(self, size, interpolation=cv2.INTER_LINEAR):
        """Defect map upscaled to (w, h) for overlaying on the aligned candidate."""
        return cv2.resize(self.defect_map, tuple(size), interpolation=interpolation)


def _as_float(v):
    """None/bool/np scalar -> float, with None becoming NaN (the training 'missing')."""
    if v is None:
        return np.nan
    if isinstance(v, (bool, np.bool_)):
        return 1.0 if v else 0.0
    try:
        f = float(v)
    except (TypeError, ValueError):
        return np.nan
    return f


def features_from_report(report, g2, pairnet_p_faulty=None) -> Dict[str, float]:
    """Build the raw (unscaled) tabular dict from the app's own report objects.

    Mirrors cluster_rule_pipeline/step3_rule_based.py, which produced the training
    rows. `g2` is passed separately from `report` so the caller can supply a
    force-run Gate 2 result when Gate 1 rejected and `report.gate2` is None.

    Anything unavailable is left as NaN -> the scaler maps it to 0 with its
    missing-flag set, exactly as in training.
    """
    f = {name: np.nan for name in _G2_ATTRS}
    f["g2_n_hotspots"] = np.nan
    f["g2_registered"] = np.nan

    if g2 is not None:
        for feat, attr in _G2_ATTRS.items():
            f[feat] = _as_float(getattr(g2, attr, None))
        f["g2_n_hotspots"] = float(len(getattr(g2, "hotspots", []) or []))
        f["g2_registered"] = 1.0 if getattr(g2, "homography", None) is not None else 0.0

    f["gate1_passed"] = _as_float(getattr(getattr(report, "gate1", None), "passed", None))
    verdict = getattr(report, "verdict", None)
    f["rule_reject"] = np.nan if verdict is None else (0.0 if verdict == "PASS" else 1.0)
    f["pairnet_p_faulty"] = _as_float(pairnet_p_faulty)
    return f


class GvfClassifier:
    """One ONNX session for one variant, plus the exact training preprocessing."""

    def __init__(self, variant: Optional[str] = None, base_dir=None,
                 threshold: Optional[float] = None, target_recall: Optional[float] = None,
                 num_threads: int = 0):
        """variant: "capture" | "sample" | None (-> manifest's "active").
        threshold: explicit P(faulty) cut; else the variant's operating point for
        `target_recall` (e.g. 0.95), else its default_threshold.
        """
        self.base = Path(base_dir) if base_dir else BASE_DIR
        man = json.load(open(self.base / "gvf_models.json"))
        self.variant = variant or man["active"]
        if self.variant not in man["variants"]:
            raise ValueError(f"unknown variant {self.variant!r}; "
                             f"have {sorted(man['variants'])}")
        spec = man["variants"][self.variant]

        onnx_path = self.base / spec["onnx"]
        if not onnx_path.exists():
            raise FileNotFoundError(
                f"\nGVF model for variant {self.variant!r} not found:\n  {onnx_path}\n"
                f"Download it from the Kaggle run output and rename it to "
                f"'{spec['onnx']}'.\n")

        self.meta = json.load(open(self.base / spec["meta"]))
        self.H, self.W = self.meta["input_size"]
        self.classes = self.meta["classes"]
        self.faulty_idx = self.classes.index("faulty")
        self.mean = np.asarray(self.meta["mean"], np.float32)
        self.std = np.asarray(self.meta["std"], np.float32)

        tab = self.meta["tabular"]
        self.feats = list(tab["features"])
        self.log_feats = set(tab["log_features"])
        self.tmean = np.asarray(tab["mean"], np.float32)
        self.tstd = np.asarray(tab["std"], np.float32) + 1e-6

        if threshold is not None:
            self.threshold = float(threshold)
        elif target_recall is not None:
            tbl = spec["thresholds_by_target_recall"]
            key = str(target_recall)
            if key not in tbl:
                raise ValueError(f"no operating point for target_recall={target_recall}; "
                                 f"have {sorted(tbl)}")
            self.threshold = float(tbl[key])
        else:
            self.threshold = float(spec["default_threshold"])

        so = ort.SessionOptions()
        if num_threads:
            so.intra_op_num_threads = num_threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(onnx_path), so,
                                            providers=["CPUExecutionProvider"])
        names = {i.name for i in self.session.get_inputs()}
        if "images" not in names or "tabular" not in names:
            raise RuntimeError(f"unexpected ONNX inputs {names}; expected images+tabular")

    # ---------------------------------------------------------------- image
    @staticmethod
    def _gray(x):
        if x is None:
            return None
        return cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) if x.ndim == 3 else x

    def _stack(self, aligned, golden, anomaly, candidate=None):
        """uint8 HxWx3 on the golden's canvas: [aligned, golden, anomaly].

        Falls back the same way the training loader did when Gate 2 produced no
        maps: the raw candidate resized onto the golden canvas, zero anomaly.
        """
        g = self._gray(golden)
        if g is None:
            raise ValueError("a golden reference is required")
        hw = g.shape[:2]
        a, m = self._gray(aligned), self._gray(anomaly)
        used_maps = a is not None and m is not None
        if used_maps:
            if a.shape[:2] != hw:
                a = cv2.resize(a, hw[::-1])
            if m.shape[:2] != hw:
                m = cv2.resize(m, hw[::-1])
        else:
            c = self._gray(candidate)
            if c is None:
                raise ValueError("Gate 2 produced no maps and no candidate was given")
            # match the golden's orientation before resizing (training fallback)
            if (c.shape[0] > c.shape[1]) != (g.shape[0] > g.shape[1]):
                c = c.T
            a = cv2.resize(np.ascontiguousarray(c), hw[::-1])
            m = np.zeros_like(g)
        return np.dstack([a, g, m]), used_maps

    def _preprocess_image(self, stack):
        x = stack
        if x.shape[0] > x.shape[1]:                       # to_landscape
            x = np.ascontiguousarray(np.rot90(x))
        h, w = x.shape[:2]                                # resize_pad
        s = min(self.W / w, self.H / h)
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        r = cv2.resize(x, (nw, nh), interpolation=cv2.INTER_LINEAR)
        out = np.zeros((self.H, self.W, 3), np.uint8)
        y0, x0 = (self.H - nh) // 2, (self.W - nw) // 2
        out[y0:y0 + nh, x0:x0 + nw] = r
        valid = np.zeros((self.H, self.W), np.float32)
        valid[y0:y0 + nh, x0:x0 + nw] = 1.0
        t = (out.astype(np.float32) / 255.0 - self.mean) / self.std
        t = t.transpose(2, 0, 1) * valid[None]            # padding == exactly 0 after norm
        return np.ascontiguousarray(t[None], dtype=np.float32)

    # ------------------------------------------------------------- tabular
    def _preprocess_tabular(self, feats: Dict[str, float]):
        x = np.array([_as_float(feats.get(n)) for n in self.feats], np.float32)
        for i, n in enumerate(self.feats):
            if n in self.log_feats and np.isfinite(x[i]):
                x[i] = np.log1p(max(float(x[i]), 0.0))
        miss = np.isnan(x).astype(np.float32)
        z = np.nan_to_num((x - self.tmean) / self.tstd).clip(-6.0, 6.0)
        vec = np.concatenate([z, miss])[None].astype(np.float32)
        absent = [n for n, mflag in zip(self.feats, miss) if mflag]
        return vec, absent

    # ---------------------------------------------------------------- run
    def predict(self, aligned, golden, anomaly, feats, candidate=None) -> GvfResult:
        stack, used_maps = self._stack(aligned, golden, anomaly, candidate)
        images = self._preprocess_image(stack)
        tabular, absent = self._preprocess_tabular(feats)
        probs, dmap = self.session.run(None, {"images": images, "tabular": tabular})
        p_faulty = float(probs[0, self.faulty_idx])
        return GvfResult(
            p_faulty=p_faulty,
            p_golden=float(probs[0, 1 - self.faulty_idx]),
            verdict="REJECT_MODEL" if p_faulty >= self.threshold else "PASS",
            threshold=self.threshold,
            variant=self.variant,
            defect_map=np.asarray(dmap[0, 0], np.float32),
            used_maps=used_maps,
            missing_features=absent,
        )

    def predict_from_gate2(self, golden, g2, candidate, feats) -> GvfResult:
        """Convenience: pull `aligned` and `anomaly` straight off a Gate2Result."""
        aligned = anomaly = None
        if g2 is not None:
            aligned = getattr(g2, "aligned_candidate", None)
            smap = getattr(g2, "ssim_map", None)
            if smap is not None:
                anomaly = ((1.0 - np.asarray(smap, np.float32)) * 255.0
                           ).clip(0, 255).astype(np.uint8)
        return self.predict(aligned, golden, anomaly, feats, candidate=candidate)

    def __repr__(self):
        return (f"<GvfClassifier variant={self.variant!r} "
                f"threshold={self.threshold} input={self.H}x{self.W} "
                f"tab={len(self.feats)}>")


def available_variants(base_dir=None) -> Dict[str, bool]:
    """{variant: onnx present on disk} — for building a UI selector."""
    base = Path(base_dir) if base_dir else BASE_DIR
    man = json.load(open(base / "gvf_models.json"))
    return {n: (base / v["onnx"]).exists() for n, v in man["variants"].items()}


if __name__ == "__main__":
    import sys
    print("variants:", available_variants())
    for name, ok in available_variants().items():
        if not ok:
            print(f"  {name}: onnx not downloaded, skipped")
            continue
        clf = GvfClassifier(variant=name)
        print(" ", clf)
        # smoke test: a blank golden against itself, no gate numbers at all
        g = np.full((145, 700), 128, np.uint8)
        res = clf.predict(None, g, None, {}, candidate=g)
        print(f"   blank smoke -> p_faulty={res.p_faulty:.4f} verdict={res.verdict} "
              f"used_maps={res.used_maps} missing={len(res.missing_features)}/{len(clf.feats)}")
    sys.exit(0)
