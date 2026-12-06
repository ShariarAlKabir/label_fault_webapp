# HANDOFF — GVF LabelMIL on the Raspberry Pi

Context for a fresh session working in this folder on the Pi.

## Goal

Add a trained deep model as a decision stage to an existing, working label
inspection pipeline. The rule-based pipeline already runs on this Pi; it rejects
~75% of *good* labels, which is the problem the model is meant to fix.

## The model

`gvf_labelmil_rule3.*.onnx` — ConvNeXt-Tiny + MIL head, trained on Kaggle on
1,809 label crops (27 designs). **It is reference-aware: it does NOT classify a
raw camera frame.** It scores a comparison against a golden reference.

```
images        [N,3,256,640]  = [aligned_candidate, reference_golden, ssim_anomaly]
tabular       [N,30]         = 15 Gate-1/Gate-2 numbers standardised + 15 missing flags
->
probabilities [N,2]          classes ["golden","faulty"], so p_faulty = probs[0,1]
defect_map    [N,1,16,40]
```

Every one of those inputs is **already computed** by `app22_onnx.py`'s Gate 2 on
every inspection today. Nothing new has to be calculated — the values are
produced, used for the rule verdict, and currently thrown away.

## Two variants, both supported

`gvf_models.json` is the registry. Pick at runtime.

| Variant | Bal. acc | AUROC | Default reject | Use when |
| --- | --- | --- | --- | --- |
| `capture` | 0.985 | 0.992 | P(faulty) >= 0.585 | design was in training (known designs) |
| `sample` | 0.874 | 0.894 | P(faulty) >= 0.206 | design is new/unseen |

Both are to be tested — known and unknown designs can both turn up in
production. Defaults are each run's 0.99-faulty-recall point; other operating
points are in `gvf_models.json` and `reference/operating_points_*.csv`.

Both share one input contract, so one wrapper serves both.

## What is DONE

* Deploy folder assembled and verified; all code byte-identical to the repo
  originals and compiling clean.
* `gvf_labelmil_rule3.sample.onnx` present, opens, correct I/O, runs.
* **`gvf_onnx.py` written and verified** — preprocessing + variant loading +
  threshold handling. Its tabular path reproduces the training notebook's
  `tab_matrix` + `TabScaler` bit-exactly (max |diff| 0.0 over 200 real OOF rows).
  End-to-end sanity: real golden features -> p_faulty 0.056 PASS; real faulty
  features -> 0.877 REJECT.
* ~540 ms/label on x86 including preprocessing. Expect 2-5x on the Pi.

## What is NOT done

1. **Three weight files must be copied into this folder's root** (they already
   exist on this Pi, in the deployed `final_ui/k_fold_app17/`):
   `pairnet_encoder.onnx`, `pairnet_head.onnx` (and `best.onnx` only when
   `CROPPER_MODE: "onnx"`).
   Then run `python3 check_deploy.py` — it must print READY.
2. **The call site.** Nothing calls the model yet. `app22_onnx.py` contains zero
   references to it.
3. `gvf_labelmil_rule3.capture.onnx` not downloaded yet (from the other Kaggle
   run output; both runs export the same filename, so rename on arrival).

## The remaining work: the call site

Decision still open — **headless script** (recommended first: ~150 lines, no
patching, proves the model works on this Pi fast) or **patch the Tkinter GUI**
(adds a `gvf` compare mode next to the existing `ssim` / `convnext`).
`gvf_onnx.py` is identical either way; only the call site differs.

`cluster_rule_pipeline/step3_rule_based.py` in the main repo is the proven
template — it imports `app22_onnx` as a library and ran this exact loop over all
1,809 training images. Swap the image source for the camera.

```python
import app22_onnx as A
from gvf_onnx import GvfClassifier, features_from_report

gvf = GvfClassifier()                      # or variant="capture" / target_recall=0.95
golden  = A.load(golden_path)              # or A.normalize(captured_frame)
insp, _ = A.build_inspector(golden)
A.calibrate_thresholds(insp, golden, golden_path, "live")

report, _ = A.best_match_report(insp, [golden], candidate)
g2 = report.gate2
if g2 is None:                             # Gate 1 rejected -> force Gate 2 for the maps
    try:    g2 = insp.gate2.inspect(golden, candidate)
    except Exception: g2 = None

feats = features_from_report(report, g2, pairnet_p_faulty=pn_score)
out   = gvf.predict_from_gate2(golden, g2, candidate, feats)
print(out.verdict, out.p_faulty, out.threshold, out.variant)
```

## Gotchas that cause silent wrong answers

* **Force Gate 2.** The app normally skips Gate 2 when Gate 1 rejects. The model
  needs the maps every time. The training data was built this way
  (`gate2_forced`), so the model has seen those cases.
* **PairNet weights go in this folder's root**, next to `pairnet_meta.json`.
  `pairnet_onnx.py` globs for that meta and resolves encoder/head relative to
  *its* directory. Split them up and it sets `available = False` silently, and
  `pairnet_p_faulty` (feature 15 of 15) goes missing — it was present in all
  1,809 training rows, so this degrades accuracy without any error.
* **Never mix an onnx with the other variant's meta/threshold.** They are matched
  pairs. The variant-specific filenames exist because both Kaggle runs export
  under the identical name.
* **Don't use P >= 0.5.** Use the variant's operating point.
* `best.onnx` is opened lazily by `load_detector()` on the first ONNX detection,
  so it is optional while `CROPPER_MODE: "classical"`. Formerly loaded at module scope, so even a
  headless `import app22_onnx` fails without it — despite
  `settings.json` setting `CROPPER_MODE: "classical"`, which means it is never
  actually called for detection.

## Caveats on the model itself

* Both variants were trained with ~23 known label errors still in the dataset.
  They are explicitly interim; a clean retrain is listed as pending project work.
* The model does not remove the lighting fragility. Gate 2 still runs first and
  still produces the alignment and anomaly map, so a bad registration still
  feeds the model bad channels. The model adds tolerance to Gate 2's
  *thresholds* being wrong, not to Gate 2 *failing*. That is most of the
  0.985 -> 0.874 drop on unseen designs.
* The capture number (0.985) keeps crops of the same photo in training, so it
  only reflects reality for designs the model already knows.

## Setup on this Pi

```bash
sudo apt install python3-tk python3-picamera2
python3 -m venv --system-site-packages venv     # --system-site-packages for picamera2
source venv/bin/activate
pip install -r requirements.txt
python3 check_deploy.py                          # must print READY
```

`README_DEPLOY.md` has the full file inventory and the variant tables.
