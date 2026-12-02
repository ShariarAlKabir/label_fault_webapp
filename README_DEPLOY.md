# label_deploy_v1 — Raspberry Pi deployment folder

Self-contained folder for running the label inspection app + the trained
GVF LabelMIL model on a Raspberry Pi. Copy the whole folder to the Pi.

Run `python3 check_deploy.py` at any time to see what is still missing.

## Status: ready to ship; 2 files to be added on the Pi

Present and verified:

| File | Size | Note |
| --- | --- | --- |
| `gvf_labelmil_rule3.onnx` | 114.9 MB | **sample** run. Verified: loads, correct I/O, runs. sha256 `b1ff5a055d9c45ff` |

To be copied in **on the Pi** (they already exist there, in the deployed
`final_ui/k_fold_app17/` folder):

| File | ~Size | Note |
| --- | --- | --- |
| `pairnet_encoder.onnx` | ~100 MB | required - `pairnet_p_faulty` is feature 15 of 15 |
| `pairnet_head.onnx` | ~5 MB | required |
| `best.onnx` | ~12 MB | loaded at startup (`app22_onnx.py:5303`) though never called while `CROPPER_MODE: "classical"` |

Put all three in this folder's **root**, next to `pairnet_meta.json` -
`pairnet_onnx.py` resolves the encoder/head paths relative to wherever it
finds that file.

Optional: `best_model.onnx` (CLASSIFY mode only).

After copying them in, run `python3 check_deploy.py` on the Pi. It must print READY.

### Getting the GitHub files

```bash
git lfs install                       # BEFORE cloning, or you get 130-byte stubs
git clone https://github.com/Fabric-Fault-Detection-Project/label-prototype-v1.git
cp label-prototype-v1/k_fold_app17/*.onnx .
```

Already cloned without LFS? `git lfs pull`.

### Getting the Kaggle file

Open the saved Run 1 version of `gvf-rule-based-train.ipynb` (`SPLIT_BY="capture"`)
and download `gvf_labelmil_rule3.onnx` from its output. Do **not** re-run the
notebook unless the saved version has expired — `TRAIN_FINAL=True` retrains the
final model and costs real GPU time.

## Model variants — both supported

`gvf_models.json` is the registry. Both variants are first-class; the app picks
one at runtime, so known and unknown designs can both be tested without
reshuffling files.

| Variant | Bal. acc | AUROC | Default reject | Use when |
| --- | --- | --- | --- | --- |
| `capture` | 0.985 | 0.992 | P(faulty) >= 0.585 | the design was in training (known designs) |
| `sample` | 0.874 | 0.894 | P(faulty) >= 0.206 | the design is new/unseen |

Defaults are each run's 0.99-faulty-recall operating point. Other operating
points are in `gvf_models.json` under `thresholds_by_target_recall`, and the
full tables in `reference/operating_points_*.csv`.

Each variant's `.onnx` and `model_meta.*.json` are a **matched pair** — never mix
them. Both share one input contract (same 256x640 canvas, same 15 tabular
features, same channels and classes), which `check_deploy.py` verifies, so a
single `gvf_onnx.py` can serve both and switch at runtime.

`capture`'s `.onnx` still has to be downloaded from its Kaggle run output —
both runs export the file under the same name, so rename it to
`gvf_labelmil_rule3.capture.onnx` when it lands here.

Caveat for both: trained with ~23 known label errors still in the dataset.
Interim artifacts; a clean retrain is pending work.

## Using the model: `gvf_onnx.py`

Written and verified. It does the preprocessing and runs the session; you supply
the call site.

```python
import app22_onnx as A
from gvf_onnx import GvfClassifier, features_from_report

gvf = GvfClassifier()                        # active variant from gvf_models.json
# gvf = GvfClassifier(variant="capture")             # switch model
# gvf = GvfClassifier(variant="sample", target_recall=0.95)   # switch operating point

golden  = A.load(golden_path)                # or A.normalize(captured_frame)
insp, _ = A.build_inspector(golden)
A.calibrate_thresholds(insp, golden, golden_path, "live")

report, _ = A.best_match_report(insp, [golden], candidate)
g2 = report.gate2
if g2 is None:                               # Gate 1 rejected -> force Gate 2 for the maps
    try:    g2 = insp.gate2.inspect(golden, candidate)
    except Exception: g2 = None

feats = features_from_report(report, g2, pairnet_p_faulty=pn_score)
out   = gvf.predict_from_gate2(golden, g2, candidate, feats)
print(out.verdict, out.p_faulty, out.threshold, out.variant)
```

`out` also carries `defect_map` (16x40) with `out.heatmap((w, h))` to upscale it
for the debug plot, `used_maps` (False = Gate 2 gave nothing, degraded input) and
`missing_features` (features that fell back to the missing flag).

`available_variants()` returns `{variant: onnx_present}` for building a selector.

Verified: the tabular path reproduces the training notebook's `tab_matrix` +
`TabScaler` **exactly** (max |diff| 0.0 over 200 real OOF rows), and end-to-end
inference runs at ~540 ms/label on x86 - budget roughly 2-5x that on a Pi.

## On the Pi

```bash
sudo apt install python3-tk python3-picamera2
python3 -m venv --system-site-packages venv     # --system-site-packages for picamera2
source venv/bin/activate
pip install -r requirements.txt
python3 check_deploy.py                          # must print READY
python3 app22_onnx.py
```

## Copying

```bash
rsync -av --progress label_deploy_v1/ pi@<pi-ip>:~/label_deploy_v1/
```

rsync over scp: it resumes, and the weights total ~230 MB.
