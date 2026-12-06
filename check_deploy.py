#!/usr/bin/env python3
"""Validate this deploy folder before (and after) copying it to the Pi.

    python3 check_deploy.py

Checks the app's files are present, then validates every GVF model variant
listed in gvf_models.json: the ONNX opens, and its inputs/outputs match that
variant's model_meta.json. Exit code 0 = ready to run.
"""
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OK, BAD, SKIP = "  OK  ", " MISS ", "  --  "

CODE = ["app22_onnx.py", "detect_labels.py", "pairnet_onnx.py",
        "pairnet_meta.json", "settings.json", "gvf_models.json", "requirements.txt"]
APP_WEIGHTS = {
    "pairnet_encoder.onnx": "PairNet encoder - pairnet_p_faulty is feature 15 of 15",
    "pairnet_head.onnx":    "PairNet head",
}
# Needed only while the cropper is 'onnx'; detect_labels.py needs no weights.
CROPPER_WEIGHT = ("best.onnx", "YOLO detector - only used while CROPPER_MODE = onnx")


def cropper_mode():
    try:
        saved = json.load(open(HERE / "settings.json"))
        saved = saved.get("settings", saved)
        return str(saved.get("CROPPER_MODE", "onnx")).strip().lower()
    except Exception:
        return "onnx"
OPTIONAL = {"best_model.onnx": "ResNet50 defect classifier - CLASSIFY mode only",
            "gvf_onnx.py":     "GVF wrapper module (written; import it from your call site)"}


def sha(p, n=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while (b := f.read(n)):
            h.update(b)
    return h.hexdigest()[:16]


def check_variant(name, v, ort):
    """Returns (ready, notes). Validates the onnx/meta pair for one variant."""
    onnx, meta_p = HERE / v["onnx"], HERE / v["meta"]
    if not meta_p.exists():
        print(f"   [{BAD}] {name:8s} meta missing: {v['meta']}")
        return False
    meta = json.load(open(meta_p))
    if not onnx.exists():
        print(f"   [{BAD}] {name:8s} {v['onnx']}  <- not downloaded yet")
        return False
    print(f"   [{OK}] {name:8s} {onnx.stat().st_size/1e6:6.1f} MB  sha256:{sha(onnx)}  "
          f"bal_acc={v['bal_acc']}  reject at P>={v['default_threshold']}")
    if ort is None:
        return True
    try:
        s = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    except Exception as e:
        print(f"            ERROR opening: {type(e).__name__}: {e}")
        return False
    ins = {i.name: i.shape for i in s.get_inputs()}
    outs = {o.name: o.shape for o in s.get_outputs()}
    H, W = meta["input_size"]
    tab_dim = 2 * len(meta["tabular"]["features"])
    errs = []
    if "images" not in ins:
        errs.append("no 'images' input")
    elif list(ins["images"][1:]) != [3, H, W]:
        errs.append(f"images {ins['images'][1:]} != meta [3, {H}, {W}]")
    if "tabular" not in ins:
        errs.append("no 'tabular' input (exported with USE_TABULAR=False?)")
    elif ins["tabular"][1] != tab_dim:
        errs.append(f"tabular {ins['tabular'][1]} != meta {tab_dim}")
    for n in ("probabilities", "defect_map"):
        if n not in outs:
            errs.append(f"no '{n}' output")
    if errs:
        for e in errs:
            print(f"            MISMATCH: {e}")
        return False
    print(f"            contract OK: images{list(ins['images'])} tabular{list(ins['tabular'])} "
          f"-> probabilities{list(outs['probabilities'])} defect_map{list(outs['defect_map'])}")
    return True


def main():
    print(f"deploy folder: {HERE}\n")
    missing = []

    print("code + config")
    for n in CODE:
        p = HERE / n
        print(f" [{OK if p.exists() else BAD}] {n}")
        if not p.exists():
            missing.append(n)
    if not (HERE / "gvf_models.json").exists():
        print("\nFATAL: gvf_models.json missing, cannot check models.")
        return 1
    man = json.load(open(HERE / "gvf_models.json"))

    mode = cropper_mode()
    name, why = CROPPER_WEIGHT
    print(f"\ncropper weights   (CROPPER_MODE = {mode})")
    path = HERE / name
    if path.exists():
        print(f" [{OK}] {name:22s} {path.stat().st_size/1e6:6.1f} MB  sha256:{sha(path)}")
    elif mode == "onnx":
        print(f" [{BAD}] {name:22s} <- {why}")
        missing.append(name)
    else:
        print(f" [{SKIP}] {name:22s} not needed - cropper is 'classical' (detect_labels.py, cv2 only)")

    print("\napp weights (required)")
    for n, why in APP_WEIGHTS.items():
        p = HERE / n
        if p.exists():
            print(f" [{OK}] {n:22s} {p.stat().st_size/1e6:6.1f} MB  sha256:{sha(p)}")
        else:
            print(f" [{BAD}] {n:22s} <- {why}")
            missing.append(n)

    print("\noptional")
    for n, why in OPTIONAL.items():
        print(f" [{OK if (HERE/n).exists() else SKIP}] {n:22s} {why}")

    try:
        import onnxruntime as ort
    except ImportError:
        ort = None

    print(f"\nGVF model variants   (active = {man['active']})")
    if ort is None:
        print("   onnxruntime not installed here - contract checks skipped")
    ready = {n: check_variant(n, v, ort) for n, v in man["variants"].items()}

    # one wrapper must be able to serve both: the input contract has to match
    metas = {n: json.load(open(HERE / v["meta"])) for n, v in man["variants"].items()
             if (HERE / v["meta"]).exists()}
    if len(metas) > 1:
        keys = [(m["input_size"], m["tabular"]["features"], m["channels"], m["classes"])
                for m in metas.values()]
        print("\n   [{}] variants share one input contract - a single gvf_onnx.py serves both"
              .format(OK if all(k == keys[0] for k in keys) else BAD))

    if not ready.get(man["active"]):
        missing.append(f"active variant '{man['active']}' not usable")

    print("\nreference images")
    for d in ("golden", "sample"):
        imgs = [q for q in (HERE / d).glob("*") if q.suffix.lower() in
                {".jpg", ".jpeg", ".png", ".bmp"}] if (HERE / d).is_dir() else []
        print(f" [{OK if imgs else SKIP}] {d}/  {len(imgs)} image(s)"
              + ("   (optional: goldens are captured on the Pi)" if not imgs else ""))

    print()
    usable = [n for n, r in ready.items() if r]
    print(f"variants usable: {', '.join(usable) if usable else 'NONE'}")
    if missing:
        print(f"\nNOT READY - {len(missing)} item(s) outstanding:")
        for m in missing:
            print("   -", m)
        return 1
    print("\nREADY")
    return 0


if __name__ == "__main__":
    sys.exit(main())
