"""
app_gvf.py — live label inspection, with the GVF LabelMIL model added as a
third way of judging a label against its golden.

WHAT THIS IS
============
A standalone Tkinter app. `app22_onnx.py` is NOT modified — it is imported as a
library, the same way `cluster_rule_pipeline/step3_rule_based.py` imported it to
build this model's 1,809 training rows. Detection, cropping, normalisation,
Gate 1, Gate 2, the adaptive thresholds and the settings machinery all run
unchanged.

This app is a SUPERSET of app22's choices, not a replacement for them:

  COMPARE MODE (SETTINGS > Compare) — how a detected label is judged
    ssim       SSIM + ORB, the classic programmatic two-gate pipeline
    convnext   ConvNeXt PairNet, the trained siamese comparator
    gvf        GVF LabelMIL, the new reference-aware deep model   <-- NEW

  GVF VARIANT (SETTINGS > Compare, under the gvf option)
    capture    bal.acc 0.985   reject at P>=0.585   design was in training
    sample     bal.acc 0.874   reject at P>=0.206   design is new/unseen
    plus an operating point (target faulty-recall) per variant

  CROPPER MODE (SETTINGS > Cropper)      onnx / classical — unchanged
  THRESHOLDS   (SETTINGS > Thresholds)   every Gate 1/Gate 2 tunable — unchanged
  IMAGE PREVIEW(SETTINGS > Image Preview) blur/contrast/negative — unchanged
  APP MODE      DETECT FAULTS / CLASSIFY FAULTS — unchanged
  DEBUG PLOTS   the per-detection Gate 1/Gate 2 diagnostic — unchanged

WHY THE GVF MODEL NEEDS A GOLDEN
================================
It is reference-aware. It does not classify a camera frame — it scores a
*comparison* against a golden reference:

    images   [1,3,256,640]  = [aligned_candidate, reference_golden, ssim_anomaly]
    tabular  [1,30]         = 15 Gate-1/Gate-2 numbers standardised + 15 missing flags
    ->  probabilities [1,2] over ["golden","faulty"]
        defect_map    [1,1,16,40]

Every one of those inputs is already computed by Gate 2 on every inspection
today. Nothing new is calculated; the numbers are simply no longer discarded.
So the workflow is identical to app22's: CAPTURE GOLDEN first, then CAPTURE
SAMPLE.

WHAT IS ON SCREEN THAT APP22 DOES NOT SHOW
==========================================
* In gvf mode, BOTH verdicts. The rule pipeline's verdict is still computed and
  still displayed, because the whole point of the model is that the rules reject
  ~75% of *good* labels. Seeing "rules said REJECT, model says PASS" is how you
  judge whether the model earns its place. The headline verdict is the model's.
* P(faulty) against the active operating point, as a number and a bar.
* MODEL VIEW: the three image channels the model actually received, plus its
  defect map overlaid on the aligned candidate. This is the fastest way to catch
  the failure mode the model cannot report on itself — Gate 2 still runs first,
  so a bad registration feeds the model bad channels and it will answer
  confidently anyway. If the ALIGNED panel does not look like the GOLDEN panel,
  distrust the score.
* Which of the 15 tabular features were missing on this inspection.

GOTCHAS THIS APP HANDLES FOR YOU
================================
* Gate 2 is FORCED when Gate 1 rejects. app22 skips Gate 2 in that case, but the
  model needs the maps on every inspection and the training rows were built that
  way (`gate2_forced`). The result line says when it was forced.
* The variant's operating point is used, never P >= 0.5.
* The onnx and its meta/threshold are always taken together as a matched pair
  from gvf_models.json, so they cannot be mixed.
* PairNet is loaded from this folder, giving the model feature 15 of 15. If it
  is unavailable the app says so in the GVF MODEL card instead of quietly
  scoring without it.

SETTINGS FILES
==============
Pipeline tunables stay in `settings.json`, shared with app22 and written through
app22's own save_settings(), so both apps keep agreeing about thresholds.
This app's own three choices (compare mode, GVF variant, operating point) live
in `gvf_app_settings.json`, because app22's settings.json schema only permits
COMPARE_MODE in ("ssim", "convnext") and would reject "gvf" on its next launch.

Run it the same way as the other apps:

    source /home/buetfabric/label_test/venv/bin/activate
    python3 app_gvf.py
"""
from __future__ import annotations

import json
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk

# The whole rule pipeline, unmodified. Importing it also restores settings.json
# and loads best.onnx (~4s), which is why it happens before the GUI opens.
import app22_onnx as A
from gvf_onnx import GvfClassifier, features_from_report, available_variants

try:
    from pairnet_onnx import PairNetComparator
except Exception:                                   # noqa: BLE001
    PairNetComparator = None


# ============================================================
# CONFIG
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
GVF_RESULTS_DIR = A.RESULTS_DIR / "gvf"
GVF_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# This app's own persisted choices. Deliberately NOT settings.json: app22's
# loader only accepts COMPARE_MODE in ("ssim", "convnext") and would skip "gvf"
# with a warning on its next launch.
GVF_SETTINGS_FILE = BASE_DIR / "gvf_app_settings.json"

COMPARE_MODES = ("ssim", "convnext", "gvf")
RECALL_CHOICES = ("default", "0.9", "0.95", "0.98", "0.99", "1.0")

# Same palette and geometry as app22, so the two apps feel identical.
BG, PANEL, FG, MUTED = A.BG, A.PANEL, A.FG, A.MUTED
GREEN, BLUE, GREY, GOLD = A.GREEN, A.BLUE, A.GREY, A.GOLD
PURPLE, PURPLE_ACTIVE = "#6a3fb8", "#502f8c"
RED, OK_GREEN = "#ff6b6b", "#31c66b"

PREVIEW_WIDTH, PREVIEW_HEIGHT = A.PREVIEW_WIDTH, A.PREVIEW_HEIGHT
THUMB_WIDTH, THUMB_HEIGHT = A.THUMB_WIDTH, A.THUMB_HEIGHT

MODE_SUBTITLE = {
    "detect": "Golden vs sample — Gate 1 + Gate 2, then the chosen comparator",
    "classify": "Single-label defect classification — no golden reference used",
}


def _fmt(value, spec=".4f", dash="—"):
    """Format a value the pipeline is allowed to leave as None."""
    if value is None:
        return dash
    try:
        return format(float(value), spec)
    except (TypeError, ValueError):
        return str(value)


def load_gvf_settings():
    """This app's own choices. Never raises — a bad file just means defaults."""
    out = {"COMPARE_MODE": "gvf", "GVF_VARIANT": None, "GVF_RECALL": "default"}
    try:
        raw = json.loads(GVF_SETTINGS_FILE.read_text(encoding="utf-8"))
        saved = raw.get("settings", raw)
        if saved.get("COMPARE_MODE") in COMPARE_MODES:
            out["COMPARE_MODE"] = saved["COMPARE_MODE"]
        if saved.get("GVF_RECALL") in RECALL_CHOICES:
            out["GVF_RECALL"] = saved["GVF_RECALL"]
        if isinstance(saved.get("GVF_VARIANT"), str):
            out["GVF_VARIANT"] = saved["GVF_VARIANT"]
    except FileNotFoundError:
        pass
    except Exception as exc:                        # noqa: BLE001
        print(f"[gvf-settings] {GVF_SETTINGS_FILE.name} unreadable ({exc}) — defaults.")
    return out


def save_gvf_settings(compare_mode, variant, recall, reason=""):
    """Write-then-rename, same as app22's save_settings. Never raises."""
    payload = {
        "_comment": "app_gvf.py's own choices. Pipeline tunables live in "
                    "settings.json and are shared with app22_onnx.py.",
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "settings": {"COMPARE_MODE": compare_mode, "GVF_VARIANT": variant,
                     "GVF_RECALL": recall},
    }
    try:
        tmp = GVF_SETTINGS_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(GVF_SETTINGS_FILE)
        print(f"[gvf-settings] saved to {GVF_SETTINGS_FILE.name}"
              + (f" ({reason})" if reason else ""))
        return True
    except Exception as exc:                        # noqa: BLE001
        print(f"[gvf-settings] COULD NOT SAVE to {GVF_SETTINGS_FILE}: {exc}")
        return False


# ============================================================
# GUI APPLICATION
# ============================================================

class GvfApp:

    def __init__(self, root):
        self.root = root
        self.camera = A.Camera()

        self.running = True
        self.busy = False
        self.result_mode = False

        self.latest_frame = None          # BGR, newest preview frame
        self.preview_photo = None
        self.thumb_photo = None
        self.model_photo = None
        self.classify_thumb_photo = None

        # -- golden reference + rule pipeline state (same objects as app22) --
        self.golden_img = None
        self.golden_path = None
        self.inspector = None
        self.target_size = None
        self.threshold_info = None

        # -- this app's own choices --
        saved = load_gvf_settings()
        self.compare_mode = saved["COMPARE_MODE"]
        self.saved_variant = saved["GVF_VARIANT"]
        self.saved_recall = saved["GVF_RECALL"]

        # -- GVF model --
        self.gvf = None
        self.gvf_ready = False
        self.gvf_loading = False
        self.available = available_variants()
        self.usable = [n for n, ok in self.available.items() if ok]
        man = json.load(open(BASE_DIR / "gvf_models.json"))
        self.manifest = man
        want = self.saved_variant or man["active"]
        if not self.available.get(want):
            want = self.usable[0] if self.usable else man["active"]
        self.gvf_variant = want
        self.gvf_recall = self.saved_recall

        # -- PairNet: the siamese comparator, AND tabular feature 15 of 15 --
        # The golden is encoded ONCE and the tokens reused for every candidate,
        # so an inspection runs the backbone on the candidate only.
        self.pairnet = None
        self.pairnet_golden = None
        self.pairnet_reason = ""
        self._init_pairnet()

        # -- DEBUG PLOTS (unchanged from app22) --
        self.debug_jobs = []
        self.debug_index = 0
        self.debug_rendering = False
        self.debug_win = None
        self.debug_image_label = None
        self.debug_counter_label = None
        self.debug_photo = None

        # -- MODEL VIEW (gvf mode only) --
        self.model_views = []
        self.model_index = 0
        self.model_win = None
        self.model_image_label = None
        self.model_counter_label = None
        self.model_detail_label = None

        # -- CLASSIFY FAULTS mode (unchanged from app22) --
        self.mode = A.START_MODE
        self.classifier = A.FaultClassifier()
        self.classifier_ready = False

        # -- SETTINGS window --
        self.settings_win = None
        self.settings_vars = {}
        self.cropper_var = None
        self.compare_var = None
        self.gvf_variant_var = None
        self.gvf_recall_var = None
        self.preview_source_bgr = None
        self.preview_before_photo = None
        self.preview_after_photo = None
        self.preview_blur_var = None

        self._build_ui()
        self._restore_previous_golden()
        if self.compare_mode == "gvf":
            self._start_gvf_load()
        if self.mode == "classify":
            self._start_classifier_load()
        self._preview_loop()

    # ---------------- backends ----------------

    def _init_pairnet(self):
        """PairNet is optional to the app but NOT optional to GVF accuracy.

        `pairnet_p_faulty` was present in all 1,809 training rows. If it goes
        missing the scaler maps it to 0 with its missing-flag set and the model
        keeps running — quieter and less accurate. So a failure is surfaced in
        the UI, not only on the console.
        """
        self.pairnet_reason = "pairnet_onnx.py not importable"
        if PairNetComparator is None:
            return
        try:
            pn = PairNetComparator(str(BASE_DIR), threshold=A.PAIRNET_THRESHOLD,
                                   prefer_int8=A.PAIRNET_INT8, num_threads=4)
            if pn.available:
                self.pairnet = pn
                self.pairnet_reason = f"{pn.which}, S={pn.S} K={pn.K}"
                print(f"[pairnet] ready ({self.pairnet_reason})")
            else:
                self.pairnet_reason = pn.reason
                print(f"[pairnet] UNAVAILABLE: {pn.reason} — 'convnext' mode cannot "
                      f"run and gvf loses feature 15/15 (pairnet_p_faulty)")
        except Exception as exc:                    # noqa: BLE001
            self.pairnet_reason = str(exc)
            print(f"[pairnet] init failed: {exc}")

    def _start_gvf_load(self):
        """Load the ONNX session off the Tk thread — it is a ~115 MB graph."""
        if not self.usable:
            self._refresh_compare_card()
            messagebox.showerror(
                "No GVF model",
                "None of the variants in gvf_models.json have their .onnx on disk:\n\n"
                + "\n".join(f"  {n}  ->  {self.manifest['variants'][n]['onnx']}"
                            for n in self.available)
                + "\n\nDownload it from the Kaggle run output and rename it as "
                  "gvf_models.json expects.")
            return
        if self.gvf_loading:
            return
        self.gvf_loading = True
        self._set_busy(True, f"Loading GVF model '{self.gvf_variant}' …")
        self._set_progress(15)
        threading.Thread(target=self._gvf_load_worker,
                         args=(self.gvf_variant, self.gvf_recall), daemon=True).start()

    def _gvf_load_worker(self, variant, recall):
        try:
            started = time.time()
            kwargs = {} if recall == "default" else {"target_recall": float(recall)}
            gvf = GvfClassifier(variant=variant, num_threads=4, **kwargs)
            took = time.time() - started
            self.gvf = gvf
            self.gvf_ready = True
            self.gvf_loading = False
            self._set_progress(100, f"GVF model '{variant}' ready")
            self.root.after(0, lambda: self._gvf_loaded_ui(took))
        except Exception as exc:                    # noqa: BLE001
            self.gvf_ready = False
            self.gvf_loading = False
            message = f"Could not load the GVF model.\n\n{exc}"
            self.root.after(0, lambda: self._fail(message))

    def _gvf_loaded_ui(self, took):
        print(f"[gvf] {self.gvf!r} loaded in {took:.1f}s")
        self._refresh_compare_card()
        self._set_busy(False, self._ready_status())

    def _ready_status(self):
        if self.mode == "classify":
            return ("Classifier ready — press CLASSIFY" if self.classifier_ready
                    else "Camera ready")
        if self.golden_img is None:
            return "Camera ready — capture a golden reference first"
        return "Camera ready — capture a sample to inspect"

    # ---------------- UI ----------------

    def _build_ui(self):
        r = self.root
        r.title("Label Inspection — SSIM / ConvNeXt / GVF")
        r.configure(bg=BG)

        # Sized from the real screen, same rule as app22: ask for a roomy
        # window but never more than the display actually has.
        screen_w, screen_h = r.winfo_screenwidth(), r.winfo_screenheight()
        window_w = max(1000, min(1440, screen_w - 40))
        window_h = max(700, min(980, screen_h - 60))
        r.geometry(f"{window_w}x{window_h}"
                   f"+{max(0, (screen_w - window_w) // 2)}"
                   f"+{max(0, (screen_h - window_h) // 2)}")
        r.minsize(1000, 700)
        r.protocol("WM_DELETE_WINDOW", self.close)

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        # -- header: title row, then subtitle + app-mode buttons --
        # Two stacked rows, not one: title + subtitle + both mode buttons on a
        # single row overflows this window width and squeezes the last widget
        # off past the right edge.
        header = tk.Frame(r, bg=BG)
        header.pack(fill=tk.X, padx=18, pady=(14, 6))

        title_row = tk.Frame(header, bg=BG)
        title_row.pack(fill=tk.X)
        tk.Label(title_row, text="Label Inspection System",
                 font=("DejaVu Sans", 22, "bold"), fg=FG, bg=BG).pack(side=tk.LEFT)

        subtitle_row = tk.Frame(header, bg=BG)
        subtitle_row.pack(fill=tk.X, pady=(4, 0))
        self.subtitle_label = tk.Label(subtitle_row, text=MODE_SUBTITLE[A.START_MODE],
                                       font=("DejaVu Sans", 11), fg=MUTED, bg=BG)
        self.subtitle_label.pack(side=tk.LEFT)

        mode_box = tk.Frame(subtitle_row, bg=BG)
        mode_box.pack(side=tk.RIGHT)
        self.mode_buttons = {}
        for key, text in (("detect", "DETECT FAULTS"), ("classify", "CLASSIFY FAULTS")):
            button = tk.Button(mode_box, text=text, font=("DejaVu Sans", 11, "bold"),
                               width=15, height=1, fg="white", relief=tk.FLAT,
                               activeforeground="white",
                               command=lambda k=key: self.on_set_mode(k))
            button.pack(side=tk.LEFT, padx=(8, 0))
            self.mode_buttons[key] = button

        body = tk.Frame(r, bg=BG)
        body.pack(fill=tk.BOTH, expand=True, padx=18, pady=6)

        # -- left: live preview / annotated result --
        left = tk.Frame(body, bg=PANEL, highlightthickness=1,
                        highlightbackground="#33383f")
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.view_title = tk.Label(left, text="LIVE CAMERA",
                                   font=("DejaVu Sans", 12, "bold"),
                                   fg=MUTED, bg=PANEL, anchor="w")
        self.view_title.pack(fill=tk.X, padx=12, pady=(10, 6))
        holder = tk.Frame(left, bg="black", width=PREVIEW_WIDTH, height=PREVIEW_HEIGHT)
        holder.pack(padx=12, pady=(0, 12))
        holder.pack_propagate(False)
        self.preview_label = tk.Label(holder, bg="black")
        self.preview_label.pack(fill=tk.BOTH, expand=True)

        # -- right: golden / classifier card, compare card, result --
        right = tk.Frame(body, bg=BG, width=360)
        right.pack(side=tk.LEFT, fill=tk.BOTH, padx=(14, 0))
        right.pack_propagate(False)

        # gbox (golden) and cbox (classifier) share one slot; _apply_mode_ui
        # packs whichever the current app mode needs, so the two pipelines
        # never contend for a widget.
        gbox = tk.Frame(right, bg=PANEL, highlightthickness=1,
                        highlightbackground="#33383f")
        self.gbox = gbox
        tk.Label(gbox, text="GOLDEN REFERENCE", font=("DejaVu Sans", 12, "bold"),
                 fg=MUTED, bg=PANEL, anchor="w").pack(fill=tk.X, padx=12, pady=(10, 6))
        # Fixed-size holder with pack_propagate(False) rather than width/height
        # on the Label itself: Tk reads those as character cells while a label
        # shows text but as PIXELS once an image is set, which renders the
        # thumbnail into a near-invisible box.
        thumb_holder = tk.Frame(gbox, bg="black", width=THUMB_WIDTH, height=THUMB_HEIGHT)
        thumb_holder.pack(padx=12, pady=(0, 8))
        thumb_holder.pack_propagate(False)
        self.thumb_label = tk.Label(thumb_holder, text="no golden captured",
                                    bg="black", fg=MUTED)
        self.thumb_label.pack(fill=tk.BOTH, expand=True)
        self.golden_info = tk.Label(gbox, text="—", font=("DejaVu Sans", 9), fg=MUTED,
                                    bg=PANEL, justify=tk.LEFT, anchor="w", wraplength=320)
        self.golden_info.pack(fill=tk.X, padx=12, pady=(0, 10))

        cbox = tk.Frame(right, bg=PANEL, highlightthickness=1,
                        highlightbackground="#33383f")
        self.cbox = cbox
        tk.Label(cbox, text="FAULT CLASSIFIER", font=("DejaVu Sans", 12, "bold"),
                 fg=MUTED, bg=PANEL, anchor="w").pack(fill=tk.X, padx=12, pady=(10, 6))
        classify_holder = tk.Frame(cbox, bg="black", width=THUMB_WIDTH, height=THUMB_HEIGHT)
        classify_holder.pack(padx=12, pady=(0, 8))
        classify_holder.pack_propagate(False)
        self.classify_thumb_label = tk.Label(classify_holder,
                                             text="no label classified yet",
                                             bg="black", fg=MUTED)
        self.classify_thumb_label.pack(fill=tk.BOTH, expand=True)
        self.classifier_info = tk.Label(cbox, text="model not loaded yet",
                                        font=("DejaVu Sans", 9), fg=MUTED, bg=PANEL,
                                        justify=tk.LEFT, anchor="w", wraplength=320)
        self.classifier_info.pack(fill=tk.X, padx=12, pady=(0, 10))

        # Compare card: which comparator is live, and its settings. Read-only
        # here; SETTINGS > Compare is where it changes, exactly as app22 does it.
        self.compare_box = tk.Frame(right, bg=PANEL, highlightthickness=1,
                                    highlightbackground="#33383f")
        tk.Label(self.compare_box, text="COMPARE MODE",
                 font=("DejaVu Sans", 12, "bold"), fg=MUTED, bg=PANEL,
                 anchor="w").pack(fill=tk.X, padx=12, pady=(10, 6))
        self.compare_info = tk.Label(self.compare_box, text="", font=("DejaVu Sans", 9),
                                     fg=MUTED, bg=PANEL, justify=tk.LEFT, anchor="w",
                                     wraplength=320)
        self.compare_info.pack(fill=tk.X, padx=12, pady=(0, 10))

        rbox = tk.Frame(right, bg=PANEL, highlightthickness=1,
                        highlightbackground="#33383f")
        self.rbox = rbox
        rbox.pack(fill=tk.BOTH, expand=True, pady=(12, 0))
        tk.Label(rbox, text="RESULT", font=("DejaVu Sans", 12, "bold"),
                 fg=MUTED, bg=PANEL, anchor="w").pack(fill=tk.X, padx=12, pady=(10, 6))
        self.verdict_label = tk.Label(rbox, text="—", font=("DejaVu Sans", 18, "bold"),
                                      fg=FG, bg=PANEL, anchor="w")
        self.verdict_label.pack(fill=tk.X, padx=12)

        # P(faulty) bar: the number plus where it sits against the threshold.
        # Drawn rather than described because the only thing that matters at a
        # glance is which side of the operating point the score landed on.
        self.prob_label = tk.Label(rbox, text="", font=("DejaVu Sans Mono", 10),
                                   fg=MUTED, bg=PANEL, anchor="w")
        self.prob_label.pack(fill=tk.X, padx=12, pady=(4, 2))
        self.prob_canvas = tk.Canvas(rbox, height=14, bg="#14161a",
                                     highlightthickness=0)
        self.prob_canvas.pack(fill=tk.X, padx=12, pady=(0, 6))

        self.result_text = tk.Label(rbox, text="", font=("DejaVu Sans Mono", 9),
                                    fg=MUTED, bg=PANEL, justify=tk.LEFT, anchor="nw",
                                    wraplength=320)
        self.result_text.pack(fill=tk.BOTH, expand=True, padx=12, pady=(4, 12))

        # -- status + progress + buttons --
        self.status_label = tk.Label(r, text="Camera ready", font=("DejaVu Sans", 13),
                                     fg=FG, bg=BG)
        self.status_label.pack(pady=(10, 4))

        style.configure("Gvf.Horizontal.TProgressbar", troughcolor=PANEL,
                        background=BLUE, bordercolor=BG, lightcolor=BLUE,
                        darkcolor=BLUE)
        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_bar = ttk.Progressbar(
            r, orient=tk.HORIZONTAL, mode="determinate", length=460, maximum=100.0,
            variable=self.progress_var, style="Gvf.Horizontal.TProgressbar")
        self.progress_bar.pack(pady=(0, 4))

        buttons = tk.Frame(r, bg=BG)
        buttons.pack(pady=(0, 16))

        def mk(text, color, active, cmd):
            return tk.Button(buttons, text=text, font=("DejaVu Sans", 14, "bold"),
                             width=17, height=2, bg=color, fg="white",
                             activebackground=active, activeforeground="white",
                             relief=tk.FLAT, command=cmd)

        self.golden_button = mk("CAPTURE GOLDEN", GOLD, "#8f6a09", self.on_capture_golden)
        self.sample_button = mk("CAPTURE SAMPLE", GREEN, "#008844", self.on_capture_sample)
        self.classify_button = mk("CLASSIFY", GREEN, "#008844", self.on_classify)
        self.continue_button = mk("CONTINUE", BLUE, "#005fa3", self.on_continue)
        self.model_button = mk("MODEL VIEW", PURPLE, PURPLE_ACTIVE, self.on_model_view)
        self.debug_button = mk("DEBUG PLOTS", PURPLE, PURPLE_ACTIVE, self.on_view_debug)
        self.settings_button = mk("SETTINGS", PURPLE, PURPLE_ACTIVE, self.on_open_settings)
        self.quit_button = mk("QUIT", GREY, "#3c4147", self.close)

        self.continue_button.config(state=tk.DISABLED)
        self.sample_button.config(state=tk.DISABLED)
        self.model_button.config(state=tk.DISABLED)
        self.debug_button.config(state=tk.DISABLED)
        self.classify_button.config(state=tk.DISABLED)

        self.mode = A.START_MODE
        self._apply_mode_ui()
        self._refresh_compare_card()

    # ---------------- app mode ----------------

    def _apply_mode_ui(self):
        """Show the panels + buttons belonging to the current app mode.

        The live preview, the RESULT panel and the detector are shared; only the
        reference card and the button row swap.
        """
        detect_mode = self.mode == "detect"

        for key, button in self.mode_buttons.items():
            selected = key == self.mode
            button.config(bg=BLUE if selected else GREY,
                          activebackground="#005fa3" if selected else "#3c4147")
        self.subtitle_label.config(text=MODE_SUBTITLE[self.mode])

        self.gbox.pack_forget()
        self.cbox.pack_forget()
        self.compare_box.pack_forget()
        (self.gbox if detect_mode else self.cbox).pack(fill=tk.X, before=self.rbox)
        if detect_mode:
            self.compare_box.pack(fill=tk.X, pady=(12, 0), before=self.rbox)

        for button in (self.golden_button, self.sample_button, self.classify_button,
                       self.continue_button, self.model_button, self.debug_button,
                       self.settings_button, self.quit_button):
            button.grid_remove()
        # Two grid rows. All of these on one row overflows the window width and
        # pushes the last button off past the right edge.
        primary = ([self.golden_button, self.sample_button, self.continue_button]
                   if detect_mode else [self.classify_button, self.continue_button])
        secondary = ([self.model_button, self.debug_button, self.settings_button,
                      self.quit_button] if detect_mode
                     else [self.settings_button, self.quit_button])
        for column, button in enumerate(primary):
            button.grid(row=0, column=column, padx=8, pady=(0, 10))
        for column, button in enumerate(secondary):
            button.grid(row=1, column=column, padx=8)

    def on_set_mode(self, mode):
        if self.busy or mode == self.mode:
            return
        self.mode = mode
        self.result_mode = False
        self.view_title.config(text="LIVE CAMERA")
        self._clear_result_panel()
        self._apply_mode_ui()

        if mode == "classify" and not self.classifier_ready:
            self._start_classifier_load()
        else:
            self._set_busy(False, self._ready_status())

    def _refresh_compare_card(self):
        """Keep the COMPARE MODE card showing exactly what is live right now."""
        mode = self.compare_mode
        if mode == "ssim":
            text = ("SSIM + ORB  (programmatic)\n"
                    "the classic two-gate pipeline\n"
                    "thresholds: SETTINGS > Thresholds")
            colour = MUTED
        elif mode == "convnext":
            if self.pairnet is not None:
                text = (f"ConvNeXt PairNet  (siamese)\n"
                        f"{self.pairnet_reason}\n"
                        f"reject at P(faulty) >= {A.PAIRNET_THRESHOLD:.2f}")
                colour = MUTED
            else:
                text = f"ConvNeXt PairNet UNAVAILABLE\n{self.pairnet_reason}"
                colour = RED
        else:
            if self.gvf is not None:
                spec = self.manifest["variants"].get(self.gvf.variant, {})
                pn_line = ("pairnet: on (feature 15/15)" if self.pairnet is not None
                           else f"pairnet MISSING: {self.pairnet_reason}")
                text = (f"GVF LabelMIL  (deep, reference-aware)\n"
                        f"variant: {self.gvf.variant}   "
                        f"recall: {self.gvf_recall}\n"
                        f"bal.acc {spec.get('bal_acc', '—')}  "
                        f"AUROC {spec.get('auroc', '—')}\n"
                        f"reject at P(faulty) >= {self.gvf.threshold:.4f}\n"
                        f"{pn_line}")
                colour = MUTED if self.pairnet is not None else GOLD
            elif not self.usable:
                text = ("GVF LabelMIL — NO .onnx ON DISK\n"
                        + "\n".join(f"{n}: missing" for n in self.available))
                colour = RED
            else:
                text = f"GVF LabelMIL  variant: {self.gvf_variant}\nloading…"
                colour = MUTED
        self.compare_info.config(text=text, fg=colour)

    # ---------------- image helpers ----------------

    def _show_image(self, widget, img_bgr, width, height=None):
        if height is None:
            h, w = img_bgr.shape[:2]
            height = max(1, int(width * h / w))
        disp = cv2.resize(img_bgr, (width, height), interpolation=cv2.INTER_AREA)
        photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB)))
        widget.configure(image=photo, text="")
        return photo

    def _show_image_fit(self, widget, img_bgr, max_width, max_height):
        """Scale to fit inside the box, preserving aspect ratio — the golden can
        be landscape or portrait, and the 4:3 sensor frame would otherwise be
        squashed into the 16:9 preview."""
        h, w = img_bgr.shape[:2]
        scale = min(max_width / w, max_height / h)
        return self._show_image(widget, img_bgr,
                                max(1, int(w * scale)), max(1, int(h * scale)))

    def _preview_loop(self):
        if not self.running:
            return
        # While a result is on screen the loop keeps rescheduling without
        # drawing. Never start a second loop — they compound and freeze the Pi.
        if self.result_mode:
            self.root.after(120, self._preview_loop)
            return
        try:
            frame = self.camera.read_bgr()
            if frame is not None:
                self.latest_frame = frame
                self.preview_photo = self._show_image_fit(
                    self.preview_label, frame, PREVIEW_WIDTH, PREVIEW_HEIGHT)
        except Exception as exc:                    # noqa: BLE001
            print("Camera preview error:", exc)
        self.root.after(30, self._preview_loop)

    # ---------------- state helpers ----------------

    def _comparator_ready(self):
        """Can the selected compare mode actually run right now?"""
        if self.compare_mode == "convnext":
            return self.pairnet is not None
        if self.compare_mode == "gvf":
            return self.gvf_ready
        return True

    def _set_busy(self, busy, status=None):
        self.busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        self.golden_button.config(state=state)
        self.sample_button.config(
            state=tk.DISABLED if (busy or self.golden_img is None
                                  or not self._comparator_ready()) else tk.NORMAL)
        self.continue_button.config(
            state=tk.NORMAL if (not busy and self.result_mode) else tk.DISABLED)
        self.model_button.config(
            state=tk.NORMAL if (not busy and self.model_views) else tk.DISABLED)
        self.debug_button.config(
            state=tk.NORMAL if (not busy and self.debug_jobs) else tk.DISABLED)
        self.classify_button.config(
            state=tk.DISABLED if (busy or not self.classifier_ready) else tk.NORMAL)
        for button in self.mode_buttons.values():
            button.config(state=state)
        if status is not None:
            self.status_label.config(text=status)
        if not busy:
            self.progress_var.set(0.0)
        self.root.update_idletasks()

    def _set_progress(self, pct, status=None):
        """Thread-safe: schedules the update on the Tk main thread. Call from a
        worker with 0-100; the last call before a result should be 100."""
        def _apply():
            self.progress_var.set(max(0.0, min(100.0, pct)))
            if status is not None:
                self.status_label.config(text=status)
        self.root.after(0, _apply)

    def _draw_prob_bar(self, p_faulty, threshold):
        c = self.prob_canvas
        c.delete("all")
        width = max(1, c.winfo_width())
        if width <= 1:                       # not laid out yet on the first result
            self.root.after(30, lambda: self._draw_prob_bar(p_faulty, threshold))
            return
        fill_w = int(width * max(0.0, min(1.0, p_faulty)))
        colour = RED if p_faulty >= threshold else OK_GREEN
        c.create_rectangle(0, 0, width, 14, fill="#14161a", outline="")
        c.create_rectangle(0, 0, fill_w, 14, fill=colour, outline="")
        x = int(width * max(0.0, min(1.0, threshold)))
        c.create_line(x, 0, x, 14, fill=FG, width=2)

    def _clear_result_panel(self):
        self.verdict_label.config(text="—", fg=FG)
        self.prob_label.config(text="")
        self.prob_canvas.delete("all")
        self.result_text.config(text="")

    def _restore_previous_golden(self):
        """Reuse a golden left in golden/ by a previous run (app22's included —
        both apps use the same folder and the same 700px normalisation)."""
        existing = sorted(p for p in A.GOLDEN_DIR.iterdir()
                          if p.is_file() and p.suffix.lower() in A.EXTENSIONS)
        if not existing:
            return
        try:
            golden = A.load(existing[0])
        except Exception:                           # noqa: BLE001
            return
        self.golden_img = golden
        self.pairnet_golden = None                  # golden changed -> drop cache
        self.golden_path = existing[0]
        self.inspector, self.target_size = A.build_inspector(golden)
        self.thumb_photo = self._show_image_fit(self.thumb_label, golden,
                                                THUMB_WIDTH, THUMB_HEIGHT)
        self.golden_info.config(
            text=(f"{existing[0].name}\n"
                  f"size: {golden.shape[1]} x {golden.shape[0]} px\n"
                  f"thresholds: pipeline defaults\n"
                  f"(recapture the golden to calibrate them)"))
        self.status_label.config(text="Previous golden restored — ready for samples")

    # ---------------- GOLDEN ----------------

    def on_capture_golden(self):
        if self.busy:
            return
        if self.latest_frame is None:
            messagebox.showerror("Camera Error", "Camera frame is not available.")
            return
        frame = self.latest_frame.copy()
        self.result_mode = False
        self.view_title.config(text="LIVE CAMERA")
        self._clear_result_panel()
        self._set_busy(True, "Capturing golden — running detector…")
        threading.Thread(target=self._golden_worker, args=(frame,), daemon=True).start()

    def _golden_worker(self, frame):
        try:
            self._set_progress(5, "Running detector on golden frame…")
            detections = A.detect(frame)
            if not detections:
                raise RuntimeError("No label detected in the golden frame. "
                                   "Reposition the label and try again.")
            preferred = [d for d in detections if d["class_name"] == A.PREFER_CLASS]
            best = max(preferred or detections, key=lambda d: d["confidence"])

            crop = A.crop_of(frame, best["box"])
            if crop.size == 0 or min(crop.shape[:2]) < A.MIN_CROP_DIM:
                raise RuntimeError("Detected label crop is too small to use as a golden.")

            self._set_progress(15, "Saving golden crop…")
            A.clear_dir(A.GOLDEN_DIR)               # keep exactly ONE golden
            golden_path = A.GOLDEN_DIR / A.GOLDEN_CROP_NAME
            cv2.imwrite(str(golden_path), crop)

            golden_img = A.load(golden_path)        # same 700px normalisation
            inspector, target_size = A.build_inspector(golden_img)
            self.root.after(0, lambda: self._golden_captured_ui(
                golden_img, golden_path, inspector, target_size, best))

            # The adaptive Gate-2 thresholds still matter in gvf mode: they
            # shape severity_frac / diff_severity_frac, two of the 15 numbers
            # the model is fed, and they set the rule verdict shown alongside
            # the model's.
            self._set_progress(20, "Calibrating thresholds from synthetic probes…")

            def progress(i, n):
                self._set_progress(20 + 75 * i / max(1, n),
                                   f"Calibrating thresholds from synthetic probes… {i}/{n}")

            info = A.calibrate_thresholds(inspector, golden_img, golden_path,
                                          "golden_live", progress=progress)
            self._set_progress(100, "Golden ready — capture a sample to inspect")
            self.root.after(0, lambda: self._golden_calibrated_ui(info))
        except Exception as exc:                    # noqa: BLE001
            message = str(exc)
            self.root.after(0, lambda: self._fail(message))

    def _golden_captured_ui(self, golden_img, golden_path, inspector, target_size, det):
        self.golden_img = golden_img
        self.pairnet_golden = None                  # golden changed -> drop cache
        self.golden_path = golden_path
        self.inspector = inspector
        self.target_size = target_size
        self.thumb_photo = self._show_image_fit(self.thumb_label, golden_img,
                                                THUMB_WIDTH, THUMB_HEIGHT)
        self.golden_info.config(
            text=(f"{golden_path.name}   ({det['class_name']} {det['confidence']:.2f})\n"
                  f"size: {golden_img.shape[1]} x {golden_img.shape[0]} px\n"
                  f"gate1 target: {target_size[0]:.0f} x {target_size[1]:.0f}"))

    def _golden_calibrated_ui(self, info):
        self.threshold_info = info
        self.golden_info.config(
            text=(self.golden_info.cget("text") +
                  f"\nseverity_frac {info['global_severity']:.4f} -> "
                  f"{info['adaptive_severity']:.4f}"
                  f"\ndiff_severity {info['global_diff']:.4f} -> "
                  f"{info['adaptive_diff']:.4f}"
                  f"\nprobes used: {info['n_usable']}/{info['n_probes']}"))
        self._set_busy(False, "Golden ready — capture a sample to inspect")

    # ---------------- SAMPLE ----------------

    def on_capture_sample(self):
        if self.busy:
            return
        if self.golden_img is None or self.inspector is None:
            messagebox.showwarning("No Golden", "Capture a golden reference first.")
            return
        if not self._comparator_ready():
            messagebox.showwarning(
                "Comparator not ready",
                f"Compare mode '{self.compare_mode}' cannot run yet.\n\n"
                + (f"PairNet: {self.pairnet_reason}" if self.compare_mode == "convnext"
                   else "The GVF model is still loading."))
            return
        if self.latest_frame is None:
            messagebox.showerror("Camera Error", "Camera frame is not available.")
            return
        frame = self.latest_frame.copy()
        self.result_mode = False
        self._clear_result_panel()
        # Free the previous frame's parked arrays before allocating this one's.
        self._release_debug_jobs()
        self.model_views = []
        self._set_busy(True, "Capturing sample — running detector…")
        threading.Thread(target=self._sample_worker, args=(frame,), daemon=True).start()

    def _sample_worker(self, frame):
        """One camera frame -> detector -> the selected comparator, per label."""
        try:
            started = time.time()
            A.PROF.reset()
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            mode = self.compare_mode

            self._set_progress(5, "Saving sample frame…")
            with A.PROF.stage("save_sample_frame"):
                A.clear_dir(A.SAMPLE_DIR)
                sample_path = A.SAMPLE_DIR / A.SAMPLE_FRAME_NAME
                cv2.imwrite(str(sample_path), frame)

            self._set_progress(10, "Running detector on sample frame…")
            with A.PROF.stage("detect"):
                detections = A.detect(frame)
            if not detections:
                raise RuntimeError("No label detected in the sample frame.")

            # The golden's PairNet encoding is computed once and reused for
            # every candidate, here and across inspections.
            needs_pairnet = mode == "convnext" or (mode == "gvf" and self.pairnet)
            if needs_pairnet and self.pairnet is not None and self.pairnet_golden is None:
                self._set_progress(14, "Encoding golden for PairNet (once)…")
                with A.PROF.stage("pairnet_encode_golden"):
                    self.pairnet_golden = self.pairnet.encode_golden(self.golden_img)

            annotated = frame.copy()
            lines, debug_jobs, views = [], [], []
            any_reject, n_accept, n_rule_reject = False, 0, 0
            n_dets = len(detections)

            for idx, det in enumerate(detections, start=1):
                self._set_progress(
                    15 + 80 * (idx - 1) / n_dets,
                    f"Comparing detection {idx}/{n_dets} with {mode}…")

                with A.PROF.stage("crop"):
                    crop = A.crop_of(frame, det["box"])
                if crop.size == 0 or min(crop.shape[:2]) < A.MIN_CROP_DIM:
                    A.draw_verdict_box(annotated, det["box"], False, f"#{idx} REJECTED")
                    lines.append(f"#{idx} REJECTED — crop too small")
                    any_reject = True
                    continue

                candidate = A.normalize(crop)
                view = None

                if mode == "convnext":
                    # Siamese comparator: no Gate 1 / Gate 2 at all, exactly as
                    # app22 runs this mode.
                    with A.PROF.stage("convnext_score_pair"):
                        prob = self.pairnet.score_pair(self.pairnet_golden, candidate)
                    report = A.convnext_report(prob, A.PAIRNET_THRESHOLD)
                    matched_golden = self.golden_img
                    accepted = report.verdict == "PASS"
                    head_prob, head_thr = prob, A.PAIRNET_THRESHOLD
                    detail = [f"#{idx} {'ACCEPTED' if accepted else 'REJECTED'}"
                              f"   P(faulty) {prob:.4f} / {A.PAIRNET_THRESHOLD:.2f}",
                              "    convnext pairnet (no gate 1/2)"]

                else:
                    # Both 'ssim' and 'gvf' run the full rule pipeline: in gvf
                    # mode it is what produces the model's 15 numbers and its
                    # image channels.
                    with A.PROF.stage("rule_pipeline"):
                        report, matched_golden = A.best_match_report(
                            self.inspector, [self.golden_img], candidate)
                    rule_pass = report.verdict == "PASS"
                    n_rule_reject += int(not rule_pass)

                    if mode == "ssim":
                        accepted = rule_pass
                        head_prob = head_thr = None
                        detail = self._ssim_detail(idx, accepted, report)
                    else:
                        out, g2, gate2_forced, pn_score = self._run_gvf(
                            idx, candidate, report)
                        accepted = out.verdict == "PASS"
                        head_prob, head_thr = out.p_faulty, out.threshold
                        detail = self._gvf_detail(idx, accepted, out, g2, report,
                                                  rule_pass, gate2_forced)
                        view = {
                            "name": f"detection #{idx} ({det['confidence']:.2f})",
                            "golden": (self.golden_img if matched_golden is None
                                       else matched_golden),
                            "candidate": candidate, "g2": g2, "out": out,
                            "report": report, "rule_pass": rule_pass,
                            "gate2_forced": gate2_forced, "pn_score": pn_score,
                        }

                n_accept += int(accepted)
                any_reject = any_reject or not accepted
                tag = "ACCEPTED" if accepted else "REJECTED"
                box_text = (f"#{idx} {tag} ({det['confidence']:.2f})" if head_prob is None
                            else f"#{idx} {tag} P={head_prob:.3f}")
                A.draw_verdict_box(annotated, det["box"], accepted, box_text)

                if view is not None:
                    views.append(view)

                # Same deferred multi-panel diagnostic app22 parks: rendered
                # only if this detection is actually opened in DEBUG PLOTS.
                case_prefix = (f"{A.stage_label(report).replace(' ', '')}_"
                               f"{tag}_det{idx:02d}")
                debug_jobs.append(A.DebugJob(
                    set_name=f"Sample {timestamp} — detection #{idx}",
                    golden_bgr=(matched_golden if matched_golden is not None
                                else self.golden_img),
                    candidate_bgr=candidate,
                    report=A.trim_report_for_debug(report),
                    out_path=A.DEBUG_DIR / f"debug_{timestamp}_{case_prefix}.png",
                    golden_label=self.golden_path.name if self.golden_path else None,
                    candidate_label=f"detection #{idx} ({det['confidence']:.2f}) — {tag}",
                ))

                lines.append("\n".join(detail))
                print("\n".join(detail))

            with A.PROF.stage("save_result_image"):
                result_path = GVF_RESULTS_DIR / f"result_{timestamp}.jpg"
                cv2.imwrite(str(result_path), annotated)

            elapsed = time.time() - started
            profile_text = A.PROF.report(elapsed)
            print(f"\n===== TIMING  {mode} {timestamp}  "
                  f"({n_dets} detection(s), {elapsed:.2f}s) =====")
            print(profile_text)
            print("=" * 76 + "\n")

            head_line = f"compare mode: {mode}"
            if mode == "gvf" and self.gvf is not None:
                head_line += (f" | variant {self.gvf.variant} | "
                              f"threshold {self.gvf.threshold:.4f} | "
                              f"recall {self.gvf_recall}")
            elif mode == "convnext":
                head_line += f" | threshold {A.PAIRNET_THRESHOLD:.2f}"

            (GVF_RESULTS_DIR / f"result_{timestamp}.txt").write_text(
                "\n\n".join(
                    [f"timestamp: {timestamp}",
                     head_line,
                     f"golden: {self.golden_path}",
                     f"sample: {sample_path}",
                     f"detections: {n_dets} | accepted: {n_accept}"
                     + (f" | rules would have rejected: {n_rule_reject}"
                        if mode == "gvf" else ""),
                     f"elapsed: {elapsed:.2f}s",
                     f"debug plots (rendered on demand): "
                     f"{[str(j.out_path) for j in debug_jobs]}"] + lines
                    + ["TIMING BREAKDOWN\n" + profile_text]),
                encoding="utf-8")

            overall_ok = (not any_reject) and n_accept > 0
            summary = "\n\n".join(lines) + (
                f"\n\ndetections: {n_dets}  accepted: {n_accept}"
                + (f"\nrules would have rejected: {n_rule_reject}"
                   if mode == "gvf" else "")
                + f"\nmode: {mode}   time: {elapsed:.2f}s"
                f"\nsaved: {result_path.name}"
                f"\ndebug plots: {len(debug_jobs)} (press DEBUG PLOTS)"
                + "\n\n" + "\n".join(A.PROF.hotspots(elapsed, top=5)))

            head = (views[0]["out"].p_faulty, views[0]["out"].threshold) if views else (
                None if not lines else None)
            self._set_progress(100, "Inspection complete")
            self.root.after(0, lambda: self._show_result(
                annotated, overall_ok, summary, debug_jobs, views))
        except Exception as exc:                    # noqa: BLE001
            message = str(exc)
            self.root.after(0, lambda: self._fail(message))

    def _run_gvf(self, idx, candidate, report):
        """Gate 2 (forced if needed) -> PairNet -> the GVF model."""
        # app22 skips Gate 2 when Gate 1 rejects, but the model needs the
        # aligned candidate and the SSIM map on EVERY inspection, and the
        # training rows were built this way (gate2_forced). Without this the
        # model silently falls back to a resized raw crop and a zero anomaly
        # channel.
        g2, gate2_forced = report.gate2, False
        if g2 is None:
            with A.PROF.stage("gate2_forced"):
                try:
                    g2 = self.inspector.gate2.inspect(self.golden_img, candidate)
                    gate2_forced = True
                except Exception as exc:            # noqa: BLE001
                    print(f"  forced Gate 2 failed on #{idx}: {exc}")
                    g2 = None

        pn_score = None
        if self.pairnet is not None:
            with A.PROF.stage("pairnet_score"):
                try:
                    pn_score = self.pairnet.score_pair(self.pairnet_golden, candidate)
                except Exception as exc:            # noqa: BLE001
                    print(f"  pairnet scoring failed on #{idx}: {exc}")

        feats = features_from_report(report, g2, pairnet_p_faulty=pn_score)
        with A.PROF.stage("gvf_model"):
            out = self.gvf.predict_from_gate2(self.golden_img, g2, candidate, feats)
        return out, g2, gate2_forced, pn_score

    def _ssim_detail(self, idx, accepted, report):
        """app22's own per-detection detail block, unchanged."""
        tag = "ACCEPTED" if accepted else "REJECTED"
        g2 = report.gate2
        detail = [f"#{idx} {tag}  [{report.verdict}]"]
        if g2 is not None:
            if g2.ssim_score is not None:
                detail.append(f"    ssim {g2.ssim_score:.3f}")
            if g2.severity_frac is not None:
                detail.append(f"    sev  {g2.severity_frac:.4f} / "
                              f"{self.inspector.gate2.severity_frac_reject_threshold:.4f}")
            if g2.diff_severity_frac is not None:
                detail.append(f"    diff {g2.diff_severity_frac:.4f} / "
                              f"{self.inspector.gate2.diff_severity_frac_reject_threshold:.4f}")
            if (g2.peak_intensity is not None
                    and self.inspector.gate2.intensity_check_enabled):
                detail.append(f"    intensity {g2.peak_intensity:.4f} / "
                              f"{self.inspector.gate2.intensity_reject_threshold:.4f}")
            detail.append(f"    hotspots {len(g2.hotspots)}")
            for reason in (g2.reasons or [])[:3]:
                detail.append(f"    - {reason}")
        else:
            for reason in (report.gate1.reasons or [])[:3]:
                detail.append(f"    - {reason}")
        return detail

    def _gvf_detail(self, idx, accepted, out, g2, report, rule_pass, gate2_forced):
        tag = "ACCEPTED" if accepted else "REJECTED"
        detail = [f"#{idx} {tag}   P(faulty) {out.p_faulty:.4f} / {out.threshold:.4f}",
                  f"    rules said: {'PASS' if rule_pass else 'REJECT'}"
                  f"  [{report.verdict}]"]
        if rule_pass != accepted:
            detail.append("    -> MODEL OVERRODE THE RULES")
        if gate2_forced:
            detail.append("    gate 2 forced (gate 1 had rejected)")
        if not out.used_maps:
            detail.append("    !! no Gate 2 maps — degraded input")
        if out.missing_features:
            detail.append(f"    missing feats: {len(out.missing_features)}/"
                          f"{len(self.gvf.feats)}")
        if g2 is not None:
            detail.append(f"    ssim {_fmt(g2.ssim_score, '.3f')}"
                          f"  sev {_fmt(g2.severity_frac)}")
            if getattr(g2, "homography", None) is None:
                detail.append("    !! not registered — channels unreliable")
        return detail

    def _show_result(self, annotated, overall_ok, summary, debug_jobs, views):
        self.result_mode = True
        self.view_title.config(text="INSPECTION RESULT")
        self.preview_photo = self._show_image_fit(
            self.preview_label, annotated, PREVIEW_WIDTH, PREVIEW_HEIGHT)
        self.verdict_label.config(text="ACCEPTED" if overall_ok else "REJECTED",
                                  fg=OK_GREEN if overall_ok else RED)
        if views:
            head = views[0]["out"]
            self.prob_label.config(
                text=f"P(faulty) {head.p_faulty:.4f}   reject >= {head.threshold:.4f}",
                fg=FG)
            self._draw_prob_bar(head.p_faulty, head.threshold)
        self.result_text.config(text=summary)
        self.debug_jobs = debug_jobs or []
        self.debug_index = 0
        self.model_views = views or []
        self.model_index = 0
        self._set_busy(False, "Inspection complete — press CONTINUE for the next sample")

    # ---------------- CLASSIFY (unchanged pipeline) ----------------

    def _start_classifier_load(self):
        """Load the ONNX ResNet50 classifier off the Tk thread, so the first
        CLASSIFY press does not freeze the GUI."""
        self._set_busy(True, "Loading ONNX ResNet50 classifier…")
        self._set_progress(10)
        threading.Thread(target=self._classifier_load_worker, daemon=True).start()

    def _classifier_load_worker(self):
        try:
            info = self.classifier.load(
                status=lambda message: self._set_progress(50, message))
            self.classifier_ready = True
            self._set_progress(100, "Classifier ready — press CLASSIFY")
            self.root.after(0, lambda: self._classifier_loaded_ui(info))
        except Exception as exc:                    # noqa: BLE001
            self.classifier_ready = False
            message = f"Could not load the fault classifier.\n\n{exc}"
            self.root.after(0, lambda: self._fail(message))

    def _classifier_loaded_ui(self, info):
        self.classifier_info.config(
            text=(f"{info.get('source')}\n"
                  f"classes: {len(self.classifier.classes)}\n"
                  f"low-confidence cutoff: {A.CLASSIFIER_LOW_CONF:.2f}"))
        self._set_busy(False, "Classifier ready — press CLASSIFY")

    def on_classify(self):
        if self.busy:
            return
        if not self.classifier_ready:
            messagebox.showwarning("Classifier not ready",
                                   "The fault classifier is still loading.")
            return
        if self.latest_frame is None:
            messagebox.showerror("Camera Error", "Camera frame is not available.")
            return
        frame = self.latest_frame.copy()
        self.result_mode = False
        self._clear_result_panel()
        self._set_busy(True, "Classifying — running detector…")
        threading.Thread(target=self._classify_worker, args=(frame,), daemon=True).start()

    def _classify_worker(self, frame):
        """Detector -> ResNet50 on every label found. The golden reference,
        Gate 1, Gate 2 and the adaptive thresholds play no part here."""
        try:
            started = time.time()
            A.PROF.reset()
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

            self._set_progress(5, "Saving frame…")
            with A.PROF.stage("save_frame"):
                frame_path = A.CLASSIFY_DIR / f"classify_{timestamp}_frame.jpg"
                cv2.imwrite(str(frame_path), frame)

            self._set_progress(10, "Running detector on frame…")
            with A.PROF.stage("detect"):
                detections = A.detect(frame)
            if not detections:
                raise RuntimeError(
                    "No label detected in the frame. The classifier runs on detected "
                    "label crops, so reposition the label and try again.")

            annotated = frame.copy()
            lines, n_faulty, n_classified = [], 0, 0
            first_crop = None
            n_dets = len(detections)

            for idx, det in enumerate(detections, start=1):
                self._set_progress(10 + 85 * (idx - 1) / n_dets,
                                   f"Classifying detection {idx}/{n_dets}…")
                crop = A.crop_of(frame, det["box"])
                if crop.size == 0 or min(crop.shape[:2]) < A.MIN_CROP_DIM:
                    A.draw_verdict_box(annotated, det["box"], False, f"#{idx} TOO SMALL")
                    lines.append(f"#{idx} SKIPPED — crop too small to classify")
                    continue

                ranked = self.classifier.classify(crop, top_k=3)
                name, probability = ranked[0]
                is_ok = name == A.CLASSIFIER_OK_CLASS
                n_classified += 1
                n_faulty += int(not is_ok)
                if first_crop is None:
                    first_crop = crop

                cv2.imwrite(str(A.CLASSIFY_DIR /
                                f"classify_{timestamp}_det{idx:02d}_{A.slugify(name)}.jpg"),
                            crop)
                A.draw_verdict_box(annotated, det["box"], is_ok,
                                   f"#{idx} {name} {probability:.2f}")

                detail = [f"#{idx} {name}  ({probability * 100:.1f}%)"
                          + ("   [low confidence]"
                             if probability < A.CLASSIFIER_LOW_CONF else "")]
                detail.extend(f"    {other:<16}{other_p * 100:5.1f}%"
                              for other, other_p in ranked[1:])
                detail.append(f"    detector {det['class_name']} {det['confidence']:.2f}")
                lines.append("\n".join(detail))
                print("\n".join(detail))

            with A.PROF.stage("save_result_image"):
                result_path = A.CLASSIFY_DIR / f"classify_{timestamp}.jpg"
                cv2.imwrite(str(result_path), annotated)

            elapsed = time.time() - started
            profile_text = A.PROF.report(elapsed)
            print(f"\n===== TIMING  classify {timestamp}  "
                  f"({n_dets} detection(s), {elapsed:.2f}s) =====")
            print(profile_text)
            print("=" * 76 + "\n")

            (A.CLASSIFY_DIR / f"classify_{timestamp}.txt").write_text(
                "\n\n".join(
                    [f"timestamp: {timestamp}",
                     f"frame: {frame_path}",
                     f"classifier: {self.classifier.info.get('source')}",
                     f"detections: {n_dets} | classified: {n_classified} | "
                     f"faulty: {n_faulty}",
                     f"elapsed: {elapsed:.2f}s"] + lines
                    + ["TIMING BREAKDOWN\n" + profile_text]),
                encoding="utf-8")

            overall_ok = n_classified > 0 and n_faulty == 0
            summary = "\n\n".join(lines) + (
                f"\n\ndetections: {n_dets}  classified: {n_classified}  "
                f"faulty: {n_faulty}"
                f"\ntime: {elapsed:.2f}s\nsaved: {result_path.name}"
                + "\n\n" + "\n".join(A.PROF.hotspots(elapsed, top=5)))
            self._set_progress(100, "Classification complete")
            self.root.after(0, lambda: self._show_classification(
                annotated, overall_ok, summary, first_crop))
        except Exception as exc:                    # noqa: BLE001
            message = str(exc)
            self.root.after(0, lambda: self._fail(message))

    def _show_classification(self, annotated, overall_ok, summary, crop=None):
        self.result_mode = True
        self.view_title.config(text="CLASSIFICATION RESULT")
        self.preview_photo = self._show_image_fit(
            self.preview_label, annotated, PREVIEW_WIDTH, PREVIEW_HEIGHT)
        self.verdict_label.config(text="NO FAULT" if overall_ok else "FAULT",
                                  fg=OK_GREEN if overall_ok else RED)
        self.result_text.config(text=summary)
        if crop is not None:
            self.classify_thumb_photo = self._show_image_fit(
                self.classify_thumb_label, crop, THUMB_WIDTH, THUMB_HEIGHT)
        self._set_busy(False, "Classification complete — press CONTINUE for the next")

    # ---------------- MODEL VIEW (gvf only) ----------------

    def on_model_view(self):
        """Show what the model was actually given, and what it produced.

        This is the check the score itself cannot give you. Gate 2 still runs
        first and still produces the alignment and the anomaly map, so a bad
        registration feeds the model bad channels and it answers confidently
        anyway. If the ALIGNED panel does not look like the GOLDEN panel, the
        number next to it is not trustworthy.
        """
        if not self.model_views:
            messagebox.showinfo(
                "No model view",
                "MODEL VIEW shows the GVF model's input channels and defect map.\n\n"
                "Capture a sample with compare mode 'gvf' first.")
            return
        if self.model_win is None or not self.model_win.winfo_exists():
            self._build_model_window()
        self.model_win.deiconify()
        self.model_win.lift()
        self._render_model_view()

    def _build_model_window(self):
        win = tk.Toplevel(self.root)
        self.model_win = win
        win.title("GVF model view — input channels and defect map")
        win.configure(bg=BG)
        screen_w, screen_h = win.winfo_screenwidth(), win.winfo_screenheight()
        win.geometry(f"{min(1280, screen_w - 60)}x{min(760, screen_h - 80)}")
        win.protocol("WM_DELETE_WINDOW", win.withdraw)

        self.model_counter_label = tk.Label(win, text="",
                                            font=("DejaVu Sans", 12, "bold"),
                                            fg=FG, bg=BG)
        self.model_counter_label.pack(pady=(12, 6))

        holder = tk.Frame(win, bg="black")
        holder.pack(fill=tk.BOTH, expand=True, padx=14)
        self.model_image_label = tk.Label(holder, bg="black")
        self.model_image_label.pack(fill=tk.BOTH, expand=True)

        self.model_detail_label = tk.Label(win, text="", font=("DejaVu Sans Mono", 9),
                                           fg=MUTED, bg=BG, justify=tk.LEFT, anchor="w")
        self.model_detail_label.pack(fill=tk.X, padx=14, pady=(8, 4))

        nav = tk.Frame(win, bg=BG)
        nav.pack(pady=(4, 14))

        def mk(text, cmd):
            return tk.Button(nav, text=text, font=("DejaVu Sans", 12, "bold"),
                             width=12, height=1, bg=PURPLE, fg="white",
                             activebackground=PURPLE_ACTIVE, activeforeground="white",
                             relief=tk.FLAT, command=cmd)

        mk("< PREV", self._model_prev).pack(side=tk.LEFT, padx=6)
        mk("NEXT >", self._model_next).pack(side=tk.LEFT, padx=6)
        mk("CLOSE", win.withdraw).pack(side=tk.LEFT, padx=6)

    def _model_prev(self):
        if self.model_views:
            self.model_index = (self.model_index - 1) % len(self.model_views)
            self._render_model_view()

    def _model_next(self):
        if self.model_views:
            self.model_index = (self.model_index + 1) % len(self.model_views)
            self._render_model_view()

    def _render_model_view(self):
        if not self.model_views:
            return
        self.model_index = max(0, min(self.model_index, len(self.model_views) - 1))
        view = self.model_views[self.model_index]
        panel = self._build_channel_panel(view)
        self.model_counter_label.config(
            text=f"{view['name']}   ({self.model_index + 1} of {len(self.model_views)})")
        self.model_photo = self._show_image_fit(self.model_image_label, panel, 1240, 430)

        out, g2 = view["out"], view["g2"]
        missing = ", ".join(out.missing_features) if out.missing_features else "none"
        warn = []
        if not out.used_maps:
            warn.append("NO GATE-2 MAPS (model saw a resized raw crop + zero anomaly)")
        if g2 is not None and getattr(g2, "homography", None) is None:
            warn.append("NOT REGISTERED (alignment fell back — channels unreliable)")
        if view["gate2_forced"]:
            warn.append("gate 2 forced (gate 1 rejected)")
        if view["pn_score"] is None:
            warn.append("pairnet_p_faulty missing (feature 15/15)")
        self.model_detail_label.config(
            text=(f"model   {out.verdict}   P(faulty) {out.p_faulty:.4f}   "
                  f"reject >= {out.threshold:.4f}   variant {out.variant}\n"
                  f"rules   {'PASS' if view['rule_pass'] else 'REJECT'}   "
                  f"[{view['report'].verdict}]   "
                  f"pairnet {_fmt(view['pn_score'], '.4f')}\n"
                  f"missing tabular features: {missing}\n"
                  + ("! " + "   ! ".join(warn) if warn else "")),
            fg=GOLD if warn else MUTED)

    def _defect_map_on_canvas(self, out, canvas_hw):
        """Put the model's 16x40 defect map back on the golden's canvas.

        GvfResult.heatmap() is a plain resize, which is only correct when the
        label is already landscape and exactly fills the model's 256x640 input.
        Neither holds here: _preprocess_image rotates a PORTRAIT stack 90° and
        then letterboxes it with centred zero padding, so the raw map is
        transposed and surrounded by padding that belongs to no pixel. Overlaid
        naively, the hot region lands in the wrong place — which would quietly
        mislead the one view that exists to be believed. So invert the two
        steps in reverse order: un-pad, un-resize, un-rotate.
        """
        H, W = self.gvf.H, self.gvf.W
        h0, w0 = canvas_hw
        rotated = h0 > w0                    # matches _preprocess_image's test
        sh, sw = (w0, h0) if rotated else (h0, w0)

        scale = min(W / sw, H / sh)          # the same resize_pad arithmetic
        nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
        y0, x0 = (H - nh) // 2, (W - nw) // 2

        full = cv2.resize(np.asarray(out.defect_map, np.float32), (W, H),
                          interpolation=cv2.INTER_LINEAR)
        inside = full[y0:y0 + nh, x0:x0 + nw]            # drop the padding
        back = cv2.resize(inside, (sw, sh), interpolation=cv2.INTER_LINEAR)
        if rotated:
            back = np.rot90(back, k=-1)                  # undo the rot90
        return np.ascontiguousarray(back, np.float32)

    def _build_channel_panel(self, view):
        """One strip: the model's three input channels, then its defect map.

        Built with cv2 rather than matplotlib — a figure render costs seconds on
        the Pi, and this has to be quick enough to flick through detections.
        """
        out, g2 = view["out"], view["g2"]
        golden = view["golden"]
        gh, gw = golden.shape[:2]

        aligned = getattr(g2, "aligned_candidate", None) if g2 is not None else None
        if aligned is None:
            aligned = view["candidate"]
        # Everything is shown on the GOLDEN's canvas because that is the canvas
        # _stack built the model's input on.
        if aligned.shape[:2] != (gh, gw):
            aligned = cv2.resize(aligned, (gw, gh), interpolation=cv2.INTER_AREA)
        smap = getattr(g2, "ssim_map", None) if g2 is not None else None
        if smap is not None:
            anomaly = ((1.0 - np.asarray(smap, np.float32)) * 255.0).clip(0, 255) \
                .astype(np.uint8)
            if anomaly.shape[:2] != (gh, gw):
                anomaly = cv2.resize(anomaly, (gw, gh))
            anomaly = cv2.applyColorMap(anomaly, cv2.COLORMAP_INFERNO)
        else:
            anomaly = np.zeros((gh, gw, 3), np.uint8)

        # The model's own defect map, mapped back onto the golden canvas.
        heat = self._defect_map_on_canvas(out, (gh, gw))
        heat_bgr = cv2.applyColorMap((np.clip(heat, 0.0, 1.0) * 255).astype(np.uint8),
                                     cv2.COLORMAP_JET)
        base = aligned if aligned.ndim == 3 else cv2.cvtColor(aligned, cv2.COLOR_GRAY2BGR)
        overlay = cv2.addWeighted(base, 0.55, heat_bgr, 0.45, 0.0)

        panels = [("GOLDEN (ch 2)", golden),
                  ("ALIGNED CANDIDATE (ch 1)", aligned),
                  ("SSIM ANOMALY (ch 3)", anomaly),
                  (f"DEFECT MAP  P={out.p_faulty:.3f}", overlay)]

        height, tiles = 320, []
        for title, img in panels:
            if img is None:
                img = np.zeros((height, height, 3), np.uint8)
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            h, w = img.shape[:2]
            tile = cv2.resize(img, (max(1, int(w * height / h)), height),
                              interpolation=cv2.INTER_AREA)
            labelled = np.full((height + 28, tile.shape[1], 3), 24, np.uint8)
            labelled[28:] = tile
            cv2.putText(labelled, title, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (235, 240, 245), 1, cv2.LINE_AA)
            tiles.append(labelled)

        gap = np.full((height + 28, 10, 3), 24, np.uint8)
        strip = tiles[0]
        for tile in tiles[1:]:
            strip = np.hstack([strip, gap, tile])
        return strip

    # ---------------- DEBUG PLOTS (unchanged from app22) ----------------

    def on_view_debug(self):
        if not self.debug_jobs:
            messagebox.showinfo("No Debug Plots",
                                "Capture a sample first to generate debug plots.")
            return
        if self.debug_win is None or not self.debug_win.winfo_exists():
            self._build_debug_window()
        self.debug_win.deiconify()
        self.debug_win.lift()
        self._render_debug_image()

    def _build_debug_window(self):
        win = tk.Toplevel(self.root)
        win.title("Debug Plots — Gate 1 / Gate 2 diagnostics")
        win.configure(bg=BG)
        win.protocol("WM_DELETE_WINDOW", win.withdraw)

        self.debug_counter_label = tk.Label(win, text="",
                                            font=("DejaVu Sans", 11, "bold"),
                                            fg=FG, bg=BG)
        self.debug_counter_label.pack(pady=(10, 4))

        holder = tk.Frame(win, bg="black")
        holder.pack(padx=12, pady=6)
        self.debug_image_label = tk.Label(holder, bg="black")
        self.debug_image_label.pack()

        nav = tk.Frame(win, bg=BG)
        nav.pack(pady=(4, 14))

        def mk(text, cmd):
            return tk.Button(nav, text=text, font=("DejaVu Sans", 12, "bold"),
                             width=10, height=1, bg=BLUE, fg="white",
                             activebackground="#005fa3", activeforeground="white",
                             relief=tk.FLAT, command=cmd)

        # Held so a render in flight can grey them out — PREV/NEXT during a draw
        # would queue a second multi-second figure behind the first.
        self.debug_nav_buttons = []
        for col, (text, cmd) in enumerate((("< PREV", self._debug_prev),
                                           ("NEXT >", self._debug_next),
                                           ("SAVE", self._debug_save))):
            btn = mk(text, cmd)
            btn.grid(row=0, column=col, padx=6)
            self.debug_nav_buttons.append(btn)
        mk("CLOSE", win.withdraw).grid(row=0, column=3, padx=6)
        self.debug_win = win

    def _render_debug_image(self):
        """Show the current detection's plot, drawing it first if needed. The
        draw is seconds long, so it runs on a worker thread — inline would
        freeze the GUI and the camera preview for the duration."""
        if not self.debug_jobs or self.debug_rendering:
            return
        self.debug_index = max(0, min(self.debug_index, len(self.debug_jobs) - 1))
        job = self.debug_jobs[self.debug_index]
        if job.rendered and job.out_path.exists():
            self._display_debug_png(job)
            return

        self.debug_rendering = True
        self._set_debug_nav_state(tk.DISABLED)
        self.debug_counter_label.config(
            text=f"Detection {self.debug_index + 1} / {len(self.debug_jobs)}"
                 f"   —   rendering diagnostic plot…")
        index = self.debug_index

        def worker():
            error = None
            try:
                job.render()
            except Exception as exc:                # noqa: BLE001
                error = str(exc)
            self.root.after(0, lambda: self._debug_render_done(index, error))

        threading.Thread(target=worker, daemon=True).start()

    def _debug_render_done(self, index, error):
        self.debug_rendering = False
        self._set_debug_nav_state(tk.NORMAL)
        if self.debug_win is None or not self.debug_win.winfo_exists():
            return
        if error:
            self.debug_counter_label.config(text=f"Could not render debug plot: {error}")
            return
        # CONTINUE may have dropped the jobs while the draw was running.
        if not self.debug_jobs or index >= len(self.debug_jobs):
            return
        if index != self.debug_index:               # operator moved on mid-draw
            self._render_debug_image()
            return
        self._display_debug_png(self.debug_jobs[index])

    def _release_debug_jobs(self):
        """Drop the parked crops/masks/maps once the result is dismissed.

        Each job holds roughly 1.2MB of arrays, so a dense frame parks 10-20MB.
        Any plot actually opened is already a PNG under results/debug_plots.
        """
        if not self.debug_jobs:
            return
        self.debug_jobs = []
        self.debug_index = 0
        self.debug_photo = None
        if self.debug_win is not None and self.debug_win.winfo_exists():
            self.debug_win.withdraw()
            self.debug_image_label.configure(image="")
            self.debug_counter_label.config(text="")

    def _set_debug_nav_state(self, state):
        for btn in getattr(self, "debug_nav_buttons", []):
            try:
                btn.config(state=state)
            except Exception:                       # noqa: BLE001
                pass

    def _display_debug_png(self, job):
        try:
            img = Image.open(job.out_path)
        except Exception as exc:                    # noqa: BLE001
            self.debug_counter_label.config(text=f"Could not load debug plot: {exc}")
            return
        scale = min(1300 / img.width, 820 / img.height, 1.0)
        if scale < 1.0:
            img = img.resize((int(img.width * scale), int(img.height * scale)),
                             Image.LANCZOS)
        self.debug_photo = ImageTk.PhotoImage(img)
        self.debug_image_label.configure(image=self.debug_photo)
        self.debug_counter_label.config(
            text=f"Detection {self.debug_index + 1} / {len(self.debug_jobs)}"
                 f"   —   {job.out_path.name}")

    def _debug_prev(self):
        if not self.debug_jobs or self.debug_rendering:
            return
        self.debug_index = (self.debug_index - 1) % len(self.debug_jobs)
        self._render_debug_image()

    def _debug_next(self):
        if not self.debug_jobs or self.debug_rendering:
            return
        self.debug_index = (self.debug_index + 1) % len(self.debug_jobs)
        self._render_debug_image()

    def _debug_save(self):
        if not self.debug_jobs or self.debug_rendering:
            return
        job = self.debug_jobs[self.debug_index]
        if not (job.rendered and job.out_path.exists()):
            messagebox.showinfo("Not rendered yet",
                                "This plot is still being drawn — try again in a moment.",
                                parent=self.debug_win)
            return
        dest = filedialog.asksaveasfilename(
            parent=self.debug_win, title="Save debug plot",
            initialfile=job.out_path.name, defaultextension=".png",
            filetypes=[("PNG image", "*.png"), ("All files", "*.*")])
        if not dest:
            return
        try:
            shutil.copy(job.out_path, dest)
        except Exception as exc:                    # noqa: BLE001
            messagebox.showerror("Save Failed", str(exc), parent=self.debug_win)
            return
        messagebox.showinfo("Saved", f"Debug plot saved to:\n{dest}",
                            parent=self.debug_win)

    # ---------------- SETTINGS ----------------

    def on_open_settings(self):
        if self.settings_win is not None and self.settings_win.winfo_exists():
            self.settings_win.deiconify()
            self.settings_win.lift()
            return
        self._build_settings_window()

    def _build_settings_window(self):
        win = tk.Toplevel(self.root)
        win.title("Settings")
        win.configure(bg=BG)
        win.geometry("940x740")
        win.protocol("WM_DELETE_WINDOW", win.withdraw)
        self.settings_win = win

        style = ttk.Style(win)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Settings.TNotebook", background=BG, borderwidth=0)
        style.configure("Settings.TNotebook.Tab", background=PANEL, foreground=FG,
                        padding=(14, 8))
        style.map("Settings.TNotebook.Tab", background=[("selected", BLUE)])

        notebook = ttk.Notebook(win, style="Settings.TNotebook")
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        thresholds_tab = tk.Frame(notebook, bg=BG)
        cropper_tab = tk.Frame(notebook, bg=BG)
        compare_tab = tk.Frame(notebook, bg=BG)
        preview_tab = tk.Frame(notebook, bg=BG)
        notebook.add(thresholds_tab, text="Thresholds")
        notebook.add(cropper_tab, text="Cropper")
        notebook.add(compare_tab, text="Compare")
        notebook.add(preview_tab, text="Image Preview")

        self._build_thresholds_tab(thresholds_tab)
        self._build_cropper_tab(cropper_tab)
        self._build_compare_tab(compare_tab)
        self._build_preview_tab(preview_tab)

    # -- Thresholds tab ----------------------------------------------------

    def _build_thresholds_tab(self, parent):
        bottom = tk.Frame(parent, bg=BG)
        bottom.pack(side=tk.BOTTOM, fill=tk.X, pady=8)
        # Say up front where these values came from: once settings persist, a
        # threshold showing a non-default number is no longer evidence that
        # somebody changed it in THIS session.
        rep = A.SETTINGS_LOAD_REPORT
        if rep.get("loaded"):
            origin = (f"Restored {rep['loaded']} saved value(s) from "
                      f"{A.SETTINGS_FILE.name}. Apply writes them back.")
        elif rep.get("existed"):
            origin = (f"{A.SETTINGS_FILE.name} had nothing usable — "
                      f"showing built-in defaults.")
        else:
            origin = f"Built-in defaults — Apply saves to {A.SETTINGS_FILE.name}."
        self.settings_status_label = tk.Label(bottom, text=origin,
                                              font=("DejaVu Sans", 9), fg=MUTED, bg=BG)
        self.settings_status_label.pack(side=tk.LEFT, padx=12)

        def mk(text, cmd, color=BLUE, active="#005fa3"):
            return tk.Button(bottom, text=text, font=("DejaVu Sans", 11, "bold"),
                             bg=color, fg="white", activebackground=active,
                             activeforeground="white", relief=tk.FLAT, command=cmd)

        mk("Apply", self._apply_threshold_settings).pack(side=tk.RIGHT, padx=6)
        mk("Reset to Defaults", self._reset_threshold_settings,
           color=GREY, active="#3c4147").pack(side=tk.RIGHT, padx=6)

        canvas = tk.Canvas(parent, bg=BG, highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=canvas.yview)
        inner = tk.Frame(canvas, bg=BG)
        inner.bind("<Configure>",
                   lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas_window = canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.bind("<Configure>",
                    lambda e: canvas.itemconfig(canvas_window, width=e.width))
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        def _wheel(event):
            delta = event.delta if event.delta else (-120 if event.num == 4 else 120)
            canvas.yview_scroll(int(-1 * delta / 120), "units")
        canvas.bind("<MouseWheel>", _wheel)
        canvas.bind("<Button-4>", _wheel)
        canvas.bind("<Button-5>", _wheel)

        self.settings_vars = {}
        current_group = None
        for spec in A.SETTING_SPECS:
            if spec.group != current_group:
                current_group = spec.group
                tk.Label(inner, text=current_group, font=("DejaVu Sans", 13, "bold"),
                         fg=GOLD, bg=BG, anchor="w").pack(fill=tk.X, padx=6, pady=(16, 4))

            row = tk.Frame(inner, bg=PANEL, highlightthickness=1,
                           highlightbackground="#33383f")
            row.pack(fill=tk.X, padx=6, pady=3)

            text_col = tk.Frame(row, bg=PANEL)
            text_col.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10, pady=6)
            tk.Label(text_col, text=spec.label, font=("DejaVu Sans", 11, "bold"),
                     fg=FG, bg=PANEL, anchor="w").pack(fill=tk.X)
            tk.Label(text_col, text=spec.description, font=("DejaVu Sans", 9),
                     fg=MUTED, bg=PANEL, anchor="w", justify=tk.LEFT,
                     wraplength=560).pack(fill=tk.X)

            # Read from the app22 module, which is where the pipeline reads them.
            current_value = getattr(A, spec.key, spec.default)
            if spec.kind == "bool":
                # An explicit ENABLED/DISABLED text toggle rather than a
                # Checkbutton: the theme's tick mark is too faint against this
                # dark background to notice at a glance.
                var = tk.BooleanVar(value=bool(current_value))
                widget = tk.Button(row, font=("DejaVu Sans", 10, "bold"), width=9,
                                   relief=tk.FLAT, highlightthickness=0)

                def _refresh_toggle(v=var, b=widget):
                    if v.get():
                        b.config(text="ENABLED", bg=GREEN, fg="white",
                                 activebackground=GREEN, activeforeground="white")
                    else:
                        b.config(text="DISABLED", bg=GREY, fg="white",
                                 activebackground=GREY, activeforeground="white")

                widget.config(command=lambda v=var: v.set(not v.get()))
                var.trace_add("write", lambda *_a, f=_refresh_toggle: f())
                _refresh_toggle()
            else:
                var = tk.StringVar(value=str(current_value))
                widget = tk.Entry(row, textvariable=var, width=10, bg=BG, fg=FG,
                                  insertbackground=FG, relief=tk.FLAT, justify=tk.RIGHT)
            widget.pack(side=tk.RIGHT, padx=14)
            self.settings_vars[spec.key] = (var, spec)

    def _parse_setting(self, spec, raw):
        if spec.kind == "bool":
            return bool(raw)
        if spec.kind == "int":
            return int(round(float(raw)))
        return float(raw)

    def _apply_threshold_settings(self):
        parsed = {}
        for key, (var, spec) in self.settings_vars.items():
            try:
                parsed[key] = self._parse_setting(spec, var.get())
            except (TypeError, ValueError):
                messagebox.showerror(
                    "Invalid value",
                    f"'{spec.label}' needs a {spec.kind} value; got {var.get()!r}.",
                    parent=self.settings_win)
                return
        # Written onto the app22 module, not this one: current_gate1_kwargs() /
        # current_gate2_kwargs() read them from there.
        for key, value in parsed.items():
            setattr(A, key, value)

        # PRE_SSIM_BLUR_KERNEL has a second control (the Image Preview slider) —
        # keep it in sync if that tab is already built.
        if "PRE_SSIM_BLUR_KERNEL" in parsed and self.preview_blur_var is not None:
            self.preview_blur_var.set(parsed["PRE_SSIM_BLUR_KERNEL"])

        rebuilt = ""
        if self.golden_img is not None:
            # Rebuild, not recalibrate: build_inspector() re-reads every global
            # through current_gate1/2_kwargs(), so the new settings apply to the
            # NEXT capture without waiting through 16 synthetic probes again.
            self.inspector, self.target_size = A.build_inspector(self.golden_img)
            rebuilt = " — inspector rebuilt from the current golden"
        saved = A.save_settings("thresholds tab (app_gvf)")
        self.settings_status_label.config(
            text=f"Applied.{rebuilt}"
                 + (" Saved — these values will be used again next launch."
                    if saved else
                    f" WARNING: could not write {A.SETTINGS_FILE.name}."))

    def _reset_threshold_settings(self):
        for key, (var, spec) in self.settings_vars.items():
            default = A.SETTING_DEFAULTS[key]
            var.set(bool(default) if spec.kind == "bool" else str(default))
        self.settings_status_label.config(
            text="Reset in the form — press Apply to use these values.")

    # -- Cropper tab -------------------------------------------------------

    def _build_cropper_tab(self, parent):
        tk.Label(parent, text="Which detector finds/crops labels in each frame",
                 font=("DejaVu Sans", 13, "bold"), fg=GOLD, bg=BG, anchor="w"
                 ).pack(fill=tk.X, padx=16, pady=(20, 10))

        self.cropper_var = tk.StringVar(value=A.CROPPER_MODE)
        options = [
            ("onnx", "ONNX (best.onnx — trained YOLO model)",
             "The trained detector: fast, and knows the difference between "
             "'label' and 'not_label', but only as good as its training data."),
            ("classical", "Classical (detect_labels.py — cv2-only, no training)",
             "A programmatic, recall-first detector: finds each label as a rotated "
             "rectangle from colour/texture/edge cues alone. No GPU or training "
             "data needed; can be less precise on cluttered backgrounds."),
        ]
        self._radio_options(parent, options, self.cropper_var)

        self.cropper_status_label = tk.Label(parent, text="", font=("DejaVu Sans", 9),
                                             fg=MUTED, bg=BG)
        self.cropper_status_label.pack(pady=(6, 0))
        tk.Button(parent, text="Apply", font=("DejaVu Sans", 11, "bold"), bg=BLUE,
                  fg="white", activebackground="#005fa3", activeforeground="white",
                  relief=tk.FLAT, command=self._apply_cropper_setting).pack(pady=14)

    def _radio_options(self, parent, options, variable, enabled=None):
        """One bordered card per choice: bold title + wrapped description."""
        for value, title, desc in options:
            row = tk.Frame(parent, bg=PANEL, highlightthickness=1,
                           highlightbackground="#33383f")
            row.pack(fill=tk.X, padx=16, pady=6)
            tk.Radiobutton(
                row, text=title, variable=variable, value=value,
                font=("DejaVu Sans", 11, "bold"), fg=FG, bg=PANEL, selectcolor=BG,
                activebackground=PANEL, activeforeground=FG, highlightthickness=0,
                anchor="w",
                state=(tk.NORMAL if (enabled is None or enabled(value)) else tk.DISABLED),
            ).pack(fill=tk.X, padx=10, pady=(8, 0))
            tk.Label(row, text=desc, font=("DejaVu Sans", 9), fg=MUTED, bg=PANEL,
                     anchor="w", justify=tk.LEFT, wraplength=800).pack(
                fill=tk.X, padx=32, pady=(0, 8))

    def _apply_cropper_setting(self):
        A.CROPPER_MODE = self.cropper_var.get()
        saved = A.save_settings("cropper tab (app_gvf)")
        self.cropper_status_label.config(
            text=f"Applied — the next CAPTURE GOLDEN / CAPTURE SAMPLE / CLASSIFY "
                 f"will use the {A.CROPPER_MODE} cropper."
                 + (" Saved for next launch." if saved
                    else f" WARNING: could not write {A.SETTINGS_FILE.name}."))

    # -- Compare tab (SSIM vs ConvNeXt PairNet vs GVF) ---------------------

    def _build_compare_tab(self, parent):
        tk.Label(parent, text="How each detected label is judged against the golden",
                 font=("DejaVu Sans", 13, "bold"), fg=GOLD, bg=BG, anchor="w"
                 ).pack(fill=tk.X, padx=16, pady=(20, 10))

        pn_ok = self.pairnet is not None
        gvf_ok = bool(self.usable)
        self.compare_var = tk.StringVar(value=self.compare_mode)

        options = [
            ("ssim", "SSIM + ORB  (classic programmatic two-gate pipeline)",
             "The original detector: registers the candidate onto the golden with "
             "ORB, then compares with SSIM + hot-spot analysis. Fast, no extra "
             "model files. This is the pipeline that rejects ~75% of good labels."),
            ("convnext", "ConvNeXt PairNet  (trained siamese golden-vs-candidate)"
             + ("" if pn_ok else "  —  MODELS NOT FOUND"),
             "The trained cross-attention model, run via ONNX. Reads fine "
             "print/text changes the SSIM path can miss, and runs no gates at all. "
             "Needs pairnet_encoder.onnx + pairnet_head.onnx + pairnet_meta.json "
             "next to this app. Slower per label on the Pi (a backbone pass on each "
             "candidate; the golden is encoded once and cached)."
             + ("" if pn_ok else "  Currently unavailable — copy the models first.")),
            ("gvf", "GVF LabelMIL  (reference-aware deep model — NEW)"
             + ("" if gvf_ok else "  —  NO .onnx ON DISK"),
             "Runs Gate 1 and Gate 2 exactly as the SSIM path does, then hands what "
             "Gate 2 already computed — the aligned candidate, the SSIM anomaly map "
             "and 15 Gate-1/Gate-2 numbers — to a ConvNeXt-Tiny + MIL model that "
             "gives the verdict. Gate 2 is forced even when Gate 1 rejects, because "
             "the model needs the maps every time. The rule verdict is still shown "
             "beside the model's so you can see where they disagree."
             + ("" if gvf_ok else "  Download the .onnx from the Kaggle run output.")),
        ]
        self._radio_options(parent, options, self.compare_var,
                            enabled=lambda v: (v == "ssim"
                                               or (v == "convnext" and pn_ok)
                                               or (v == "gvf" and gvf_ok)))

        # -- ConvNeXt threshold --
        thr_row = tk.Frame(parent, bg=BG)
        thr_row.pack(fill=tk.X, padx=16, pady=(10, 2))
        tk.Label(thr_row, text="ConvNeXt fault threshold  P(faulty) ≥",
                 font=("DejaVu Sans", 10), fg=FG, bg=BG).pack(side=tk.LEFT)
        self.compare_thr_var = tk.StringVar(value=f"{A.PAIRNET_THRESHOLD:.2f}")
        tk.Entry(thr_row, textvariable=self.compare_thr_var, width=6, bg=PANEL, fg=FG,
                 insertbackground=FG, relief=tk.FLAT,
                 font=("DejaVu Sans", 10)).pack(side=tk.LEFT, padx=8)
        tk.Label(thr_row, text="→ REJECT (0.5 = calibrated default; lower = stricter)",
                 font=("DejaVu Sans", 9), fg=MUTED, bg=BG).pack(side=tk.LEFT)

        # -- GVF variant + operating point --
        gvf_row = tk.Frame(parent, bg=PANEL, highlightthickness=1,
                           highlightbackground="#33383f")
        gvf_row.pack(fill=tk.X, padx=16, pady=(10, 2))
        tk.Label(gvf_row, text="GVF model variant", font=("DejaVu Sans", 11, "bold"),
                 fg=FG, bg=PANEL, anchor="w").pack(fill=tk.X, padx=10, pady=(8, 2))

        self.gvf_variant_var = tk.StringVar(value=self.gvf_variant)
        for name, spec in self.manifest["variants"].items():
            present = self.available.get(name, False)
            text = (f"{name}  —  bal.acc {spec['bal_acc']}   AUROC {spec['auroc']}   "
                    f"reject at P>={spec['default_threshold']}")
            if not present:
                text += "   (onnx not on disk)"
            tk.Radiobutton(
                gvf_row, text=text, variable=self.gvf_variant_var, value=name,
                font=("DejaVu Sans", 10), fg=FG, bg=PANEL, selectcolor=BG,
                activebackground=PANEL, activeforeground=FG, highlightthickness=0,
                anchor="w", state=(tk.NORMAL if present else tk.DISABLED),
            ).pack(fill=tk.X, padx=24)
            tk.Label(gvf_row, text=f"use when: {spec['use_when']}",
                     font=("DejaVu Sans", 9), fg=MUTED, bg=PANEL, anchor="w",
                     justify=tk.LEFT, wraplength=760).pack(fill=tk.X, padx=48,
                                                           pady=(0, 6))

        recall_row = tk.Frame(gvf_row, bg=PANEL)
        recall_row.pack(fill=tk.X, padx=24, pady=(2, 0))
        tk.Label(recall_row, text="operating point (target faulty-recall):",
                 font=("DejaVu Sans", 10), fg=FG, bg=PANEL).pack(side=tk.LEFT)
        self.gvf_recall_var = tk.StringVar(value=self.gvf_recall)
        ttk.Combobox(recall_row, textvariable=self.gvf_recall_var, width=9,
                     state="readonly", values=list(RECALL_CHOICES)
                     ).pack(side=tk.LEFT, padx=8)
        # On its own line, not beside the combobox: packed side-by-side this
        # text overflows the card and runs over the panel edge.
        tk.Label(gvf_row,
                 text="'default' = the variant's 0.99-recall point. Higher recall "
                      "= lower threshold = fewer faulty labels missed, more good "
                      "ones rejected.",
                 font=("DejaVu Sans", 9), fg=MUTED, bg=PANEL, anchor="w",
                 justify=tk.LEFT, wraplength=800).pack(fill=tk.X, padx=24,
                                                       pady=(2, 10))

        self.compare_status_label = tk.Label(parent, text="", font=("DejaVu Sans", 9),
                                             fg=MUTED, bg=BG, wraplength=860,
                                             justify=tk.LEFT)
        self.compare_status_label.pack(pady=(8, 0))
        tk.Button(parent, text="Apply", font=("DejaVu Sans", 11, "bold"), bg=BLUE,
                  fg="white", activebackground="#005fa3", activeforeground="white",
                  relief=tk.FLAT, command=self._apply_compare_setting).pack(pady=12)

    def _apply_compare_setting(self):
        want = self.compare_var.get()
        if want == "convnext" and self.pairnet is None:
            self.compare_status_label.config(
                text="ConvNeXt models not found — staying on SSIM. Copy "
                     "pairnet_encoder.onnx / pairnet_head.onnx / pairnet_meta.json "
                     "next to the app.")
            self.compare_var.set("ssim")
            want = "ssim"
        if want == "gvf" and not self.usable:
            self.compare_status_label.config(
                text="No GVF .onnx on disk — staying on SSIM. Download it from the "
                     "Kaggle run output and name it as gvf_models.json expects.")
            self.compare_var.set("ssim")
            want = "ssim"

        try:
            A.PAIRNET_THRESHOLD = max(0.0, min(1.0, float(self.compare_thr_var.get())))
        except ValueError:
            pass
        self.compare_thr_var.set(f"{A.PAIRNET_THRESHOLD:.2f}")

        variant_changed = (self.gvf_variant_var.get() != self.gvf_variant
                           or self.gvf_recall_var.get() != self.gvf_recall)
        self.gvf_variant = self.gvf_variant_var.get()
        self.gvf_recall = self.gvf_recall_var.get()
        self.compare_mode = want
        self.pairnet_golden = None    # re-encode the golden under the new backend

        # settings.json only permits ssim/convnext, so mirror a valid value there
        # and keep this app's real choice in gvf_app_settings.json. 'gvf' runs the
        # SSIM gates underneath, so 'ssim' is the honest mirror.
        A.COMPARE_MODE = "convnext" if want == "convnext" else "ssim"
        saved_pipeline = A.save_settings("compare tab (app_gvf)")
        saved_app = save_gvf_settings(self.compare_mode, self.gvf_variant,
                                      self.gvf_recall, "compare tab")

        if want == "gvf" and (variant_changed or not self.gvf_ready):
            self.gvf_ready = False
            self.gvf = None
            self._start_gvf_load()

        names = {"ssim": "SSIM + ORB", "convnext": "ConvNeXt PairNet",
                 "gvf": f"the GVF model ({self.gvf_variant}, recall {self.gvf_recall})"}
        self.compare_status_label.config(
            text=f"Applied — the next CAPTURE SAMPLE will judge labels with "
                 f"{names[want]}."
                 + (f" ConvNeXt threshold P(faulty)≥{A.PAIRNET_THRESHOLD:.2f}."
                    if want == "convnext" else "")
                 + ("" if (saved_pipeline and saved_app)
                    else " WARNING: a settings file could not be written."))
        self._refresh_compare_card()
        self._set_busy(self.busy, None)

    # -- Image Preview tab (blur / contrast / negative) --------------------

    def _build_preview_tab(self, parent):
        top = tk.Frame(parent, bg=BG)
        top.pack(fill=tk.X, padx=16, pady=(14, 6))
        tk.Label(top, text="Preview source: the captured golden if there is one, "
                           "otherwise the live camera frame.",
                 font=("DejaVu Sans", 9), fg=MUTED, bg=BG,
                 anchor="w").pack(side=tk.LEFT)
        tk.Button(top, text="Refresh source", font=("DejaVu Sans", 10, "bold"),
                  bg=GREY, fg="white", activebackground="#3c4147",
                  activeforeground="white", relief=tk.FLAT,
                  command=self._refresh_preview_source).pack(side=tk.RIGHT)

        images_row = tk.Frame(parent, bg=BG)
        images_row.pack(fill=tk.X, padx=16, pady=6)

        def _labeled_holder(parent_frame, title):
            box = tk.Frame(parent_frame, bg=BG)
            tk.Label(box, text=title, font=("DejaVu Sans", 10, "bold"),
                     fg=MUTED, bg=BG).pack()
            holder = tk.Frame(box, bg="black", width=340, height=340)
            holder.pack(pady=(4, 0))
            holder.pack_propagate(False)
            image_label = tk.Label(holder, bg="black", text="no image yet", fg=MUTED)
            image_label.pack(fill=tk.BOTH, expand=True)
            return box, image_label

        before_box, self.preview_before_label = _labeled_holder(images_row, "BEFORE")
        before_box.pack(side=tk.LEFT, expand=True)
        after_box, self.preview_after_label = _labeled_holder(images_row, "AFTER")
        after_box.pack(side=tk.LEFT, expand=True)

        controls = tk.Frame(parent, bg=BG)
        controls.pack(fill=tk.X, padx=16, pady=(10, 6))

        def _slider(label_text, var, frm, to, resolution, initial):
            row = tk.Frame(controls, bg=BG)
            row.pack(fill=tk.X, pady=4)
            tk.Label(row, text=label_text, font=("DejaVu Sans", 10), fg=FG, bg=BG,
                     width=22, anchor="w").pack(side=tk.LEFT)
            scale = tk.Scale(row, variable=var, from_=frm, to=to, resolution=resolution,
                             orient=tk.HORIZONTAL, bg=BG, fg=FG, troughcolor=PANEL,
                             highlightthickness=0, showvalue=True, length=420,
                             command=lambda _v: self._update_preview())
            scale.set(initial)
            scale.pack(side=tk.LEFT, padx=10)
            return scale

        blur_now = getattr(A, "PRE_SSIM_BLUR_KERNEL")
        self.preview_blur_var = tk.IntVar(value=blur_now)
        self.preview_contrast_var = tk.DoubleVar(value=1.0)
        self.preview_brightness_var = tk.DoubleVar(value=0.0)
        self.preview_negative_var = tk.BooleanVar(value=False)

        _slider("Blur (px, odd)", self.preview_blur_var, 1, 31, 2, blur_now)
        _slider("Contrast (x)", self.preview_contrast_var, 0.2, 3.0, 0.05, 1.0)
        _slider("Brightness (+/-)", self.preview_brightness_var, -100, 100, 1, 0.0)

        toggle_row = tk.Frame(controls, bg=BG)
        toggle_row.pack(fill=tk.X, pady=(6, 0))
        self.preview_negative_button = tk.Button(
            toggle_row, font=("DejaVu Sans", 10, "bold"), width=16, relief=tk.FLAT,
            command=self._toggle_negative)
        self.preview_negative_button.pack(side=tk.LEFT)
        self._refresh_negative_toggle()
        tk.Label(toggle_row, text="Preview-only — inverting does not change the pipeline.",
                 font=("DejaVu Sans", 9), fg=MUTED, bg=BG).pack(side=tk.LEFT, padx=12)

        self.preview_pipeline_status = tk.Label(parent, text="",
                                                font=("DejaVu Sans", 9), fg=MUTED, bg=BG,
                                                wraplength=860, justify=tk.LEFT)
        self.preview_pipeline_status.pack(fill=tk.X, padx=16, pady=(10, 4))
        tk.Button(parent, text="Apply blur to pipeline",
                  font=("DejaVu Sans", 11, "bold"), bg=BLUE, fg="white",
                  activebackground="#005fa3", activeforeground="white", relief=tk.FLAT,
                  command=self._apply_preview_blur).pack(pady=(0, 12))

        self._refresh_preview_source()
        self._refresh_pipeline_status()

    def _refresh_negative_toggle(self):
        on = self.preview_negative_var.get()
        self.preview_negative_button.config(
            text="NEGATIVE: ON" if on else "NEGATIVE: OFF",
            bg=GREEN if on else GREY, fg="white",
            activebackground=GREEN if on else GREY, activeforeground="white")

    def _toggle_negative(self):
        self.preview_negative_var.set(not self.preview_negative_var.get())
        self._refresh_negative_toggle()
        self._update_preview()

    def _refresh_pipeline_status(self):
        slider_k = int(self.preview_blur_var.get())
        if slider_k % 2 == 0:
            slider_k += 1
        live = getattr(A, "PRE_SSIM_BLUR_KERNEL")
        if slider_k == live:
            self.preview_pipeline_status.config(
                text=f"✓ APPLIED — the pipeline is using this blur value "
                     f"({live}px) right now.", fg=GREEN)
        else:
            self.preview_pipeline_status.config(
                text=(f"⚠ NOT APPLIED YET — the pipeline is still using {live}px. "
                      f"This slider shows {slider_k}px, which is preview-only until "
                      f"you press \"Apply blur to pipeline\" below."), fg=GOLD)

    def _refresh_preview_source(self):
        source = self.golden_img if self.golden_img is not None else self.latest_frame
        self.preview_source_bgr = None if source is None else source.copy()
        self._update_preview()

    def _update_preview(self, *_ignored):
        if self.preview_source_bgr is None:
            return
        src = self.preview_source_bgr
        img = src.copy()

        k = int(self.preview_blur_var.get())
        if k % 2 == 0:
            k += 1
        if k > 1:
            img = cv2.GaussianBlur(img, (k, k), 0)
        img = cv2.convertScaleAbs(img, alpha=float(self.preview_contrast_var.get()),
                                  beta=float(self.preview_brightness_var.get()))
        if self.preview_negative_var.get():
            img = 255 - img

        self.preview_before_photo = self._show_image_fit(self.preview_before_label,
                                                         src, 320, 320)
        self.preview_after_photo = self._show_image_fit(self.preview_after_label,
                                                        img, 320, 320)
        self._refresh_pipeline_status()

    def _apply_preview_blur(self):
        k = int(self.preview_blur_var.get())
        if k % 2 == 0:
            k += 1
        A.PRE_SSIM_BLUR_KERNEL = k
        # keep the Thresholds tab's own entry in sync if it is already built
        if "PRE_SSIM_BLUR_KERNEL" in self.settings_vars:
            self.settings_vars["PRE_SSIM_BLUR_KERNEL"][0].set(str(k))
        if self.golden_img is not None:
            self.inspector, self.target_size = A.build_inspector(self.golden_img)
        A.save_settings("image preview tab (app_gvf)")
        self._refresh_pipeline_status()

    # ---------------- CONTINUE / errors / exit ----------------

    def on_continue(self):
        self.result_mode = False
        self.view_title.config(text="LIVE CAMERA")
        self._clear_result_panel()
        self._release_debug_jobs()
        self.model_views = []
        self.model_index = 0
        if self.model_win is not None and self.model_win.winfo_exists():
            self.model_win.withdraw()
        self._set_busy(False, self._ready_status())

    def _fail(self, message):
        self.result_mode = False
        self.view_title.config(text="LIVE CAMERA")
        self._set_busy(False, "Failed")
        self.verdict_label.config(text="ERROR", fg=RED)
        self.result_text.config(text=message)
        messagebox.showerror("Error", message)

    def close(self):
        self.running = False
        self.camera.stop()
        try:
            self.root.destroy()
        except Exception:                           # noqa: BLE001
            pass
        print("Application closed.")


def main():
    root = tk.Tk()
    GvfApp(root)
    print("\nStarting GUI...")
    root.mainloop()


if __name__ == "__main__":
    main()
