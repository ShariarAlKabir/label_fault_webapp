# PC and phone web app

Run the application on the PC from this directory, using a Python environment with the packages in `requirements.txt`:

```sh
python3 web_app.py
```

Open `http://localhost:8000` on the PC. To use a phone on the same Wi-Fi, find the PC's local IP address (for example, `hostname -I` on Linux or `ipconfig` on Windows), then open `http://PC_IP:8000` on the phone. Allow incoming TCP port 8000 through the PC firewall if needed. The server must remain running.

Choose or photograph a good label and select **Capture golden**; wait for calibration. Choose a sample and select **Inspect sample**. The reference is shared by all connected browsers and lasts until the server restarts. Results are saved to `results/web/`. The sample GVF model is provided; the capture variant requires its matching ONNX file from `gvf_models.json`.

The phone's file picker can open its camera over HTTP. Browser live camera access normally requires HTTPS or localhost; for local HTTP use the file picker. This server has no authentication or encryption: use it only on a trusted network. Use `--host 127.0.0.1` to restrict it to the PC, or `--port 8001` to change the port.

The comparison modes reuse the detector, calibration, rules, PairNet and GVF logic from the desktop application. The Settings panel exposes the desktop threshold controls, cropper, comparison settings, and image preview. Apply saves pipeline settings to `settings.json` and comparison choices to `gvf_app_settings.json`. The preview contrast, brightness, and negative controls are visual only; applying settings saves the blur value. After an inspection, use a detection’s **Debug plot** button to render and download the original diagnostic figure. Plots are also saved under `results/debug_plots/`. Only the most recent inspection is available for deferred plot generation. The desktop fault classification mode and GVF model-channel viewer are not included.

## Version 2: multiple golden samples

Select **Version 2**, then photograph and add at least two good examples of the same label, one at a time. Each image is detected and independently calibrated using the existing synthetic-probe method. The app averages their adaptive Gate 2 severity and difference rejection thresholds and displays those averages. The first sample is the comparison reference; subsequent samples contribute to calibration. Select **Clear Version 2 goldens** to start over. Version 1 and Version 2 references are kept separately in server memory until restart.

These averages affect the SSIM rules and the Gate 2 features used by GVF. They do not replace the GVF model's probability threshold or PairNet's threshold. Capture samples under representative conditions and validate the chosen thresholds before relying on verdicts. Applying threshold settings rebuilds the inspector using the existing Version 2 calibration; clear and recapture the goldens to recalibrate after changing calibration-related settings.

Version 2 shows each golden's calibration values, the scalar parameters measured for each pair of goldens, observed ranges from registered pairs, and the final averaged thresholds. Pairwise ranges are descriptive, not automatic thresholds; failed registration is flagged. Debug plots show the threshold values active when the inspection ran. Download the analysis as JSON for later review.

## Cumulative live evaluation

After each inspection, choose **True: Golden** or **True: Faulty** for each detected label. A changed choice replaces the previous one. Unlabeled detections are excluded from the scores and shown as pending. Each detection is counted once, including detections rejected for a crop that is too small. Faulty is the positive class. The page reports precision, recall, accuracy, F1, specificity, false-reject rate, false-accept rate, and confusion-matrix counts. A dash means the denominator is zero.

Results are kept across server restarts under `results/live_evaluation/ssim`, `results/live_evaluation/gvf`, and `results/live_evaluation/convnext` (PairNet). Each folder contains individual inspection JSON records and an updated `metrics.json`; the annotated frame is in `results/web/`. Scores combine Version 1 and Version 2 runs and all settings and model variants within each pipeline; those settings are recorded with each inspection when applicable. Reference images are not scored as inspection results.

## All-method inspection and sample numbers

Enter a sample number or name before capturing the golden. Each test capture runs SSIM, GVF and PairNet against the same detected crops. Each method displays its verdict and recorded measurements; an unavailable model or failed comparison is shown as ERROR and excluded from that method's metrics. The annotated frame uses a green box only when all three methods pass.

Each detection has one ground-truth selection, applied to all three method records. Each inspection is stored once, under its method in `results/live_evaluation/<method>/inspections/`, and every record carries its sample number. Per-sample cumulative metrics are derived from those records and written to `results/live_evaluation/<method>/sample_<number>/metrics.json` beside that sample's CSV reports. SSIM records the gate measurements and settings; model results include their faulty probabilities and thresholds, and GVF records its tabular inputs. Select an existing sample identifier from the suggestions to see its cumulative scores. The active golden is associated with its sample number: capture a new Version 1 golden or clear and recapture Version 2 goldens when changing sample types. Existing reference images are not restored after server restart.

An inspection is not stored when it runs. The detections appear with **Keep capture** and **Discard capture**: discarding deletes the staged crops and the frame and leaves no record, no dataset image and no change to any score, which is the way to throw away a capture the cropper boxed badly. Keeping it writes the records for all three methods. Choosing a true label keeps the capture automatically, so a good capture needs no extra click. Up to five captures can wait at once; a sixth discards the oldest, and a server restart discards them all.

An inspection is recorded only when all three methods produce a verdict. If any method fails — a missing or broken model, or a comparison that raises — nothing is written for any of them: no evaluation records, no frame in `results/web/`, no staged crops, and no change to any score. The page says so and offers no Golden/Faulty buttons, because there is no stored record to label. Fix the cause and inspect the label again. This keeps the three pipelines measuring the same set of detections: recording only the methods that worked would mean the re-capture needed to recover the failed one double-counted the others.\n\nChoose **Golden** or **Faulty** once for each detected label. This single true label is compared with all three methods' predictions and updates their overall and sample-specific metrics. Changing the answer replaces the previous label. Methods that returned an error are excluded from their metrics.

## Cropped label dataset

Every detected label is cropped and kept under `results/crops/<inspection-id>/<detection>.jpg` when the inspection runs. Choosing **Golden** or **Faulty** copies that crop to `results/new_dataset/sample_<number>/golden/` or `results/new_dataset/sample_<number>/faulty/`, named `<inspection-id>_<detection>.jpg`. The crops are the raw detected regions, without the annotation boxes drawn on the frame in `results/web/`.\n\nKeeping a capture also writes the whole frame, with no boxes drawn on it, to `results/raw_frames/` under the same name as its annotated copy in `results/web/`. The bytes the browser sent are stored verbatim when the format is JPEG, PNG or WebP, so no further generation of compression loss is added; anything else is encoded as JPEG at quality 95. Use these frames, not the ones in `results/web/`, to train or evaluate a detector: the boxes in `results/web/` are drawn into the pixels and cannot be removed afterwards. Each record stores both paths, as `saved_image` and `raw_image`. A discarded capture writes neither.

Changing a detection's answer moves its crop to the other folder, so a crop is never filed as both classes. Unlabelled detections stay in `results/crops/` only and never enter `results/new_dataset`. Detections whose crop is empty are skipped. Captured golden references are saved under `golden/` as before and are not added to the dataset.

## CSV reports

The sample number remains selected in the browser until changed. Capture the corresponding golden, then inspect test images. All methods run, while the result screen shows GVF details and provides the original debug plot. Choose Golden or Faulty once per detection to update each method's evaluation.

Under `results/live_evaluation/ssim`, `gvf`, and `pairnet`, each `sample_<number>/performance.csv` contains that sample's cumulative scores. Its `threshold values/inspections.csv` contains a row per detection with thresholds and a JSON parameter dump. Each method's `performance.csv` contains the overall scores and one row per sample calculated with that sample excluded. Blank metric cells mean the denominator is zero. Records for which a method failed are excluded from scores and counted as errors; unlabeled detections are pending. CSVs are regenerated after capture and after labeling.
