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

Each detection has one ground-truth selection, applied to all three method records. Records and cumulative metrics are maintained both by method and by sample under `results/live_evaluation/samples/<sample-number>/<method>/`. SSIM records the gate measurements and settings; model results include their faulty probabilities and thresholds, and GVF records its tabular inputs. Select an existing sample identifier from the suggestions to see its cumulative scores. The active golden is associated with its sample number: capture a new Version 1 golden or clear and recapture Version 2 goldens when changing sample types. Existing reference images are not restored after server restart.

Choose **Golden** or **Faulty** once for each detected label. This single true label is compared with all three methods' predictions and updates their overall and sample-specific metrics. Changing the answer replaces the previous label. Methods that returned an error are excluded from their metrics.

## CSV reports

The sample number remains selected in the browser until changed. Capture the corresponding golden, then inspect test images. All methods run, while the result screen shows GVF details and provides the original debug plot. Choose Golden or Faulty once per detection to update each method's evaluation.

Under `results/live_evaluation/ssim`, `gvf`, and `pairnet`, each `sample_<number>/performance.csv` contains that sample's cumulative scores. Its `threshold values/inspections.csv` contains a row per detection with thresholds and a JSON parameter dump. Each method's `performance.csv` contains the overall scores and one row per sample calculated with that sample excluded. Blank metric cells mean the denominator is zero. Records for which a method failed are excluded from scores and counted as errors; unlabeled detections are pending. CSVs are regenerated after capture and after labeling.
