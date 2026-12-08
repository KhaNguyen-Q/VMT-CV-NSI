# Computer Vision: 1D Spring / Slider Oscillator

## Git Diagram

[![Architecture diagram of khanguyen-q/vmt-cv-nsi](https://gitdiagram.com/khanguyen-q/vmt-cv-nsi/diagram.png)](https://gitdiagram.com/khanguyen-q/vmt-cv-nsi?utm_source=readme&utm_medium=picture)

## Overview

Desktop application (PyQt5, PyQtGraph, OpenCV) for tracking a **spring** (vertical) or **slider** (horizontal) tip in video, extracting 1D position vs. time waveforms, comparing recordings against statistical baselines, and exporting QA reports.

Key capabilities:

- **Video Tracking & Curve Fitting (`NSI image capture`)** — Track a colored or dark tip in video with ROI cropping, HSV/brightness mask tuning, live plotting, damped/simple harmonic curve fitting, peak-to-peak extrema detection, and CSV/PNG export.
- **Comparison & Phase Detection (`Compare…`)** — Overlay baseline and comparison CSVs on a shared interactive plot, align phase offsets, label vibration phases manually or automatically (`FSM` / `Signals` with editable treatment profiles), smooth baseline phases, flag outliers, and export labeled range CSVs or Word/CSV/JSON deviation reports.
- **Multi-Device Statistical Analysis (`Analyze exported range CSVs…`)** — Aggregate exported range CSVs into Phase, Device-Level, and Device-Variability statistics, reference boundary tables, distribution charts, and reusable `comparator_config.json` baselines.
- **SharePoint Excel Upload (`--upload-report`)** — Optional CLI workflow to append exported report JSON rows to a SharePoint Excel table via Microsoft Graph.
- **Oscilloscope CSV Cleaner (`app/utils/clean_csv.py`)** — Standalone utility to clean corrupted SDS oscilloscope CSV files (jump + Hampel MAD outlier filtering) and inspect/overlay/export waveforms.

## Prerequisites

- **Python 3.10+** (tested on **3.14** with current `requirements.txt`)
- Git (optional)

> **Note:** Old exact pins (`numpy==1.25.2`, etc.) fail on Python 3.14 because they have no wheels and build from source. Use the flexible pins in `requirements.txt`.

## Setup

```bash
git clone https://github.com/KhaNguyen-Q/VMT-CV-NSI
cd Harmonic-Oscillator-CV
python -m venv venv
```

Activate the virtual environment:

- Windows: `venv\Scripts\activate`
- macOS/Linux: `source venv/bin/activate`

Install dependencies:

```bash
pip install -r requirements.txt
```

### Packaging with PyInstaller

Run from the repository root with `--paths=app`:

- **Debugging build (folder with files):**
  ```bash
  pyinstaller --onedir --paths=app app/app.py
  ```
- **Standalone executable for distribution:**
  ```bash
  pyinstaller --onefile --paths=app app/app.py
  ```

## Usage

Launch the desktop application:

```bash
python app/app.py
```

---

## 1. Recording & Tracking Window

1. Click **Select Video** to load a video file.
2. Confirm **Frame W** and **Frame H** (defaults to `1920 × 1080`; auto-probed from the video and used to scale detection coordinates back to full-frame pixels).
3. Optionally click **Set ROI** and drag a tight box around the tip (helpful for small `< 1 cm` motion); use **Clear ROI** to reset to full frame.
4. Choose **Vertical (y)** (default) or **Horizontal (x)** to match the direction of motion.
5. In the **Tip color** panel, pick **Both (red or blue)**, **Red only**, **Blue only**, or **Black only**.
   - Keep the display dropdown on **Mask** (default) while adjusting sliders (`smin`, `smax`, `vmin`, `vmax`, `Black max V`, `min_area`, `max_area`) until the moving tip is one clear white shape on a black background.
   - Click **Save Tip HSV** to persist settings to `data/json/hsv.json` or **Reset Defaults** to restore defaults.
   - Switch display to **Image Contours** or **Main Video** to verify tracking on the frame.
6. Click **Run** to track the video through the interval of interest, then click **Stop**.
7. Inspect the live plot using `GraphViewBox` controls or the `◀ ▲ ▼ ▶` navigation buttons beneath the plot:
   - **Wheel / scroll:** zoom both axes
   - **`Ctrl` + wheel or right-drag:** zoom X axis (time)
   - **`Shift` + wheel or right-drag:** zoom Y axis (position)
   - **Left-drag:** pan
8. In the analysis panel:
   - Click **Zero Y (mean)** after stopping to center the waveform around `0` (updates both the plot and subsequent exports).
   - Set **mm/pixel** (using `Tip L (px)` as a scale reference) and **Time scale** (use `1.0` when file FPS matches real time; adjust for remapped clips). **Visual gain** scales the display overlay only.
   - Choose **Damped (underdamped)** or **Simple (undamped)** fit model and click **Estimate** to fit parameters (`A`, `γ`, `ω`, `φ`, `C`, period, FFT frequency, P2P) and save `data/csv/estimate_{axis}.csv`.
   - Use **Export CSV** to save the tracked time series, **Export Graph** (requires `mm/pixel > 0` and a completed Estimate, respecting **Graph time range** start/end), and **Peak to Peak** to detect extrema, overlay markers, and save the extrema CSV and PNG via save dialogs.

---

## 2. Comparison Window

Click **Compare…** on the main toolbar to open the comparison window (it runs independently and does not modify the live tracking plot).

### Loading & Aligning Waveforms

1. Load CSV inputs:
   - **Load baseline CSV…** — loads the reference tracking signal used to visualize and define phase ranges (auto-detects peak-to-peak extrema).
   - **Load compare CSV…** — overlays a second tracking CSV, mean-centered and automatically phase-aligned against the baseline.
   - **Load baseline peak-to-peak CSV…** — optionally load a previously exported Peak-to-Peak extrema CSV to replace auto-detected baseline extrema.
2. Use the **Show (display only)** checkboxes to toggle **Baseline**, **Smoothed baseline**, and **Compare**.
3. Fine-tune horizontal alignment with **Phase offset (s)** and adjust point/amplitude flagging with **Amplitude sensitivity (σ)**.
4. Optionally export **Save outliers CSV…** (review and strong-outlier findings) or **Save smoothed baseline CSV…** (when at least one baseline phase has smoothing enabled).

### Defining Phase Ranges (Manual & Automatic)

- **Manual selection:**
  1. Drag the edges of the blue shaded region on the plot to bracket a phase.
  2. Choose a **Baseline behavior** (`Phase 1`, `Phase 2`, `Phase 3`, or `Other`), optionally enable **Smooth this range** and set **Expected cycles** (`0` uses the detected baseline cycle count).
  3. Click **Add selected baseline range** (use **Remove selected range** after selecting a row in the table to delete it).
- **Automatic detection (`Auto Detect Phases`):**
  - Choose **FSM** (finite-state detector; Phase 3 rests require a sustained quiet interval of at least `max(0.4 s, 2/f1)`, allowing short rests to split events when the threshold is met) or **Signals** (rolling cycle-frequency trends and sustained energy decay for phase transitions). Both share waveform scanning, cycle extraction, noise estimation, treatment-profile settings, and automatic tagged-cycle refinement.
  - Select **Auto Detect** (infers amplitude category from the baseline signal) or a specific profile (`0.4 mm`, `0.7 mm`, `1.1 mm`, or custom profiles).
  - Click **Manage profiles…** to create, duplicate, rename, tune, or delete profiles (the built-in `Auto Detect` profile cannot be deleted). Profiles persist in `data/json/detection_profiles.json`.
  - Click **Detection diagnostics…** to inspect candidate region intervals, peak density, frequency, periodicity, noise-relative energy, cycle counts, stability, SNR, qualification checks, and (for `Signals`) trend slopes, transition scores, and phase confidences.

### Exporting Range CSVs

Click **Export ranges CSV…** to choose a specific phase or **All phases**, select a destination `.csv`, and fill in optional report metadata (**Camera**, **FPS**, **Device number**, **Client Name**, **Date**, and the **Treatment profile** dropdown with built-in profiles `C2-(Left, Middle, Right)`, `T1-(Left, Middle, Right)`, `LUQ-RUQ`, or `Other` for a custom name). The exported CSV contains both `Phase Summary` and `Cycle Detail` rows for each vibration and phase.

### Exporting Comparison Reports

Click **Export report table** to open the **Prepare comparison report** dialog:

1. Select either a **raw tracking CSV** or a labeled **Export ranges CSV** as the comparison input.
2. Choose the **Treatment profile** and pick a registered analysis baseline (or browse for a `comparator_config.json`).
3. Choose a contextual **Reference band** (`P05-P95`, `Mean ± 2 SD`, `Mean ± 3 SD`, or `IQR`).
4. Choose where to save the `.docx` report and fill in optional metadata (**Camera**, **FPS**, **Device number**, **Client Name**, **Date**).

How reports are evaluated and saved:

- **Range-export comparisons** do not require manual phase ranges in the comparison window (the CSV already carries phase labels) and do not include waveform overlay plots. Each value is scored against the baseline population of the same level (Phase-level, Device-level, Device-variability) and marked inside or outside the selected acceptance range (`P05-P95`, `Mean ± 1 SD`, `Mean ± 2 SD`, ...). Each level is rolled up by its outside-range rate against the rate expected for that range (beta-binomial test: `p < 0.05` → `REVIEW`, `p < 0.001` → `FAIL CANDIDATE`), and the overall verdict is the worst level verdict (`NORMAL < REVIEW < INCONCLUSIVE < FAIL CANDIDATE`). Fewer than 5 baseline devices gives `INCONCLUSIVE`. Per-point `NORMAL`/`WARNING`/`REVIEW`/`FAIL CANDIDATE` severities (from the normalized deviation and the `warning_sd`/`review_sd`/`failure_sd` settings) are shown in the CSV; they do not decide the level verdict. Verdicts are statistical signals, not validated pass/fail tolerances. See `docs/Statanalysisdoc.md` for the full rules.
- **Raw tracking comparisons** use the phase ranges defined in the comparison window along with waveform correlation and overlay plots. When baseline ranges were auto-detected, reports also include detection method, mode, selected/resolved profiles, parameters used, and detection confidence.
- **Generated files** (saved next to the chosen `.docx`):
  - `<name>.docx` — full internal report. For range exports it is an engineering report: 1 Summary (verdict, reason, coverage line), 2 Test identification, 3 Results by analysis level (level table, outside-rate figure, outside-range count per phase), 4 Flagged points (largest deviations per level), 5 Coverage and inconclusive points, 6 Conclusion and limitations, and Appendix A explaining how the numbers are calculated.
  - `<name>_CLIENT.docx` — client-facing report (verdict, reason, coverage, level table and conclusion only: no flagged points, figure or appendix).
  - `<name>.csv` — one tidy, Excel-filterable row per scored value (range-export comparisons); filter `Inside range = no` for every flagged point.
  - `<name>_run_info.csv` — run-level facts and per-level roll-up (range-export comparisons).
  - `<name>.json` — structured results, flattened `excel_table`, and Graph API-compatible `graph_payload.values` matrix.

---

## 3. Statistical Analysis of Exported Range CSVs

From the comparison window, click **Analyze exported range CSVs…** to open the resizable **Range CSV Statistical Analysis** window:

1. Select a **Treatment profile** (rows for other profiles in the selected CSVs are ignored and logged in `input_files.csv`).
2. Add exported range CSV files individually (**Add CSV files…**) or via a directory (**Add folder…**).
3. Choose an output folder and **Analysis folder name** (existing run folders are never overwritten).
4. Keep **Register this run as an available baseline** checked (and optionally **Set as default baseline for this profile**) to save the run in `data/json/baseline_references.json` for report export.
5. Click **Run all analyses** to run all three analyses together against one loaded master dataset:
   - **Phase Analysis** — summarizes `Phase Summary` and `Cycle Detail` rows by `Treatment profile`, `Phase`, and FPS cohort (`<=200 FPS` or `>200 FPS`).
   - **Device-Level Analysis** — summarizes rows by `Treatment profile`, `Device number`, `Phase`, and FPS cohort.
   - **Device-Variability Analysis** — summarizes the distribution of per-device means and within-device variability statistics (`SD`, `Variance`, `IQR`, `CV%`) by FPS cohort, with equal weight per device regardless of event count.
   - All analyses retain an `All FPS` aggregate. Dot plots show individual observations and a median line per FPS cohort; separate FPS-comparison tables report two-sided Mann-Whitney U tests when both cohorts have at least two observations.

Each statistics table includes `All Vibrations` aggregates plus per-`Vibration` breakdowns, `All FPS` aggregates plus per-`FPS Group` results, descriptive statistics (`n`, mean, std, median, mode, min, max, `p05`, `p95`, `q25`, `q75`, IQR, variance, `cv_pct`), and matching reference boundary tables (`p05/p95`, `2sd`, `3sd`, `iqr`). Comparator reports continue to use the `All FPS` baseline by default.

For `Cycle Detail` rows, analysis rebases `Cycle Start (s)` and `Cycle End (s)` to the earliest Phase 1 cycle start in each source file, device, and treatment profile. That first cycle starts at `0`; timestamps in later phases and vibrations retain their elapsed offset from it. Original range-export CSVs are not changed.

Output folder layout:

```text
<analysis_run>/
├── Input_files/
│   ├── master_dataset.csv
│   └── input_files.csv
├── Statisticsoutput/
│   ├── phase_population_statistics.csv
│   ├── device_level_statistics.csv
│   ├── device_variability_statistics.csv
│   ├── phase_fps_comparisons.csv
│   ├── device_level_fps_comparisons.csv
│   └── device_variability_fps_comparisons.csv
├── Rangesoutput/
│   ├── phase_population_ranges.csv
│   ├── device_level_ranges.csv
│   └── device_variability_ranges.csv
├── visualization/
│   ├── phase_analysis/
│   ├── device_level_analysis/
│   └── device_variability_analysis/
└── comparator_config.json
```

For full technical details, see [Statistical Analysis Package](docs/Statanalysisdoc.md).

---

## 4. Uploading Report Rows to SharePoint Excel

Report export is completely local/offline. To append an exported report `.json` to a SharePoint Excel table:

1. Copy `config.example.json` to `config.json` and fill in your Microsoft Entra `tenant_id`, public-client `client_id`, `sharepoint_site_id`, workbook `file_path` (relative to the site's drive), and existing Excel `table_name`.
   - The Entra app must be registered as a public client with `http://localhost` as a redirect URI and granted delegated Microsoft Graph `Files.ReadWrite.All` permission.
2. Copy `mapping.example.json` to `mapping.json` and map report source columns to destination Excel table columns in the target column order. (The example preserves values as `string`; change `type` to `number`, `integer`, or `boolean` only when the source column uses that type.)
3. Run the upload from the repository root:

```bash
python app/app.py --upload-report path\to\comparison_report.json
```

Optional flags: `--config path\to\config.json` and `--mapping path\to\mapping.json`. Authentication uses delegated login, reuses cached sessions silently when available, and stores tokens using the OS encrypted token cache.

In a packaged build, place `config.json` and `mapping.json` beside `app.exe` and run `app.exe --upload-report path\to\comparison_report.json`. Do not distribute configured tenant credentials or user token caches in a build.

---

## 5. Oscilloscope CSV Cleaner

`app/utils/clean_csv.py` is a standalone utility for cleaning raw SDS oscilloscope CSV captures:

```bash
python app/utils/clean_csv.py
```

- Parses `Second,Volt` columns while skipping header metadata and unparseable/corrupted lines.
- Filters to user-specified voltage and time bounds, sorts and deduplicates timestamps, and removes corrupt-but-numeric spikes using a neighbor-jump filter (`dv_max`) followed by a Hampel (rolling MAD) filter.
- Opens an interactive `GraphViewBox` plot window with **Import CSV…** (overlay), **Clear overlays**, **Export CSV…**, **Export image…** (PNG), crosshair coordinate readout, and manual axis bounds controls.

---

## Object Detection & Data Collection

- **Tip Color (Red/Blue/Black)** — tracks a red, blue, or dark tip (dual HSV or brightness threshold + area filter + track lock).
- Edge detection and Hough circles helpers are also available in `app/processing/detector.py`.
- Tuning tips: lower `smin` if a translucent tip's mask is empty; raise `min_area` if noise blobs appear; switch to **Red only**, **Blue only**, or **Black only** if background colors interfere.
- Coordinate extraction: each frame's detected blob center (`c_x`, `c_y`) maps to 1D position:
  - Horizontal: `x = c_x`
  - Vertical: `y = H - c_y` (OpenCV Y flipped so upward is positive)

## Project Structure

```text
app/
├── app.py                  # GUI & --upload-report CLI entry point
├── processing/             # Video capture thread & tip/contour detection
├── windows/                # Main GUI, comparison, range analysis, dialogs, reports
├── automation/             # FSM & Signals phase detectors, profiles, cycle tagging
├── analysis/               # Range CSV loader, statistics, plots, comparator, registry
├── graph/                  # Microsoft Graph auth, transformer, SharePoint Excel client
└── utils/                  # Oscillator math, plot exports, oscilloscope CSV cleaner
docs/                       # Technical & user documentation
tests/                      # Unit tests
```

## Documentation

- [Statistical Analysis Package](docs/Statanalysisdoc.md)
- [Comparison report: understanding correlation](docs/ComparisonReportCorrelation.md)
- [Simple Harmonic Oscillator notes](docs/SimpleHarmonicOscillator.md)

## Running Tests

Run the offline Graph upload tests (no Microsoft credentials or network required):

```bash
python -m unittest discover -s tests -p test_graph_upload.py -v
```

Run the range analysis and range export tests:

```bash
python -m unittest discover -s tests -p "test_range_*.py" -v
```

Run all tests (note: some tests in `test_phase_detection.py` expect local sample baseline CSVs under `data/csv/`):

```bash
python -m unittest discover -s tests -v
```

## Contributing

Contributions are welcome via issues and pull requests.
Ping `ben` on Microsoft Teams for more details.
