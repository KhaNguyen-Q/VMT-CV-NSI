# Statistical Analysis Package

This document describes the files in `app/analysis/`, how they work together,
and how the statistical-analysis workflow fits into the application.

## Purpose and scope

The analysis package works on **exported range CSV files**. It does not analyze
video frames or raw waveform samples. The range exporter in
`app/windows/range_csv_export.py` produces phase-summary and cycle-detail rows;
the analysis workflow loads those rows, calculates descriptive summaries,
creates plots and reference-boundary tables, and generates a comparator
configuration.

The generated ranges and comparator configuration describe the known-good
reference population. Comparison reports score deviations from each reference
mean in standard-deviation units; they do not make final pass/fail decisions.

## Package files

| File | Responsibility |
|---|---|
| [`__init__.py`](../app/analysis/__init__.py) | Marks this directory as the `analysis` Python package. Its docstring describes the package; it contains no analysis logic. |
| [`treatment_profiles.py`](../app/analysis/treatment_profiles.py) | Defines built-in treatment-profile names and normalizes known spelling/punctuation variants to canonical names. |
| [`loader.py`](../app/analysis/loader.py) | Defines the supported measurement columns, reads and validates range-export CSVs, normalizes profile names, and builds a per-file ingestion report. |
| [`statistics.py`](../app/analysis/statistics.py) | Calculates descriptive statistics, derives reference boundaries from those statistics, and writes statistics/range CSVs. |
| [`plots.py`](../app/analysis/plots.py) | Creates and saves jittered dot plots for observations, device means, and within-device CV distributions, plus grouped between-device CV plots. |
| [`comparator_config.py`](../app/analysis/comparator_config.py) | Reads the three range tables and creates an editable `comparator_config.json` describing available profiles, analyses, measurements, and default range selection. |
| [`runner.py`](../app/analysis/runner.py) | Orchestrates the analyses, statistics, range tables, plots, shared input files, and comparator configuration. It is the package's main workflow module. |

## How it fits into the application

The usual UI entry point is
[`RangeAnalysisWindow`](../app/windows/range_analysis_window.py). The user
selects one or more exported range CSVs, selects a treatment profile, chooses
an output folder and run name, and starts the analysis. The window calls
`load_range_csvs()` and then `run_all_analyses()`.

The overall data flow is:

```text
Exported range CSVs
        |
        v
loader.load_range_csvs()
  - validate/read rows
  - normalize treatment-profile names
  - return master DataFrame and file report
        |
        v
runner.run_all_analyses()
  - validate and normalize analysis data
  - summarize phase and device groups
  - derive distributions of device means and per-device variability metrics
  - save statistics, ranges, and plots
  - generate comparator_config.json
        |
        v
Analysis output folder
```

The UI handles user input and displays errors/status. The package modules
perform the data processing and file generation. `run_analysis()` is also
available for callers that want to run one named analysis; the UI's normal
workflow runs all three analyses together. The range-analysis UI passes its
selected treatment profile to the loader; records for other profiles are
excluded before output tables are calculated and are listed in the input-file
report.

## Input data and loading

### Expected CSV fields

`loader.py` uses `RANGE_EXPORT_COLUMNS` from
`app/windows/range_csv_export.py` as the export schema. The fields required to
load a file are:

- `Vibration`, `Phase`, `Record Type`, `Device number`, and `Treatment profile`
- The eight measurements in `NUMERIC_COLUMNS`:
  `Duration (s)`, `High Peak (mm)`, `Low Peak (mm)`, `Peak-to-Peak (mm)`,
  `Amplitude (mm)`, `Cycle Period (s)`, `Frequency (Hz)`, and `Cycle Count`

Cycle-detail summaries can also include `Cycle Start (s)` and `Cycle End (s)`.
These are added to the measurements used for cycle-detail analysis by
`CYCLE_DETAIL_NUMERIC_COLUMNS`.
The exporter's last column, `Partial cycle`, is `Yes` or `No` on `Cycle Detail`
rows and blank on `Phase Summary` rows. `Yes` marks a leading or trailing
endpoint segment included to match the tagged-extrema cycle count. It has a
duration but no complete top-to-top period, so its `Cycle Period (s)` and
`Frequency (Hz)` are blank. The flag is informational: the analysis keeps
partial cycles in every statistic. The loader does not require the column, so
files exported before it existed load with the value blank.

Cycle-detail summaries use the same measurements except `Cycle Count`, and
add `Cycle Start (s)` and `Cycle End (s)`; this set is
`CYCLE_DETAIL_NUMERIC_COLUMNS`. The exporter repeats the phase's total
`Cycle Count` on every `Cycle Detail` row, so a statistic over those rows
would only be a cycle-weighted average of the same number. `Cycle Count` is
therefore summarized from `Phase Summary` rows only. The column is still
present in the exported CSVs and the master dataset.
Before analysis, the runner subtracts the earliest Phase 1 cycle start from
both timestamp columns for each source file, device, and treatment profile.
Thus the first Phase 1 cycle starts at `0`, while timestamps in later phases
and vibrations retain their elapsed offset from that origin. A source group
with cycle details but no valid Phase 1 cycle start cannot be rebased and
raises an error. This normalization is for generated analysis statistics and
does not rewrite the original range-export CSVs.

The range exporter reports `High Peak (mm)` and `Low Peak (mm)` as signed
displacements from the mean position within each selected phase. It subtracts
that phase's mean from each detected peak; `Peak-to-Peak (mm)` and
`Amplitude (mm)` are differences and are unchanged by this centering. When an
input tracking series has no millimeter samples, the exporter currently
converts pixel positions using its `0.1 mm/pixel` fallback.

### `load_range_csvs(paths, treatment_profile=None)`

For each supplied path, the loader:

1. Opens the CSV as UTF-8 with an optional byte-order mark and checks that the
   required columns are present. A file with missing columns is reported as
   skipped.
2. Accepts rows whose `Record Type` is `Phase Summary` or `Cycle Detail`
   (case-insensitive). Other row types are counted as skipped.
3. Strips surrounding whitespace from exported fields and normalizes the
   treatment-profile name with `canonical_treatment_profile()`.
4. When a treatment profile is supplied, skips rows belonging to other
   profiles and records those profile names in the per-file ingestion report.
5. Skips rows without a vibration, phase, device number, or treatment profile.
6. Keeps valid summary and detail rows together in the returned master
   DataFrame. It adds `Source File`, containing the input file's basename.
7. Returns a second DataFrame with one report row per input file, including
   summary/detail counts, skipped-row counts, missing/invalid summary numeric
   value counts, and a load status.

Missing or non-finite numeric values in a summary row are counted in the
report; they do not by themselves cause that row to be discarded. The runner
converts measurement columns to numeric values, coercing invalid entries to
missing values before calculating statistics. File-level I/O, CSV, or encoding
errors are recorded in the report. If no valid `Phase Summary` row is loaded
from all input files, the loader raises `ValueError`, since the analyses
require at least one such row.

### `treatment_profiles.py`

`TREATMENT_PROFILES` lists the built-in profile names:

- `C2-(Left, Middle, Right)`
- `T1-(Left, Middle, Right)`
- `LUQ-RUQ`

`canonical_treatment_profile(value)` removes punctuation and spaces when
checking known names, so common formatting variants of a built-in profile are
combined under its canonical name. Unknown/custom profile names are preserved
after trimming whitespace; they are not rejected.

## Analysis orchestration

`runner.py` defines the three analysis names and output folder names:

- **Phase Analysis**
- **Device-Level Analysis**
- **Device-Variability Analysis**
- `Statisticsoutput`, `Rangesoutput`, `Input_files`, and `visualization`

### Preparation and grouping

Before analysis, `_analysis_rows()` copies the master DataFrame. If older or
custom input data lacks `Record Type` or `Vibration`, it supplies `Phase
Summary` or `All Vibrations`, respectively. It verifies there is at least one
phase-summary row and ensures cycle-detail measurement columns exist and are
numeric (invalid values become missing). It assigns every row to an FPS cohort:
`<=200 FPS`, `>200 FPS`, or `Unknown FPS` for invalid FPS values. Exactly 200 FPS
belongs to the lower cohort. When no valid FPS values are supplied, rows are
grouped as `All FPS` without an artificial unknown-FPS cohort.

`_summarize_records_by_vibration()` processes `Phase Summary` and `Cycle
Detail` rows separately. For each record type, it calculates:

1. An aggregate with `Vibration = "All Vibrations"`, grouped by the requested
   analysis dimensions.
2. Additional groups split by the original `Vibration` label.
3. When valid FPS data is present, an `All FPS` aggregate and separate
   `FPS Group` results for each cohort, including `Unknown FPS` when some rows
   lack a usable FPS value.

Only groups with data produce rows. Consequently, vibration-specific rows may
be absent for some devices or phases, and each row's `n` reflects the
available values for that group.

### Phase Analysis

Groups measurements by `Treatment profile` and `Phase`. It includes both
`Phase Summary` and `Cycle Detail` rows in its statistics and range tables.
Summary rows use the eight standard measurements; detail rows also include
cycle start and end times. The CSV identifies each row's record type and
vibration grouping.

Plots use phase-summary rows only. For each standard measurement, the runner
saves a jittered dot plot grouped by treatment profile and phase. Points are
individual records; colors separate FPS cohorts and a short horizontal line
marks each cohort's median. `All FPS` aggregate rows are omitted when separate
cohorts are available to avoid plotting the same records twice.

The `phase_fps_comparisons.csv` file reports cohort sample sizes, medians,
median difference, and a two-sided Mann-Whitney U test for each profile, phase,
record type, vibration, and measurement where both cohorts are present. The
test is run only when both cohorts have at least two observations.

### Device-Level Analysis

Groups by `Treatment profile`, `Device number`, and `Phase`, again retaining
separate statistics for phase-summary and cycle-detail records and for
`All Vibrations` and individual vibrations. When valid FPS metadata is
available, these groups are also split by `FPS Group`.

It also creates a dot plot for each standard measurement, using each device's
phase-summary mean. A median line summarizes devices within each
profile/phase/FPS cohort. `device_level_fps_comparisons.csv` compares the
per-device means across FPS cohorts with the same Mann-Whitney U procedure.
It also saves a between-device CV plot for each measurement. Each point is the
CV% of device means within a profile/phase/FPS cohort, calculated with
`summarize_values()`; the plot labels the number of devices contributing to
that CV.

### Device-Variability Analysis

This analysis describes the distribution of **device means** and of
per-device variability statistics. For each treatment profile, vibration
grouping, record type, phase, and measurement, every device contributes one
mean and one value for each available within-device statistic (SD, variance,
IQR, CV%, and range = max - min). Devices are weighted equally regardless of their event counts.

The distributions of these values use population standard deviation
(`ddof=0`). The resulting statistics and reference ranges are written to the
device-variability files; statistic-specific rows use measurement names ending
in `- SD`, `- Variance`, `- IQR`, `- CV%`, or `- Range`. The comparator
converts these population SDs to sample SDs (`× sqrt(n / (n - 1))`) when it
scores against them. Statistics are kept separate by
FPS cohort, with an `All FPS` aggregate.
For plots, the runner selects phase-summary, `All Vibrations` device means,
pivots them into one row per profile/device/phase/FPS cohort, and saves
jittered dot plots with a median line for each cohort. The
`device_variability_fps_comparisons.csv` file reports Mann-Whitney U tests
across per-device means and variability metrics.
It also saves within-device CV plots: each point is one device's existing
`cv_pct` value, with a median line across devices in each profile/phase/FPS
cohort. This is distinct from the Device-Level Analysis CV, which measures
variation between device means.

The FPS comparisons are unadjusted, exploratory, independent-sample tests.
When the same device contributes data to both FPS cohorts, interpret the
reported p-values with that repeated-device limitation in mind. Existing
comparator reports continue to use the `All FPS` baseline by default;
`get_range_row()` also accepts an explicit `fps_group` for callers that need
one cohort's baseline.

## Statistics and reference ranges

### `statistics.py`: descriptive summaries

`summarize_values()` summarizes one numeric series;
`summarize_groups()` applies the same calculation to each requested DataFrame
group and each requested measurement. Both use `_statistics()`:

- Values are converted to numeric, invalid entries are discarded, and `n`
  counts the remaining values.
- It calculates mean, standard deviation, median, mode, minimum, maximum,
  5th/95th percentiles (`p05`, `p95`), first/third quartiles (`q25`, `q75`),
  IQR (`q75 - q25`), variance, and coefficient of variation (`cv_pct`).
- Standard deviation is the sample standard deviation by default. The
  population option uses population standard deviation. A sample with fewer
  than two values has no sample standard deviation.
- NumPy's percentile calculation is used. Mode ties are returned as
  semicolon-separated values; if there is no repeated value, mode is missing.
- `cv_pct` is standard deviation divided by the absolute mean, multiplied by
  100. It is missing if the standard deviation is unavailable or the mean is
  zero.
- If a group has no valid values for a measurement, `n` is zero and its
  statistics are missing.

`save_statistics()` writes a DataFrame to CSV, creates its parent directory
when needed, omits the DataFrame index, and represents missing values as
blank cells.

### What `n` counts in each output file

The `n` column is written by `statistics.py` as the number of valid values
that went into that row's mean/SD/percentiles. It carries no unit label, and
the thing being counted changes with the output file and the `Record Type`.
Read `n` together with the table below. The Ranges CSVs copy `n` from the
matching statistics row, so the same rules apply to them.

| Output file | `Record Type` | What one value is (observation unit) | What `n` counts |
|---|---|---|---|
| `phase_population_statistics.csv` / `phase_population_ranges.csv` | `Phase Summary` | One vibration's phase-summary row from one device | Device × vibration summary rows in the profile/phase group. `All Vibrations` rows count every vibration of every device (12 devices × 5 vibrations = 60); a single-vibration row counts devices only (up to 12). |
| `phase_population_statistics.csv` / `phase_population_ranges.csv` | `Cycle Detail` | One cycle | Cycles pooled across all devices (and, for `All Vibrations`, all vibrations) in the profile/phase group, for example 611 for Phase 1. Devices with more cycles contribute more values. |
| `device_level_statistics.csv` / `device_level_ranges.csv` | `Phase Summary` | One vibration's phase-summary row | Vibrations of **one device** in that phase (for example 5 for `All Vibrations`; 0 or 1 for a single vibration, 0 meaning that device has no such row). |
| `device_level_statistics.csv` / `device_level_ranges.csv` | `Cycle Detail` | One cycle | Cycles of **one device** in that phase (for example 51), pooled across its vibrations for `All Vibrations`. |
| `device_variability_statistics.csv` / `device_variability_ranges.csv` | `Phase Summary` and `Cycle Detail` | One device. Each device contributes its mean for the `Measurement` row, and one value of each within-device statistic for the `- SD`, `- Variance`, `- IQR`, `- CV%` and `- Range` rows. | **Devices** (for example 12). It never counts events or cycles. A device is left out of a `- SD`/`- Variance`/`- CV%` row when its own SD is undefined (a single value), so those rows can have a smaller `n` than the mean row. For single-vibration `Phase Summary` groups each device has one value, so the `- SD` rows have `n = 0`. |
| `*_fps_comparisons.csv` | both | The same observation unit as the matching statistics file above | `n A` and `n B` count that file's observations in the `<=200 FPS` and `>200 FPS` groups. `Phase Analysis` compares individual events or cycles; `Device-Level` and `Device-Variability` compare per-device means or statistics. |

When FPS metadata is present, every count above is also split by `FPS Group`,
so `n` for an `FPS Group` row is a subset of the `All FPS` row's `n`.

Two consequences matter when reading the files:

- `n` from different rows or files is not comparable. A phase-population
  `Cycle Detail` row with `n = 611` is 611 cycles from, for example, 12
  devices, while the `Phase Summary` row for the same phase and measurement
  has `n = 60`.
- `Cycle Detail` rows in the phase-population files pool cycles, so a device
  that recorded more cycles has more weight in the mean and SD. The
  device-level files do not have this effect because each row is one device.
  Device-variability treats each device as one value regardless of how many
  cycles it contributed.

### Derived reference boundaries

`generate_ranges()` copies each statistics row and adds the following
lower/upper columns:

| Added columns | Calculation |
|---|---|
| `range_p05_lower`, `range_p95_upper` | Copies the row's `p05` and `p95` values. |
| `range_2sd_lower`, `range_2sd_upper` | `mean - 2 × std`, `mean + 2 × std`. |
| `range_3sd_lower`, `range_3sd_upper` | `mean - 3 × std`, `mean + 3 × std`. |
| `range_iqr_lower`, `range_iqr_upper` | `q25 - 1.5 × iqr`, `q75 + 1.5 × iqr`. |

Thus the Ranges CSV reuses the same statistics row rather than re-reading the
raw events. P5/P95 are percentile bounds; 2-SD/3-SD are mean-based bounds; the
IQR values are Tukey-style outlier fences, not the quartile interval itself.
The source statistics, including median, remain in the Ranges CSV, but median
does not calculate any of these added bounds. Missing standard deviation or
quartile data yields missing corresponding bounds. `save_ranges()` validates
the expected statistics columns, generates the boundaries, and writes the
result with the same CSV behavior as `save_statistics()`.

These are descriptive reference boundaries. They are not, by themselves,
validated tolerances or pass/fail limits.

## Plots

`plots.py` uses Matplotlib's non-interactive `Agg` backend so it can write
images without opening plot windows. It creates output directories as needed,
skips plots when there is no usable data, and returns the paths of images it
saves. `_safe_name()` converts measurement labels into filename-safe strings.

- `save_group_dotplots()` makes one jittered scatter plot per standard
  measurement, separating FPS cohorts by color and marking each cohort median
  with a horizontal line.
- `save_device_mean_plots()` makes one dot plot per standard measurement using
  individual device means and a median line per profile/phase/FPS cohort.
- `save_device_level_cv_plots()` plots the CV% across device means for each
  profile/phase/measurement/FPS cohort and annotates the device count.
- `save_device_variability_cv_plots()` plots each device's within-device CV%
  with individual jittered points and a group median.

Both CV plot types use the existing sample-standard-deviation CV calculation
from `summarize_values()` / `cv_pct`. CV is missing when the sample has fewer
than two valid values or its mean is zero. CV plots should not be interpreted
for signed, phase-centered peak measurements, so High Peak and Low Peak are
excluded from these plots; use SD or IQR for those instead. The current method
does not define a near-zero cutoff, so unusually large CV values from small
nonzero means should be reviewed carefully.

The runner supplies analysis-specific directories and filename prefixes;
the plot helpers do not decide what an analysis group means.

## Comparator configuration

`generate_comparator_config(output_dir, ranges_dir=None)` reads:

- `phase_population_ranges.csv`
- `device_level_ranges.csv`
- `device_variability_ranges.csv`

For each file it checks for `Treatment profile`, `Phase`, `Measurement`,
`range_p05_lower`, and `range_p95_upper`. It collects the profiles and
measurements present, then writes `comparator_config.json` in `output_dir`.

The JSON has schema version 1, shared `comparison_settings`, and one entry per
treatment profile. The settings select normalized-deviation scoring and set
the configurable warning, review, and fail-candidate SD thresholds. Each
profile contains relative paths to the three range files, enabled-analysis
flags, available measurements per analysis, phase-specific
`enabled_phase_measurements` flags, and a default `range_selection_method` of
`p5_p95`. Phase/measurement flags default to `true`; setting one to `false`
excludes that pair from decision and comparison results without changing the
recorded data. Missing flags in older configs remain enabled.

The range-export comparison CSV includes the selected bounds in `Range low`
and `Range high`, along with the `Range method` used to choose those bounds.

### Range-export comparison scoring

`compare_range_export()` reads the three range tables once and compares each
comparison value with the baseline population of the **same kind of value**,
per treatment profile and phase, using the `All FPS` cohort:

| Level | Comparison value | Baseline population |
|---|---|---|
| Phase-level | each cycle value (Cycle Detail) | pooled cycle values of all devices (`phase_population`, Cycle Detail, `All Vibrations`) |
| Phase-level | each vibration summary (Phase Summary, incl. cycle count) | pooled vibration summaries of all devices (`phase_population`, Phase Summary, `All Vibrations`) |
| Device-level | the device's mean over its vibrations | the population of device means (`device_variability`, plain measurement name) |
| Device-variability | the device's SD, CV%, IQR and range over its vibrations | the population of those spreads across devices (`- SD`, `- CV%`, `- IQR`, `- Range`) |

All reference SDs are sample SDs (ddof=1). Device-level and
device-variability need at least `MIN_POPULATION_DEVICES` (5) baseline
devices and phase-level needs at least `MIN_POPULATION_VALUES` (5) pooled
values; otherwise the point is `INCONCLUSIVE` with the reason in its note.
Baselines built before the Range statistic existed simply skip it.

Each point gets:

- `Inside range`: whether it lies in the **selected acceptance range**
  (`p5_p95`, `1sd`, `2sd`, `3sd` or `iqr` from the baseline-selection dialog;
  SD bounds are computed from the reference mean and sample SD);
- `Deviation (SD)` and a severity in the existing vocabulary: below
  `warning_sd` `NORMAL`, warning (inclusive) to `review_sd` (exclusive)
  `WARNING`, review through `failure_sd` (inclusive) `REVIEW`, above
  `failure_sd` `FAIL CANDIDATE`; a missing population, too few devices, or a
  zero reference SD with a non-matching observation is `INCONCLUSIVE`.

The per-point severity is a signal for reading the table; it does **not**
decide the level verdict. `summarize_level()` rolls each level up by its
out-of-range rate:

- expected outside rate `EXPECTED_OUTSIDE_RATE`: p5_p95 10%, ±1 SD 31.73%,
  ±2 SD 4.55%, ±3 SD 0.27%, IQR fences 0.70% (the SD and IQR rates assume a
  normal population);
- a one-sided test of the observed outside count against that rate:
  p < `REVIEW_P_VALUE` (0.05) is `REVIEW`, p < `FAIL_P_VALUE` (0.001) is
  `FAIL CANDIDATE`, otherwise `NORMAL`;
- points from one device are correlated (cycles share the device offset;
  Amplitude, Peak-to-Peak, High and Low Peak move together), so a plain
  binomial test would flag baseline members. `estimate_level_clustering()`
  scores every baseline device in `Input_files/master_dataset.csv` the same
  way and estimates the ANOVA intraclass correlation (ICC) of the
  outside-range indicator across devices. The test is then beta-binomial with
  that ICC (a binomial widened by the between-device spread the baseline
  itself shows); with ICC 0 it is the plain binomial. With fewer than
  `MIN_POPULATION_DEVICES` baseline devices the level is `INCONCLUSIVE`;
- more than `MAX_INCONCLUSIVE_SHARE` (50%) `INCONCLUSIVE` points, or no
  scored points, make the level `INCONCLUSIVE`;
- levels with at most `LIST_OUT_OF_RANGE_MAX_POINTS` (60) scored points list
  every out-of-range point in the summary.

The overall assessment is the worst level verdict in the order
`NORMAL < REVIEW < INCONCLUSIVE < FAIL CANDIDATE`.

A comparison report exports one tidy CSV row per scored value: analysis
level, profile, comparison device number, phase, vibration, record type,
cycle number, cycle start/end, measurement, unit, observed value and its n,
reference mean/SD/n, the selected range low/high, whether the value is inside
that range, normalized deviation, severity, and a note explaining an
INCONCLUSIVE result. Cycle start/end times are columns, not scored values;
the cycle count is scored once per vibration (Phase Summary rows). Run-level
facts (report metadata, comparison CSV and baseline paths, device number(s),
FPS, range method, SD thresholds, reference CSV per analysis, the overall
assessment, and per level the verdict, points scored and outside, outside
rate, expected rate, test, ICC, p-value, inconclusive count and reasons and
any listed out-of-range points, plus coverage: baseline device count and
numbers, whether the comparison device is in the baseline, FPS group) are
written once to `<report>_run_info.csv` and to `run_info` in the report JSON.
The level lines also appear in the report's summary. These are statistical
signals, not final device pass/fail results.

### Word report layout (range-export comparisons)

The `app/windows/comparisonreport/` package contains the report components:
`tracking.py` handles waveform comparisons, `range_comparison_report.py` builds
and saves range-comparison outputs, and `range_comparison_docx.py` writes the
two Word files from scored rows, level roll-ups and tidy CSV rows; it does not
score anything.
The older `app/windows/report_export.py` and
`app/windows/range_report_docx.py` paths remain as compatibility facades.
The internal report (`<name>.docx`) is laid out as an engineering report:

1. Summary: overall verdict, the reason (the level or levels at the verdict,
   with their outside counts, rates and p-values, or the `INCONCLUSIVE`
   reasons), and a coverage line (values scored, `INCONCLUSIVE` count,
   baseline size and membership of the comparison device);
2. Test identification: baseline, comparison file, device, treatment profile,
   FPS, acceptance range, report date, point severity bands, paths;
3. Results by analysis level: Table 1 (population, reference n, scored,
   outside, observed and expected rate, p-value, verdict), a compact
   observed-vs-expected figure, and Table 2 (outside/scored per phase);
4. Flagged points: per level, the outside-range values with the largest
   deviation (at most `MAX_FLAGGED_POINTS_PER_LEVEL`, 15; the CSV holds all);
5. Coverage and inconclusive points: `INCONCLUSIVE` counts grouped by reason;
6. Conclusion and limitations;
- Appendix A: how the reported numbers are calculated (levels and reference
  populations, reference statistics, acceptance ranges, deviation and point
  severity, level roll-up, overall verdict). Its constants are imported from
  `analysis.comparator`.

The client report (`<name>_CLIENT.docx`) is a summary only: verdict, reason,
coverage, level table and the limitations; no flagged points, figure or
appendix. The JSON `excel_table`, the CSV columns and the scoring are not
affected by the layout. Raw tracking reports still use `NSIReportformat`.

## Runner entry points and output

### `run_all_analyses(master_df, output_dir, file_report=None)`

This is the normal all-in-one entry point. It validates the input, creates the
output directories, saves one shared copy of the master dataset and optional
ingestion report, calculates the device summary once for reuse, runs all
three analyses, and finally generates the comparator configuration.

The resulting folder layout is:

```text
<output_dir>/
├── Input_files/
│   ├── master_dataset.csv
│   └── input_files.csv              # when a file report was supplied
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

It returns a dictionary with output paths, per-analysis results, generated CSV
and plot paths, directory paths, and the comparator-config path.

### `run_analysis(master_df, analysis, output_dir, file_report=None)`

This lower-level entry point runs one of the three named analyses. An unknown
analysis name raises `ValueError`. It writes the shared master dataset and
optional file report directly into `output_dir`; the selected analysis's
statistics, ranges, and plots are also written using that directory as the
default output location. Its plots go under `visualizations/` (plural), while
the all-analyses entry point explicitly uses `visualization/` (singular). If
Device-Variability Analysis is run without a precomputed device summary, the
runner also writes the intermediate device-level statistics and ranges. This
single-analysis entry point does not generate the comparator configuration.
The UI normally uses `run_all_analyses()` instead.

The runner validates that the master dataset is non-empty and contains at
least one phase-summary row. It does not enforce the UI's rule against
re-using an existing run folder; the UI checks that before calling the
runner.

## Important boundaries

- The package consumes already-exported measurements; it does not extract
  cycles or positions from video.
- `Phase Summary` and `Cycle Detail` are analyzed separately. Detail rows can
  contribute cycle start/end statistics; they are not treated as summary
  events.
- `All Vibrations` is an additional aggregate, not a replacement for
  vibration-specific rows.
- Device variability summarizes per-device means and within-device
  variability measures so that devices with different event counts are not
  weighted by those event counts.
- Range tables add statistical boundaries; they do not set clinical or
  operational acceptance criteria.
- Comparator configuration is generated from known-good reference data.
  Normalized deviation classifications describe statistical distance and are
  not validated final pass/fail criteria.
