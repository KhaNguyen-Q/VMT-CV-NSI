# Workflow Cleanup Candidates

## Scope and method

This is a workflow-focused review of the paths for video tracking and zeroing,
tracked-CSV export, baseline/compare loading, phase detection, and comparison
report export. It also notes candidate functionality that cannot currently be
selected from the application UI. These are candidates for human review, not
claims that items are safe to remove. No application code was changed.

## Candidates

### 1. Repeated position-series preparation during range CSV export

**Confidence: High (redundant work); limited to range export performance**

[`range_csv_export.py`](app/windows/range_csv_export.py#L72) converts a
baseline series to millimeters and filters non-finite samples in
`_position_series_mm`. `_phase_mean_position_mm` does this once to calculate a
phase mean, but cycle construction repeatedly calls
`_phase_relative_position_mm` for peak timestamps; each call reaches
`_baseline_position_mm` and rebuilds the same converted/filtered arrays before
interpolating. This repeats preparation for the same series and phase.

Consider preparing the valid time/position arrays once per export (or phase)
and reusing them for the phase mean and peak interpolation. Preserve the
millimeter-first/pixel-fallback behavior and current interpolation semantics.

### 2. Three synchronized copies of tracked points for plotting

**Confidence: Medium**

[`AppWindow.update_graph`](app/windows/app_window.py#L538) appends each
sample to `data_points`, `_plot_t`, and `_plot_y`. The latter two are exact
time and position projections of `data_points`; they are cleared at video
start and rebuilt from `data_points` after zeroing in
[`zero_position_to_mean`](app/windows/app_window.py#L715). The plot reads
the parallel lists in [`_refresh_position_plot`](app/windows/app_window.py#L548).

This appears to duplicate retained sample storage and introduces an invariant
that all three collections must remain aligned. Consider deriving plot inputs
from the canonical points, or retaining only a plot cache if profiling shows
the separate lists are materially beneficial.

### 3. Peak-to-peak CSV transform helper has no in-repository callers

**Confidence: Medium (repository-local dead-code candidate)**

[`transform_peak_to_peak_csv`](app/utils/utils.py#L258) reads a tracking
CSV, calls `find_peak_to_peak_extrema`, then calls `write_peak_to_peak_csv`.
The helper is defined but a repository search found no caller. The live
peak-to-peak UI path in
[`show_peak_to_peak`](app/windows/app_window.py#L967) invokes those same
lower-level functions directly; comparison loading also detects extrema from
tracking data in [`_detected_extrema`](app/windows/compare_window.py#L181).

If no external scripts or downstream consumers import this helper, it may be
removable. Check external use and confirm whether its file-reading behavior
is still a supported convenience before deleting it.

### 4. Cycle-count filtering is repeated after the extrema are already filtered

**Confidence: Low (small local simplification)**

[`_peak_to_peak_stats`](app/windows/report_export.py#L33) builds a
time-bounded list of top/bottom extrema, then calls `tagged_cycle_count` at
[`report_export.py`](app/windows/report_export.py#L69), which filters the
extrema again to count the same top/bottom labels. Likewise,
[`_range_cycle_records`](app/windows/range_csv_export.py#L108) builds
`range_extrema` and top/bottom lists, then calls `tagged_cycle_count` on the
unfiltered input at
[`range_csv_export.py`](app/windows/range_csv_export.py#L117).

The shared helper is also used by phase detection, so it remains useful as a
single source of behavior. The repeated scan could instead count the already
filtered rows locally, provided inclusive boundaries and `min(top, bottom)`
semantics remain identical.

### 5. Conditional duplicate tracking-CSV artifact from Estimate and Export CSV

**Confidence: Low; workflow-dependent output, not duplicated serializer code**

[`fit_data_point`](app/windows/app_window.py#L777) automatically saves the
current points as `estimate_<axis>.csv`; the explicit
[`export_csv`](app/windows/app_window.py#L898) action saves the same
tracked-series schema under a user-selected name. Both use the shared
[`VideoThread.save_timeseries_csv`](app/processing/video_thread.py#L389),
so the file-writing implementation is already centralized.

If a user runs Estimate and then explicitly exports an unchanged series, the
two files may be redundant deliverables. In the stated workflow, zeroing
changes the data and invalidates the fit, so the two exports can also contain
different values. Review whether Estimate needs its automatic CSV side effect;
do not remove it without checking users' reliance on that saved estimate.

## Not directly accessible through the current application UI

These are useful comparison points when judging redundancy: they have no
current user-facing route in the normal application, even if a code path or
programmatic caller exists.

### 6. Edge and circle detection modes have no current UI selection

**Confidence: High (not selectable in current UI); removal confidence: Low**

[`AppWindow`](app/windows/app_window.py#L119) initializes
`selected_mask_option` to `"Tip Color (Red/Blue)"` and passes it to
[`VideoThread`](app/windows/app_window.py#L645). A repository search found no
other assignment or UI control for that option. [`VideoThread._detect`](app/processing/video_thread.py#L203)
contains branches for `"Edge Detection"` and circle detection, but those
branches cannot be selected through the current AppWindow UI.

`ImageProcessor.get_edges` and `get_best_circle` are therefore not reachable
through normal user interaction in the current app. The public
[`get_circles`](app/processing/detector.py#L319) wrapper has no in-repository
caller at all; the conditional thread branch calls `get_best_circle` instead.
Keep or remove these only after checking whether the modes are planned for a
future UI or used by external code.

### 7. Tracking-CSV-to-peak-to-peak convenience transform has no UI route

This is the same uncalled helper noted in Candidate 3, viewed from UI
accessibility: [`transform_peak_to_peak_csv`](app/utils/utils.py#L258) has no
in-repository call site and no button/action invokes it. The app's
[`show_peak_to_peak`](app/windows/app_window.py#L967) independently performs
the extrema detection and CSV writing, so users can obtain peak-to-peak CSV
through the UI without calling this helper.

## Checked but not flagged

- The FSM and Signals phase detectors are distinct user-selectable detection
  methods, not obvious duplicate implementations.
- The internal and client DOCX reports share formatting code but differ in
  audience/content. The export path also writes JSON (and, for range exports,
  CSV) alongside DOCX; those are distinct output formats rather than duplicate
  copies of one output.
- The direct tracked-series CSV and phase-range CSV have different schemas and
  purposes; they should not be consolidated solely because both are CSV files.
