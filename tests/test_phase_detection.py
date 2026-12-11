import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app.automation.phase_detector import (
    PhaseDetectionResult,
    detect_phase_ranges,
    detect_phase_ranges_with_auto_refinement,
)
from app.automation.detection_profiles import (
    TreatmentProfile,
    default_treatment_profiles,
    load_treatment_profiles,
    save_treatment_profiles,
)
from app.automation.phase_state_machine import (
    DetectionState,
    PhaseDetectionStateMachine,
    PhaseDetectionConfig,
)
from app.automation.signal_features import (
    CycleFeature,
    NoiseProfile,
    QuietInterval,
    find_energy_decay_interval,
    resample_extrema_signal,
)
from app.utils.utils import find_peak_to_peak_extrema
from app.windows.range_csv_export import tagged_cycle_count

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_CSV = PROJECT_ROOT / "data" / "csv"

# Legacy local-only recordings. They were never committed (0.4csv.csv,
# 0.4secondrun.csv) or were removed from the repo (Baseline*.csv in ccd0fd9,
# Testprofileoutputcsv/T1test.csv in 841b874). The tests that use them run
# only when a developer has the file locally and skip otherwise.
LEGACY_BASELINE_1_1 = DATA_CSV / "Baseline1.1.csv"
LEGACY_BASELINE_0_7 = DATA_CSV / "Baseline0.7.csv"
LEGACY_T1_TEST = DATA_CSV / "Testprofileoutputcsv" / "T1test.csv"

# Committed raw tracking CSVs.
COMMITTED_C2_24023 = DATA_CSV / "C2_csvData" / "24023-C2Left-13_11_2026.csv"
COMMITTED_T1_24016 = DATA_CSV / "T1_csvData" / "24016-T1Left-27_11_2026-240FPS.csv"


def _load_tracking_csv(path, position_column="y_px"):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    times = np.asarray([float(row["time_s"]) for row in rows])
    positions = np.asarray([float(row[position_column]) for row in rows])
    return times, positions


def _recording_with_vibration(start_s=1.0, noise_seed=4):
    sample_rate = 100.0
    times = np.arange(0.0, 10.0, 1.0 / sample_rate)
    rng = np.random.default_rng(noise_seed)
    positions = rng.normal(0.0, 0.002, times.size)

    phase1 = (times >= start_s) & (times < start_s + 2.0)
    phase1_time = times[phase1] - start_s
    positions[phase1] += 0.5 * np.sin(2.0 * np.pi * 2.0 * phase1_time)

    phase2 = (times >= start_s + 2.0) & (times < start_s + 4.0)
    phase2_time = times[phase2] - start_s - 2.0
    phase = 2.0 * np.pi * (2.0 * phase2_time + 0.4 * phase2_time**2)
    envelope = np.minimum(0.5 + 0.2 * phase2_time, 0.9) * np.exp(
        -1.6 * np.maximum(phase2_time - 1.0, 0.0)
    )
    positions[phase2] += envelope * np.sin(phase)
    return times, positions


def _add_vibration(positions, times, start_s):
    phase1 = (times >= start_s) & (times < start_s + 2.0)
    phase1_time = times[phase1] - start_s
    positions[phase1] += 0.5 * np.sin(2.0 * np.pi * 2.0 * phase1_time)

    phase2 = (times >= start_s + 2.0) & (times < start_s + 4.0)
    phase2_time = times[phase2] - start_s - 2.0
    phase = 2.0 * np.pi * (2.0 * phase2_time + 0.4 * phase2_time**2)
    envelope = np.minimum(0.5 + 0.2 * phase2_time, 0.9) * np.exp(
        -1.6 * np.maximum(phase2_time - 1.0, 0.0)
    )
    positions[phase2] += envelope * np.sin(phase)


class PhaseDetectionTests(unittest.TestCase):
    def test_auto_refinement_selects_candidate_with_eleven_tagged_cycles(self):
        profiles = default_treatment_profiles()
        auto_profile = next(
            profile for profile in profiles if profile.name == "Auto Detect"
        )
        extrema = [
            {"time_s": float(index), "label": label}
            for index in range(1, 12)
            for label in ("top", "bottom")
        ]

        def fake_detect(
            times,
            positions,
            config=None,
            profile=None,
            profiles=None,
            method="FSM",
        ):
            resolved = next(
                item
                for item in profiles
                if item.expected_amplitude_category == "0.4 mm"
            )
            target_met = abs(resolved.frequency_increase_ratio - 1.125) < 1e-9
            return PhaseDetectionResult(
                phase_ranges=[
                    {
                        "label": "Phase 1",
                        "start_s": 0.0,
                        "end_s": 11.5 if target_met else 10.5,
                    }
                ],
                events=[{"event": 1}],
                candidate_regions=[],
                noise_profile={},
                cycle_count=0,
                diagnostics=[],
                profile_metadata={
                    "selected_profile": "Auto Detect",
                    "resolved_profile": resolved.name,
                    "expected_amplitude_category": "0.4 mm",
                    "parameters_used": {},
                    "detection_confidence": 0.8,
                },
            )

        with patch(
            "app.automation.phase_detector.detect_phase_ranges",
            side_effect=fake_detect,
        ) as detector:
            result = detect_phase_ranges_with_auto_refinement(
                np.asarray([0.0, 1.0]),
                np.asarray([0.0, 1.0]),
                extrema,
                profile=auto_profile,
                profiles=profiles,
            )

        self.assertGreaterEqual(detector.call_count, 2)
        self.assertEqual(
            result.profile_metadata["auto_refinement"]["tagged_phase1_counts"],
            [11],
        )
        self.assertTrue(
            result.profile_metadata["auto_refinement"]["all_phase1_have_11"]
        )
        self.assertEqual(
            result.profile_metadata["auto_refinement"]["status"], "target_met"
        )

    def test_auto_refinement_trials_other_configured_profiles(self):
        profiles = [
            TreatmentProfile.from_dict(
                {**item.to_dict(), "name": "Main"}
            )
            if item.name == "0.7 mm"
            else item
            for item in default_treatment_profiles()
        ]
        auto_profile = next(
            profile for profile in profiles if profile.name == "Auto Detect"
        )
        extrema = [
            {"time_s": float(index), "label": label}
            for index in range(1, 12)
            for label in ("top", "bottom")
        ]

        def fake_detect(
            times,
            positions,
            config=None,
            profile=None,
            profiles=None,
            method="FSM",
        ):
            resolved = next(
                item
                for item in profiles
                if item.expected_amplitude_category == "1.1 mm"
            )
            target_met = resolved.name == "Main"
            phase1_ends = (
                [11.5, 11.5] if target_met else [10.5, 9.5]
            )
            return PhaseDetectionResult(
                phase_ranges=[
                    {
                        "label": "Phase 1",
                        "start_s": 0.0,
                        "end_s": end_s,
                    }
                    for end_s in phase1_ends
                ],
                events=[{"event": 1}, {"event": 2}],
                candidate_regions=[],
                noise_profile={},
                cycle_count=0,
                diagnostics=[],
                profile_metadata={
                    "selected_profile": "Auto Detect",
                    "resolved_profile": resolved.name,
                    "expected_amplitude_category": "1.1 mm",
                    "parameters_used": {},
                    "detection_confidence": 0.8,
                },
            )

        with patch(
            "app.automation.phase_detector.detect_phase_ranges",
            side_effect=fake_detect,
        ) as detector:
            result = detect_phase_ranges_with_auto_refinement(
                np.asarray([0.0, 1.0]),
                np.asarray([0.0, 1.0]),
                extrema,
                profile=auto_profile,
                profiles=profiles,
            )

        self.assertGreater(detector.call_count, 1)
        self.assertEqual(result.profile_metadata["resolved_profile"], "Main")
        self.assertEqual(
            result.profile_metadata["auto_refinement"]["tagged_phase1_counts"],
            [11, 11],
        )
        self.assertTrue(
            result.profile_metadata["auto_refinement"]["all_phase1_have_11"]
        )

    def test_auto_refinement_aligns_boundaries_to_stable_tagged_extrema(self):
        profiles = default_treatment_profiles()
        auto_profile = next(
            profile for profile in profiles if profile.name == "Auto Detect"
        )
        period = 1.0 / 15.0
        extrema = []
        for index in range(11):
            bottom_time = 0.5 + index * period
            extrema.extend(
                [
                    {
                        "time_s": bottom_time,
                        "position_px": -5.0,
                        "label": "bottom",
                    },
                    {
                        "time_s": bottom_time + period / 2.0,
                        "position_px": 5.0,
                        "label": "top",
                    },
                ]
            )
        phase1_start = extrema[1]["time_s"]
        phase1_end = extrema[-1]["time_s"] - 1.0 / 240.0

        def fake_detect(
            times,
            positions,
            config=None,
            profile=None,
            profiles=None,
            method="FSM",
        ):
            resolved = next(item for item in profiles if item.name == "0.4 mm")
            return PhaseDetectionResult(
                phase_ranges=[
                    {"label": "Phase 1", "start_s": phase1_start, "end_s": phase1_end},
                    {"label": "Phase 2", "start_s": phase1_end, "end_s": 1.3},
                    {"label": "Phase 3", "start_s": 1.3, "end_s": 1.6},
                ],
                events=[
                    {
                        "event": 1,
                        "vibration_start_s": phase1_start,
                        "phase2_start_s": phase1_end,
                        "vibration_end_s": phase1_end,
                        "phase3_end_s": 1.6,
                        "total_duration_s": phase1_end - phase1_start,
                        "phase1_frequency_hz": 15.0,
                        "phase1_baseline_frequency_hz": 15.0,
                    }
                ],
                candidate_regions=[],
                noise_profile={},
                cycle_count=0,
                diagnostics=[],
                profile_metadata={
                    "selected_profile": "Auto Detect",
                    "resolved_profile": resolved.name,
                    "expected_amplitude_category": "0.4 mm",
                    "parameters_used": {},
                    "detection_confidence": 0.8,
                },
            )

        sample_times = np.arange(0.0, 1.8, 1.0 / 240.0)
        with patch(
            "app.automation.phase_detector.detect_phase_ranges",
            side_effect=fake_detect,
        ) as detector:
            result = detect_phase_ranges_with_auto_refinement(
                sample_times,
                np.zeros(sample_times.size),
                extrema,
                profile=auto_profile,
                profiles=profiles,
            )

        self.assertEqual(detector.call_count, 1)
        self.assertEqual(
            result.profile_metadata["auto_refinement"]["tagged_phase1_counts"],
            [11],
        )
        phase1, phase2 = result.phase_ranges[:2]
        self.assertAlmostEqual(phase1["start_s"], 0.5)
        self.assertAlmostEqual(phase1["end_s"], extrema[-1]["time_s"])
        self.assertEqual(phase2["start_s"], phase1["end_s"])
        self.assertTrue(
            result.profile_metadata["phase1_boundary_refinement"]["events"][0][
                "adjusted"
            ]
        )

    def test_auto_refinement_returns_best_candidate_at_time_limit(self):
        profiles = default_treatment_profiles()
        auto_profile = next(
            profile for profile in profiles if profile.name == "Auto Detect"
        )
        extrema = [
            {"time_s": float(index), "label": label}
            for index in range(1, 12)
            for label in ("top", "bottom")
        ]
        detect_calls = 0

        def fake_detect(
            times,
            positions,
            config=None,
            profile=None,
            profiles=None,
            method="FSM",
        ):
            nonlocal detect_calls
            detect_calls += 1
            resolved = next(
                item
                for item in profiles
                if item.expected_amplitude_category == "1.1 mm"
            )
            phase1_ends = (
                [10.5, 9.5] if detect_calls == 1 else [11.5, 9.5]
            )
            return PhaseDetectionResult(
                phase_ranges=[
                    {
                        "label": "Phase 1",
                        "start_s": 0.0,
                        "end_s": end_s,
                    }
                    for end_s in phase1_ends
                ],
                events=[{"event": 1}, {"event": 2}],
                candidate_regions=[],
                noise_profile={},
                cycle_count=0,
                diagnostics=[],
                profile_metadata={
                    "selected_profile": "Auto Detect",
                    "resolved_profile": resolved.name,
                    "expected_amplitude_category": "1.1 mm",
                    "parameters_used": {},
                    "detection_confidence": 0.8,
                },
            )

        with patch(
            "app.automation.phase_detector.detect_phase_ranges",
            side_effect=fake_detect,
        ) as detector:
            with patch(
                "app.automation.phase_detector._AUTO_REFINEMENT_MAX_SECONDS",
                6.0,
            ):
                with patch(
                    "app.automation.phase_detector.time.monotonic",
                    side_effect=lambda: (
                        100.0 if detector.call_count <= 1 else 106.0
                    ),
                ):
                    result = detect_phase_ranges_with_auto_refinement(
                        np.asarray([0.0, 1.0]),
                        np.asarray([0.0, 1.0]),
                        extrema,
                        profile=auto_profile,
                        profiles=profiles,
                    )

        self.assertEqual(detector.call_count, 2)
        self.assertEqual(
            result.profile_metadata["auto_refinement"]["tagged_phase1_counts"],
            [11, 9],
        )
        self.assertTrue(
            result.profile_metadata["auto_refinement"]["time_limit_reached"]
        )

    @unittest.skipUnless(
        LEGACY_BASELINE_1_1.is_file(),
        "Requires local fixture data/csv/Baseline1.1.csv",
    )
    def test_auto_refinement_improves_tagged_cycle_score_on_sample(self):
        times, positions = _load_tracking_csv(LEGACY_BASELINE_1_1)
        extrema = find_peak_to_peak_extrema(times, positions)
        profiles = default_treatment_profiles()
        auto_profile = next(
            profile for profile in profiles if profile.name == "Auto Detect"
        )

        initial = detect_phase_ranges(
            times,
            positions,
            profile=auto_profile,
            profiles=profiles,
        )
        initial_counts = [
            tagged_cycle_count(extrema, phase["start_s"], phase["end_s"])
            for phase in initial.phase_ranges
            if phase["label"] == "Phase 1"
        ]
        result = detect_phase_ranges_with_auto_refinement(
            times,
            positions,
            extrema,
            profile=auto_profile,
            profiles=profiles,
        )

        self.assertEqual(len(result.events), len(initial.events))
        self.assertGreater(
            result.profile_metadata["auto_refinement"]["exact_11_count"],
            sum(count == 11 for count in initial_counts),
        )

    def test_auto_profile_detects_low_and_high_amplitude_baseline_files(self):
        expected = {
            "0.4csv.csv": ("0.4 mm", 4),
            "Baseline0.7.csv": ("0.7 mm", 6),
            "Baseline1.1.csv": ("1.1 mm", 4),
        }
        for filename, (category, expected_event_count) in expected.items():
            with self.subTest(filename=filename):
                recording_path = DATA_CSV / filename
                if not recording_path.is_file():
                    self.skipTest(f"Requires local fixture data/csv/{filename}")
                times, positions = _load_tracking_csv(recording_path)

                result = detect_phase_ranges(times, positions)

                self.assertEqual(len(result.events), expected_event_count)
                self.assertTrue(result.candidate_regions)
                self.assertEqual(
                    result.profile_metadata["expected_amplitude_category"],
                    category,
                )
                self.assertEqual(len(result.phase_ranges), expected_event_count * 3)
                self.assertTrue(result.diagnostics)
                self.assertIn("candidate_cycles", result.diagnostics[0])
                self.assertIn("frequency_stability", result.diagnostics[0])
                self.assertIn("amplitude_stability", result.diagnostics[0])
                self.assertIn("rms_energy", result.diagnostics[0])
                self.assertIn("signal_to_noise_ratio", result.diagnostics[0])
                self.assertIn("rejection_reasons", result.diagnostics[0])

    def test_auto_detect_ignores_weak_prelude_before_first_vibration(self):
        times = np.arange(0.0, 11.0, 0.01)
        rng = np.random.default_rng(42)
        positions = rng.normal(0.0, 0.002, times.size)
        prelude = (times >= 0.1) & (times < 3.5)
        positions[prelude] += 0.015 * np.sin(
            2.0 * np.pi * 2.0 * (times[prelude] - 0.1)
        )
        _add_vibration(positions, times, 3.5)
        extrema = find_peak_to_peak_extrema(times, positions)

        result = detect_phase_ranges_with_auto_refinement(
            times,
            positions,
            extrema,
        )

        self.assertTrue(result.events)
        self.assertAlmostEqual(
            result.events[0]["vibration_start_s"],
            3.5,
            delta=0.15,
        )
        self.assertAlmostEqual(
            result.phase_ranges[0]["start_s"],
            3.5,
            delta=0.15,
        )

    @unittest.skipUnless(
        (DATA_CSV / "0.4secondrun.csv").is_file(),
        "Requires local fixture data/csv/0.4secondrun.csv",
    )
    def test_auto_profile_detects_tagged_extrema_csv(self):
        times, positions = _load_tracking_csv(
            DATA_CSV / "0.4secondrun.csv", position_column="position_px"
        )

        uniform_times, uniform_positions = resample_extrema_signal(times, positions)
        result = detect_phase_ranges(uniform_times, uniform_positions)

        self.assertEqual(len(result.events), 4)
        self.assertEqual(len(result.phase_ranges), 12)
        self.assertEqual(
            result.profile_metadata["expected_amplitude_category"], "0.4 mm"
        )

    def test_user_selected_profile_changes_qualification_parameters(self):
        profiles = default_treatment_profiles()
        selected = next(profile for profile in profiles if profile.name == "0.4 mm")
        times, positions = _recording_with_vibration()

        result = detect_phase_ranges(
            times,
            positions,
            profile=selected,
            profiles=profiles,
        )

        self.assertEqual(
            result.profile_metadata["detection_mode"],
            "User-selected treatment profile",
        )
        self.assertEqual(result.profile_metadata["selected_profile"], "0.4 mm")
        self.assertEqual(
            result.profile_metadata["parameters_used"]["minimum_candidate_cycles"],
            selected.min_cycles,
        )
        self.assertTrue(result.events)

    def test_profile_library_round_trips_user_defined_names(self):
        profiles = default_treatment_profiles()
        custom = TreatmentProfile.from_dict(
            {
                **profiles[1].to_dict(),
                "name": "Customer Calibration",
                "expected_amplitude_category": "0.4 mm",
            }
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "profiles.json"
            save_treatment_profiles(path, [profiles[0], custom])
            loaded = load_treatment_profiles(path)

        self.assertEqual(
            [profile.name for profile in loaded],
            ["Auto Detect", "Customer Calibration"],
        )

    @unittest.skipUnless(
        LEGACY_BASELINE_1_1.is_file(),
        "Requires local fixture data/csv/Baseline1.1.csv",
    )
    def test_detects_initial_and_terminal_events_in_baseline_recording(self):
        times, positions = _load_tracking_csv(LEGACY_BASELINE_1_1)

        result = detect_phase_ranges(times, positions)

        self.assertEqual(len(result.events), 4)
        self.assertEqual(
            [phase["label"] for phase in result.phase_ranges],
            ["Phase 1", "Phase 2", "Phase 3"] * 4,
        )
        self.assertAlmostEqual(result.events[0]["vibration_start_s"], 1.288, delta=0.1)
        self.assertAlmostEqual(result.events[-1]["vibration_start_s"], 7.771, delta=0.1)
        self.assertAlmostEqual(result.events[-1]["phase3_end_s"], times[-1])

    @unittest.skipUnless(
        LEGACY_T1_TEST.is_file(),
        "Requires local fixture data/csv/Testprofileoutputcsv/T1test.csv",
    )
    def test_fsm_restores_frequency_threshold_transition_on_t1(self):
        times, positions = _load_tracking_csv(LEGACY_T1_TEST)

        result = detect_phase_ranges(times, positions)

        self.assertAlmostEqual(
            result.events[0]["vibration_start_s"], 1.1106, delta=0.02
        )
        self.assertAlmostEqual(
            result.events[0]["phase2_start_s"], 2.3014, delta=0.02
        )
        extrema = find_peak_to_peak_extrema(times, positions)
        old_cycle_count = tagged_cycle_count(
            extrema, result.phase_ranges[0]["start_s"], 2.3014316860465116
        )
        detected_cycle_count = tagged_cycle_count(
            extrema,
            result.phase_ranges[0]["start_s"],
            result.phase_ranges[0]["end_s"],
        )
        self.assertEqual(old_cycle_count, 38)
        self.assertEqual(detected_cycle_count, 38)
        self.assertEqual(result.profile_metadata["detection_method"], "FSM")

    def test_fsm_splits_c2_events_at_short_quiet_rest_intervals(self):
        # C2-leftflashv2.csv was never committed. 24023 C2 reproduces every
        # expected value below (first start 2.2366 s, Phase 2 start 2.9026 s).
        times, positions = _load_tracking_csv(COMMITTED_C2_24023)

        result = detect_phase_ranges(times, positions, method="FSM")

        self.assertEqual(len(result.events), 5)
        self.assertEqual(len(result.phase_ranges), 15)
        self.assertAlmostEqual(result.events[0]["vibration_start_s"], 2.237, delta=0.03)
        self.assertAlmostEqual(result.events[0]["phase2_start_s"], 2.903, delta=0.05)
        self.assertEqual(result.events[0]["phase1_cycles"], 11)
        for event in result.events:
            self.assertLess(
                event["phase3_start_s"] - event["phase2_start_s"],
                1.2,
            )
            self.assertGreater(
                event["phase3_start_s"], event["phase2_start_s"]
            )
        self.assertEqual(
            [phase["label"] for phase in result.phase_ranges],
            ["Phase 1", "Phase 2", "Phase 3"] * 5,
        )

    @unittest.skipUnless(
        LEGACY_T1_TEST.is_file(),
        "Requires local fixture data/csv/Testprofileoutputcsv/T1test.csv",
    )
    def test_signals_method_uses_trends_and_energy_decay_on_t1(self):
        times, positions = _load_tracking_csv(LEGACY_T1_TEST)

        result = detect_phase_ranges(times, positions, method="Signals")

        self.assertEqual(result.profile_metadata["detection_method"], "Signals")
        self.assertEqual(len(result.events), 2)
        self.assertAlmostEqual(result.events[0]["vibration_start_s"], 1.1106, delta=0.02)
        self.assertAlmostEqual(result.events[0]["phase2_start_s"], 1.8634, delta=0.1)
        self.assertGreater(result.events[0]["phase3_start_s"], 2.3)
        trend_diagnostics = [
            diagnostic
            for diagnostic in result.diagnostics
            if "frequency_slope" in diagnostic
        ]
        self.assertTrue(trend_diagnostics)
        for field in (
            "frequency_slope",
            "frequency_cv",
            "rolling_frequency_ratio",
            "amplitude_slope",
            "amplitude_cv",
            "energy_slope",
            "transition_score",
            "phase1_confidence",
            "phase2_confidence",
            "phase3_confidence",
        ):
            self.assertIn(field, trend_diagnostics[0])

    @unittest.skipUnless(
        LEGACY_BASELINE_0_7.is_file(),
        "Requires local fixture data/csv/Baseline0.7.csv",
    )
    def test_signals_method_detects_repeated_events_in_one_candidate_region(self):
        times, positions = _load_tracking_csv(LEGACY_BASELINE_0_7)

        result = detect_phase_ranges(times, positions, method="Signals")

        self.assertEqual(len(result.candidate_regions), 1)
        self.assertEqual(len(result.events), 6)
        self.assertEqual(len(result.phase_ranges), 18)

    def test_fsm_detects_eleven_cycle_phase_one_on_committed_t1(self):
        times, positions = _load_tracking_csv(COMMITTED_T1_24016)

        result = detect_phase_ranges(times, positions, method="FSM")

        self.assertEqual(result.profile_metadata["detection_method"], "FSM")
        self.assertEqual(len(result.events), 5)
        self.assertEqual(
            [phase["label"] for phase in result.phase_ranges],
            ["Phase 1", "Phase 2", "Phase 3"] * 5,
        )
        self.assertAlmostEqual(
            result.events[0]["vibration_start_s"], 2.136, delta=0.02
        )
        self.assertAlmostEqual(
            result.events[0]["phase2_start_s"], 2.813, delta=0.02
        )
        extrema = find_peak_to_peak_extrema(times, positions)
        phase1_ranges = [
            phase for phase in result.phase_ranges if phase["label"] == "Phase 1"
        ]
        self.assertEqual(
            [
                tagged_cycle_count(extrema, phase["start_s"], phase["end_s"])
                for phase in phase1_ranges
            ],
            [11, 11, 11, 11, 11],
        )

    def test_signals_method_uses_trends_and_energy_decay_on_committed_t1(self):
        times, positions = _load_tracking_csv(COMMITTED_T1_24016)

        result = detect_phase_ranges(times, positions, method="Signals")

        self.assertEqual(result.profile_metadata["detection_method"], "Signals")
        self.assertEqual(len(result.events), 5)
        self.assertEqual(len(result.phase_ranges), 15)
        self.assertEqual(
            [phase["label"] for phase in result.phase_ranges],
            ["Phase 1", "Phase 2", "Phase 3"] * 5,
        )
        self.assertAlmostEqual(
            result.events[0]["vibration_start_s"], 2.136, delta=0.02
        )
        self.assertAlmostEqual(
            result.events[0]["phase2_start_s"], 2.625, delta=0.1
        )
        for event in result.events:
            self.assertLess(event["vibration_start_s"], event["phase2_start_s"])
            self.assertLess(event["phase2_start_s"], event["phase3_start_s"])
            self.assertLess(event["phase3_start_s"], event["phase3_end_s"])
        trend_diagnostics = [
            diagnostic
            for diagnostic in result.diagnostics
            if "frequency_slope" in diagnostic
        ]
        self.assertTrue(trend_diagnostics)
        for field in (
            "frequency_slope",
            "frequency_cv",
            "rolling_frequency_ratio",
            "amplitude_slope",
            "amplitude_cv",
            "energy_slope",
            "transition_score",
            "phase1_confidence",
            "phase2_confidence",
            "phase3_confidence",
        ):
            self.assertIn(field, trend_diagnostics[0])

    def test_unknown_detection_method_is_rejected(self):
        times, positions = _recording_with_vibration()

        with self.assertRaisesRegex(ValueError, "Detection method"):
            detect_phase_ranges(times, positions, method="Other")

    def test_first_candidate_can_qualify_at_the_recording_start(self):
        machine = PhaseDetectionStateMachine(
            NoiseProfile(
                rms=1.0,
                peak_to_peak=8.0,
                standard_deviation=1.0,
                average_frequency_hz=0.0,
            ),
            PhaseDetectionConfig(),
        )
        for index in range(5):
            start = 0.5 + index * 0.1
            machine.process_cycle(
                CycleFeature(
                    start_s=start,
                    end_s=start + 0.1,
                    frequency_hz=10.0,
                    amplitude=18.0,
                    rms=6.0,
                    periodicity_strength=1.0,
                )
            )

        self.assertEqual(machine.state, DetectionState.PHASE_1)
        self.assertEqual(machine.current_event.start_s, 0.5)

    def test_terminal_quiet_tail_finalizes_phase_three(self):
        machine = PhaseDetectionStateMachine(
            NoiseProfile(
                rms=1.0,
                peak_to_peak=4.0,
                standard_deviation=1.0,
                average_frequency_hz=0.0,
            ),
            PhaseDetectionConfig(),
        )
        cycles = [
            CycleFeature(
                start_s=1.0 + index * 0.5,
                end_s=1.5 + index * 0.5,
                frequency_hz=2.0,
                amplitude=10.0,
                rms=7.0,
                periodicity_strength=1.0,
            )
            for index in range(5)
        ]
        cycles.extend(
            CycleFeature(
                start_s=3.5 + index / 3.0,
                end_s=3.5 + (index + 1) / 3.0,
                frequency_hz=3.0,
                amplitude=10.0,
                rms=7.0,
                periodicity_strength=1.0,
            )
            for index in range(3)
        )
        for cycle in cycles:
            machine.process_cycle(cycle)

        terminal_rest = QuietInterval(start_s=4.5, end_s=4.8)
        machine.process_quiet_interval(terminal_rest)
        events = machine.finish(4.9, terminal_quiet_interval=terminal_rest)

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].phase3_start_s, 4.5)
        self.assertEqual(events[0].end_s, 4.9)
        self.assertEqual(machine.state, DetectionState.PHASE_3)

    def test_energy_decay_finds_a_rest_relative_to_phase_two_energy(self):
        sample_rate = 100.0
        times = np.arange(0.0, 3.0, 1.0 / sample_rate)
        positions = np.zeros_like(times)
        phase2 = (times >= 0.5) & (times < 1.5)
        positions[phase2] = 5.0 * np.sin(
            2.0 * np.pi * 12.0 * (times[phase2] - 0.5)
        )
        rest = times >= 1.5
        positions[rest] = 0.5 * np.sin(
            2.0 * np.pi * 12.0 * (times[rest] - 1.5)
        )
        noise = NoiseProfile(
            rms=0.1,
            peak_to_peak=0.4,
            standard_deviation=0.1,
            average_frequency_hz=0.0,
        )

        interval = find_energy_decay_interval(
            times,
            positions,
            noise,
            phase2_start_s=0.5,
            minimum_duration=0.3,
        )

        self.assertIsNotNone(interval)
        self.assertAlmostEqual(interval.start_s, 1.5, delta=0.1)
        self.assertGreaterEqual(interval.end_s - interval.start_s, 0.3)

    def test_detects_compatible_phase_ranges_for_report_workflow(self):
        times, positions = _recording_with_vibration()

        result = detect_phase_ranges(times, positions)

        self.assertEqual(
            [phase["label"] for phase in result.phase_ranges],
            ["Phase 1", "Phase 2", "Phase 3"],
        )
        self.assertTrue(all(phase["smooth"] is False for phase in result.phase_ranges))
        self.assertTrue(all(phase["expected_cycles"] == 0 for phase in result.phase_ranges))
        self.assertAlmostEqual(result.phase_ranges[0]["start_s"], 1.12, delta=0.15)
        self.assertGreater(
            result.phase_ranges[0]["end_s"], result.phase_ranges[0]["start_s"]
        )
        self.assertGreater(
            result.phase_ranges[1]["end_s"], result.phase_ranges[1]["start_s"]
        )
        self.assertAlmostEqual(result.phase_ranges[2]["end_s"], times[-1], places=2)
        self.assertEqual(len(result.events), 1)
        self.assertGreater(result.events[0]["phase2_start_s"], result.events[0]["vibration_start_s"])
        self.assertGreater(result.events[0]["phase3_start_s"], result.events[0]["phase2_start_s"])
        self.assertAlmostEqual(
            result.events[0]["total_duration_s"],
            result.events[0]["vibration_end_s"]
            - result.events[0]["vibration_start_s"],
        )

    def test_detects_repeated_events_without_overlapping_phase_ranges(self):
        sample_rate = 100.0
        times = np.arange(0.0, 17.0, 1.0 / sample_rate)
        rng = np.random.default_rng(4)
        positions = rng.normal(0.0, 0.002, times.size)
        _add_vibration(positions, times, 1.0)
        _add_vibration(positions, times, 9.0)

        result = detect_phase_ranges(times, positions)

        self.assertEqual(len(result.events), 2)
        self.assertEqual(len(result.candidate_regions), 2)
        self.assertEqual(
            {candidate["candidate_region"] for candidate in result.diagnostics},
            {1, 2},
        )
        self.assertEqual(
            [phase["label"] for phase in result.phase_ranges],
            ["Phase 1", "Phase 2", "Phase 3"] * 2,
        )
        self.assertEqual(
            result.phase_ranges[2]["end_s"],
            result.phase_ranges[3]["start_s"],
        )

    def test_does_not_classify_noise_as_vibration(self):
        rng = np.random.default_rng(12)
        times = np.arange(0.0, 8.0, 0.01)
        positions = rng.normal(0.0, 0.002, times.size)

        result = detect_phase_ranges(times, positions)

        self.assertEqual(result.phase_ranges, [])
        self.assertEqual(result.events, [])
        self.assertEqual(result.candidate_regions, [])


if __name__ == "__main__":
    unittest.main()
