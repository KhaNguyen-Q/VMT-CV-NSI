from fractions import Fraction
import unittest

import numpy as np

from app.processing.timeconvert import (
    FrameTimestampNormalizer,
    VideoTimingError,
    rotate_frame_for_display,
)


class VideoTimingTests(unittest.TestCase):
    def test_applies_pyav_rotation_to_match_display_orientation(self):
        frame = np.array([[0, 1, 2], [3, 4, 5]])

        rotated = rotate_frame_for_display(frame, -90)

        self.assertEqual(rotated.tolist(), [[3, 0], [4, 1], [5, 2]])
        self.assertTrue(rotated.flags.c_contiguous)

    def test_rejects_non_quadrant_rotation(self):
        with self.assertRaisesRegex(VideoTimingError, "Unsupported display rotation"):
            rotate_frame_for_display(np.zeros((2, 3)), 45)

    def test_normalizes_nonuniform_pts_with_exact_scale(self):
        normalizer = FrameTimestampNormalizer(time_scale="2.5")
        frame_times = [
            normalizer.timestamp(index, pts, Fraction(1, 240), Fraction(240, 1))
            for index, pts in enumerate((100, 101, 103))
        ]

        self.assertEqual(
            frame_times,
            [Fraction(0), Fraction(1, 96), Fraction(1, 32)],
        )
        self.assertEqual(
            normalizer.timestamp_source,
            "Per-frame presentation timestamps (PTS)",
        )

    def test_uses_exact_stream_rate_only_when_pts_is_unavailable(self):
        normalizer = FrameTimestampNormalizer()
        normalizer.timestamp(
            frame_index=0,
            pts=None,
            time_base=None,
            frame_rate=Fraction(24000, 1001),
        )

        frame_time = normalizer.timestamp(
            frame_index=2,
            pts=None,
            time_base=None,
            frame_rate=Fraction(24000, 1001),
        )

        self.assertEqual(frame_time, Fraction(1001, 12000))
        self.assertIn("PTS unavailable", normalizer.timestamp_source)

    def test_refuses_to_mix_missing_pts_into_pts_timeline(self):
        normalizer = FrameTimestampNormalizer()
        normalizer.timestamp(0, 0, Fraction(1, 30), Fraction(30, 1))

        with self.assertRaisesRegex(VideoTimingError, "missing its PTS"):
            normalizer.timestamp(1, None, None, Fraction(30, 1))

    def test_refuses_timestamps_without_pts_or_rate(self):
        normalizer = FrameTimestampNormalizer()

        with self.assertRaisesRegex(VideoTimingError, "no usable frame PTS"):
            normalizer.timestamp(0, None, None, None)

    def test_refuses_nonmonotonic_pts(self):
        normalizer = FrameTimestampNormalizer()
        normalizer.timestamp(0, 100, Fraction(1, 30), Fraction(30, 1))

        with self.assertRaisesRegex(VideoTimingError, "move backwards"):
            normalizer.timestamp(1, 0, Fraction(1, 30), Fraction(30, 1))

    def test_retains_and_reports_a_minor_pts_reversal(self):
        normalizer = FrameTimestampNormalizer()
        normalizer.timestamp(0, 0, Fraction(1, 16000), Fraction(240, 1))
        normalizer.timestamp(1, 2, Fraction(1, 16000), Fraction(240, 1))

        normalizer.timestamp(2, 1, Fraction(1, 16000), Fraction(240, 1))

        self.assertIn("1 minor reversal", normalizer.timestamp_source)
        self.assertIn("0.000063 s", normalizer.timestamp_source)
