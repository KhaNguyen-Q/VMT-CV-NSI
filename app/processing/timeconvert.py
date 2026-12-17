"""Video stream inspection and per-frame timestamp normalization."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np


class VideoTimingError(ValueError):
    """Raised when a video cannot be assigned a reliable frame timeline."""


def rotate_frame_for_display(image, rotation_degrees):
    """Apply PyAV rotation metadata using NumPy's counter-clockwise convention."""
    try:
        rotation = int(round(float(rotation_degrees or 0))) % 360
    except (TypeError, ValueError):
        raise VideoTimingError("The decoded frame has invalid rotation metadata.")
    if rotation not in (0, 90, 180, 270):
        raise VideoTimingError(
            f"Unsupported display rotation metadata: {rotation} degrees."
        )
    if rotation:
        image = np.rot90(image, k=rotation // 90)
    return np.ascontiguousarray(image)


def _as_fraction(value):
    if value is None:
        return None
    if isinstance(value, float):
        try:
            return Fraction(str(value))
        except (ValueError, ZeroDivisionError):
            return None
    try:
        return Fraction(value.numerator, value.denominator)
    except AttributeError:
        try:
            return Fraction(value)
        except (TypeError, ValueError, ZeroDivisionError):
            return None


def _video_stream(container):
    stream = next(
        (item for item in container.streams if item.type == "video"),
        None,
    )
    if stream is None:
        raise VideoTimingError("The selected file contains no video stream.")
    return stream


def _metadata_values(container, stream):
    values = {}
    for prefix, source in (
        ("container", getattr(container, "metadata", {}) or {}),
        ("stream", getattr(stream, "metadata", {}) or {}),
    ):
        for key, value in source.items():
            values[f"{prefix}.{key}"] = str(value)
    return values


def _stream_rate_details(stream):
    for attribute in ("average_rate", "guessed_rate", "base_rate"):
        rate = _as_fraction(getattr(stream, attribute, None))
        if rate is not None and rate > 0:
            return rate, attribute
    return None, None


@dataclass(frozen=True)
class VideoTimingInfo:
    reported_rate: Fraction | None
    rate_field: str | None
    frame_count: int | None
    duration: Fraction | None
    format_name: str
    metadata: dict


def _timing_info(container, stream, av_module):
    rate, rate_field = _stream_rate_details(stream)
    frames = getattr(stream, "frames", 0)
    frame_count = int(frames) if frames and int(frames) > 0 else None

    duration = None
    stream_duration = getattr(stream, "duration", None)
    stream_time_base = _as_fraction(getattr(stream, "time_base", None))
    if stream_duration is not None and stream_time_base is not None:
        duration = Fraction(int(stream_duration)) * stream_time_base
    elif getattr(container, "duration", None) is not None:
        duration = Fraction(int(container.duration), int(av_module.time_base))

    return VideoTimingInfo(
        reported_rate=rate,
        rate_field=rate_field,
        frame_count=frame_count,
        duration=duration,
        format_name=getattr(getattr(container, "format", None), "name", "unknown"),
        metadata=_metadata_values(container, stream),
    )


def inspect_video_timing(video_path):
    """Read stream rate, duration, frame count, and available container tags."""
    try:
        import av
    except ImportError as exc:
        raise VideoTimingError(
            "PyAV is required to inspect video timing. Install the project "
            "dependencies and try again."
        ) from exc

    try:
        container = av.open(video_path)
    except Exception as exc:
        raise VideoTimingError(f"Could not open video for timing inspection: {exc}") from exc

    try:
        stream = _video_stream(container)
        return _timing_info(container, stream, av)
    finally:
        container.close()


class FrameTimestampNormalizer:
    """Map decoded-frame timestamps to relative seconds using exact fractions."""

    def __init__(self, time_scale=1.0):
        scale = _as_fraction(str(time_scale))
        if scale is None or scale <= 0:
            raise ValueError("time_scale must be a positive number.")
        self.time_scale = scale
        self._mode = None
        self._origin = None
        self._last_source_time = None
        self._minor_pts_reversals = 0
        self._maximum_pts_backstep = Fraction(0)

    @property
    def timestamp_source(self):
        if self._mode == "pts":
            source = "Per-frame presentation timestamps (PTS)"
            if self._minor_pts_reversals:
                source += (
                    f"; {self._minor_pts_reversals} minor reversal(s) retained "
                    f"(max {float(self._maximum_pts_backstep):.6f} s)"
                )
            return source
        if self._mode == "cfr":
            return "Frame index / exact stream rate (assumed CFR; PTS unavailable)"
        return "Waiting for first decoded frame"

    def timestamp(self, frame_index, pts, time_base, frame_rate):
        pts_time_base = _as_fraction(time_base)
        rate = _as_fraction(frame_rate)
        has_pts = pts is not None and pts_time_base is not None

        if self._mode is None:
            if has_pts:
                self._mode = "pts"
            elif rate is not None and rate > 0:
                self._mode = "cfr"
            else:
                raise VideoTimingError(
                    "The video has no usable frame PTS or exact stream rate; "
                    "reliable timestamps cannot be assigned."
                )

        if self._mode == "pts":
            if not has_pts:
                raise VideoTimingError(
                    "A decoded frame is missing its PTS after PTS timing began; "
                    "refusing to mix timestamp methods."
                )
            source_time = Fraction(int(pts)) * pts_time_base
        else:
            if rate is None or rate <= 0:
                raise VideoTimingError(
                    "PTS is unavailable and the stream does not provide a "
                    "positive exact rate for the CFR fallback."
                )
            source_time = Fraction(int(frame_index), 1) / rate

        if self._origin is None:
            self._origin = source_time
        if (
            self._last_source_time is not None
            and source_time < self._last_source_time
        ):
            backstep = self._last_source_time - source_time
            frame_interval = Fraction(1, 1) / rate if rate is not None else None
            if frame_interval is None or backstep > frame_interval:
                raise VideoTimingError(
                    "Decoded frame timestamps move backwards by more than one "
                    "reported frame interval; refusing to normalize this recording."
                )
            self._minor_pts_reversals += 1
            self._maximum_pts_backstep = max(self._maximum_pts_backstep, backstep)
        self._last_source_time = source_time
        return (source_time - self._origin) * self.time_scale


class VideoFrameReader:
    """Decode every video frame and pair it with its normalized timestamp."""

    def __init__(self, video_path, time_scale=1.0):
        try:
            import av
        except ImportError as exc:
            raise VideoTimingError(
                "PyAV is required to decode video timestamps. Install the "
                "project dependencies and try again."
            ) from exc

        try:
            self.container = av.open(video_path)
        except Exception as exc:
            raise VideoTimingError(f"Could not open video: {exc}") from exc

        try:
            self.stream = _video_stream(self.container)
            self.info = _timing_info(self.container, self.stream, av)
            self.frame_rate = self.info.reported_rate
            self.width = int(getattr(self.stream, "width", 0) or 0)
            self.height = int(getattr(self.stream, "height", 0) or 0)
            self.normalizer = FrameTimestampNormalizer(time_scale)
            self._frames = iter(self.container.decode(self.stream))
            self.frame_index = 0
            self._pending_frame = next(self._frames, None)
            self.source_rotation_degrees = (
                self._frame_rotation(self._pending_frame)
                if self._pending_frame is not None
                else 0
            )
            if self.source_rotation_degrees % 180:
                self.width, self.height = self.height, self.width
            self.rotation_cw_degrees = (-self.source_rotation_degrees) % 360
        except Exception as exc:
            self.container.close()
            if isinstance(exc, VideoTimingError):
                raise
            raise VideoTimingError(
                f"Could not initialize video timing: {exc}"
            ) from exc

    @property
    def timestamp_source(self):
        return self.normalizer.timestamp_source

    @staticmethod
    def _frame_rotation(frame):
        try:
            return int(round(float(getattr(frame, "rotation", 0) or 0)))
        except (TypeError, ValueError) as exc:
            raise VideoTimingError(
                "The decoded frame has invalid rotation metadata."
            ) from exc

    def _read_frame(self, convert_image):
        if self._pending_frame is not None:
            frame = self._pending_frame
            self._pending_frame = None
        else:
            try:
                frame = next(self._frames)
            except StopIteration:
                return False, None, None
            except Exception as exc:
                raise VideoTimingError(
                    f"Could not decode the next video frame: {exc}"
                ) from exc

        source_rotation = self._frame_rotation(frame)
        if source_rotation != self.source_rotation_degrees:
            raise VideoTimingError(
                "Frame rotation metadata changed within the video stream."
            )

        best_effort_pts = getattr(frame, "best_effort_timestamp", None)
        if best_effort_pts is not None:
            pts = best_effort_pts
            frame_time_base = getattr(self.stream, "time_base", None)
        else:
            pts = getattr(frame, "pts", None)
            frame_time_base = getattr(frame, "time_base", None)
            if frame_time_base is None:
                frame_time_base = getattr(self.stream, "time_base", None)
        time_s = self.normalizer.timestamp(
            self.frame_index,
            pts,
            frame_time_base,
            self.frame_rate,
        )
        self.frame_index += 1
        if not convert_image:
            return True, None, float(time_s)
        try:
            image = rotate_frame_for_display(
                frame.to_ndarray(format="bgr24"),
                source_rotation,
            )
        except Exception as exc:
            raise VideoTimingError(
                f"Could not convert a decoded video frame: {exc}"
            ) from exc
        return True, image, float(time_s)

    def read(self):
        return self._read_frame(convert_image=True)

    def read_timestamp(self):
        """Decode timing only; leave image decoding to the existing OpenCV path."""
        ok, _image, time_s = self._read_frame(convert_image=False)
        return ok, time_s

    def close(self):
        self.container.close()
