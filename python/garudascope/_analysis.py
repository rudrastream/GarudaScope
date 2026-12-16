# GarudaScope - video encoding complexity analysis
# Copyright (C) 2026 RudraStream
# Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
# SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
"""Whole videos: analyze() and stream()."""

from collections.abc import Iterable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass, field
from itertools import chain
from typing import Any, Callable, Optional, Union

import numpy as np

from ._analyzer import Analyzer, Frame, Planes
from ._video import Format, PathLike, open_video

Source = Union[PathLike, Iterable[Planes]]
__all__ = ["Frame", "Result", "analyze", "stream"]


@dataclass
class Result:
    """Scores of a whole video. Every score is also an attribute: result.spatial is result.metrics["spatial"]."""

    metrics: dict[str, np.ndarray]
    """Scores by name, one value per frame, see docs/output.md."""
    shot_starts: np.ndarray
    """The first frame of every shot."""
    fps: float
    """Frames per second, 0 when unknown."""
    width: int
    height: int
    block: int
    maps: dict[str, np.ndarray] = field(default_factory=dict)
    """Block maps as arrays of frames x rows x columns."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self.__dict__["metrics"][name]
        except KeyError:
            raise AttributeError(f"this result has no {name!r}; was it switched on?") from None

    def __len__(self) -> int:
        return len(self.metrics["spatial"])

    def __repr__(self) -> str:
        scores = (
            ", ".join(f"mean {n}={self.metrics[n].mean():.4g}" for n in ("spatial", "temporal")) if len(self) else ""
        )
        return f"<Result: {len(self)} frames {self.width}x{self.height}, {len(self.shot_starts)} shots, {scores}>"

    def shots(self) -> list[tuple[int, int]]:
        """First and last frame of every shot."""
        ends = [*self.shot_starts[1:], len(self)]
        return [(int(a), int(b) - 1) for a, b in zip(self.shot_starts, ends)]

    def _means(self, starts: np.ndarray) -> dict[str, np.ndarray]:
        lengths = np.diff(np.append(starts, len(self)))
        means = {n: np.add.reduceat(v, starts) / lengths if len(starts) else v for n, v in self.metrics.items()}
        return {"first_frame": starts, "frames": lengths, **means}

    def per_shot(self) -> dict[str, np.ndarray]:
        """Mean scores of every shot, with "first_frame" and "frames"."""
        return self._means(self.shot_starts)

    def per_segment(self, seconds: float, fps: Optional[float] = None) -> dict[str, np.ndarray]:
        """Mean scores of segments of equal length, with "first_frame" and "frames"."""
        rate = fps or self.fps
        if not rate:
            raise ValueError("the frame rate is unknown; pass fps")
        if not seconds > 0:
            raise ValueError("seconds must be positive")
        length = max(1.0, seconds * rate)
        starts = np.ceil(np.arange(int(np.ceil(len(self) / length))) * length - 1e-9).astype(np.int64)
        return self._means(starts[starts < len(self)])

    def light_levels(self) -> tuple[float, float]:
        """MaxCLL and MaxFALL of a PQ video in nits, the static metadata of HDR10."""
        if not len(self):
            raise ValueError("there are no frames")
        return float(self.peak_rgb_nits.max()), float(self.avg_rgb_nits.max())

    def to_pandas(self) -> Any:
        """A pandas DataFrame with one row per frame."""
        import pandas as pd  # type: ignore[import-untyped, unused-ignore]

        table = pd.DataFrame(self.metrics)
        table["shot_start"] = np.isin(np.arange(len(self)), self.shot_starts)
        return table.rename_axis("frame")


def _from_arrays(frames: Iterable[Planes], options: dict[str, Any]) -> tuple[Format, Iterable[Planes]]:
    """Derives the format from the first frame."""
    iterator = iter(frames)
    try:
        first = next(iterator)
    except StopIteration:
        raise ValueError("there are no frames") from None
    planes = [first] if isinstance(first, np.ndarray) else list(first)
    if not planes or planes[0].ndim != 2:
        shape = planes[0].shape if planes else "nothing"
        raise ValueError(
            f"a frame must be a luma plane (rows x columns) or a sequence of planes, not {shape}. For BGR "
            "images: garudascope.split_i420(cv2.cvtColor(image, cv2.COLOR_BGR2YUV_I420))"
        )
    height, width = planes[0].shape
    if planes[0].dtype == np.uint8:
        depth = 8
    elif "bit_depth" in options:
        depth = options["bit_depth"]
    else:
        raise ValueError("pass bit_depth=10 or 12 for frames that are not uint8")
    chroma = "400"
    if len(planes) > 1:
        rows = planes[1].shape[0]
        columns = planes[1].shape[1] // (2 if len(planes) == 2 and planes[1].ndim == 2 else 1)
        chroma = "444" if columns == width else "422" if rows == height else "420"
    options.setdefault("semiplanar", len(planes) == 2)
    return Format(width, height, 0.0, chroma, depth, False), chain([first], iterator)


def _run(
    source: Source, ffmpeg: Optional[PathLike], options: dict[str, Any], opened: Callable[[Format, Analyzer], None]
) -> Iterator[Frame]:
    options = dict(options)
    if isinstance(source, np.ndarray) and source.ndim == 2:
        raise ValueError("this is a single frame; pass a sequence of frames")
    video = (
        open_video(source, ffmpeg)  # type: ignore[arg-type]
        if isinstance(source, str) or hasattr(source, "__fspath__")
        else nullcontext(_from_arrays(source, options))  # type: ignore[arg-type]
    )
    with video as (form, frames):
        for name in ("bit_depth", "chroma", "full_range", "transfer", "chroma_position"):
            options.setdefault(name, getattr(form, name))
        if form.bit_depth not in (8, 10, 12):
            raise ValueError(f"{form.bit_depth}-bit video is not supported, only 8, 10 and 12 bit")
        with Analyzer(form.width, form.height, **options) as analyzer:
            opened(form, analyzer)
            for planes in frames:
                analyzer.push(planes)
                yield from analyzer.ready()
            yield from analyzer.finish()


def stream(source: Source, *, ffmpeg: Optional[PathLike] = None, **options: Any) -> Iterator[Frame]:
    """Like analyze(), but yields a Frame as soon as its result is ready. Suits long and live video."""
    return _run(source, ffmpeg, options, lambda form, analyzer: None)


def analyze(source: Source, *, ffmpeg: Optional[PathLike] = None, **options: Any) -> Result:
    """Analyses a whole video.

    source: a file name or URL, or a sequence of frames. A frame is a luma plane or a sequence of planes,
        see Analyzer.push(). Files other than Y4M need ffmpeg.
    ffmpeg: path of the ffmpeg program; by default the one on the system.
    options: those of Analyzer. Size, format and, for files, range and transfer function come from the source.
    """
    seen: list[tuple[Format, Analyzer]] = []
    frames = list(_run(source, ffmpeg, options, lambda form, analyzer: seen.append((form, analyzer))))
    form, analyzer = seen[0]
    return Result(
        metrics={n: np.array([f.metrics[n] for f in frames], np.float64) for n in analyzer.metric_names},
        shot_starts=np.array([f.index for f in frames if f.shot_start], np.int64),
        fps=form.fps,
        width=form.width,
        height=form.height,
        block=analyzer.block,
        maps={n: np.stack([f.maps[n] for f in frames]) for n in (frames[0].maps if frames else ())},
    )
