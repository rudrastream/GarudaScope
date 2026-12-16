# GarudaScope - video encoding complexity analysis
# Copyright (C) 2026 RudraStream
# Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
# SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
"""Reads video files: Y4M directly, everything else through the ffmpeg program."""

import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain, islice
from typing import IO, Any, Callable, Optional, Union

import numpy as np

PathLike = Union[str, "os.PathLike[str]"]


@dataclass
class Format:
    width: int
    height: int
    fps: float  # 0 when unknown
    chroma: str
    bit_depth: int
    full_range: bool
    transfer: str = "sdr"
    chroma_position: str = "topleft"


def _header(file: IO[bytes]) -> Format:
    line = file.readline(4096)
    if not line.startswith(b"YUV4MPEG2 ") or not line.endswith(b"\n"):
        raise ValueError("this is not a YUV4MPEG2 stream")
    fields: dict[str, str] = {}
    full_range = False
    for word in line.decode("ascii", "replace").split()[1:]:
        if word == "XCOLORRANGE=FULL":
            full_range = True
        fields.setdefault(word[0], word[1:])
    chroma = re.fullmatch(r"(420|422|444)(?:p(\d+)|jpeg|paldv|mpeg2)?|mono(\d*)", fields.get("C", "420"))
    rate = re.fullmatch(r"(\d+):(\d+)", fields.get("F", ""))
    if not chroma or not fields.get("W", "").isdigit() or not fields.get("H", "").isdigit():
        raise ValueError(f"unsupported YUV4MPEG2 format: {line.decode('ascii', 'replace').strip()}")
    return Format(
        width=int(fields["W"]),
        height=int(fields["H"]),
        fps=int(rate[1]) / int(rate[2]) if rate and int(rate[2]) else 0.0,
        chroma=chroma[1] or "400",
        bit_depth=int(chroma[2] or chroma[3] or 8),
        full_range=full_range,
    )


def _frames(file: IO[bytes], form: Format) -> Iterator[list[np.ndarray]]:
    """Yields planes that stay valid until the next frame is read."""
    shapes = [(form.height, form.width)]
    if form.chroma != "400":
        rows = (form.height + 1) // 2 if form.chroma == "420" else form.height
        shapes += [(rows, form.width if form.chroma == "444" else (form.width + 1) // 2)] * 2
    kind = np.dtype(np.uint8 if form.bit_depth == 8 else "<u2")
    buffer = bytearray(sum(h * w for h, w in shapes) * kind.itemsize)
    planes, at = [], 0
    for h, w in shapes:
        planes.append(np.frombuffer(buffer, kind, h * w, at).reshape(h, w))
        at += h * w * kind.itemsize
    view = memoryview(buffer)
    while file.readline(4096).startswith(b"FRAME"):
        got = 0
        while got < len(view):
            count = file.readinto(view[got:])  # type: ignore[attr-defined]
            if not count:
                return  # an incomplete last frame
            got += count
        yield planes


def find_ffmpeg(ffmpeg: Optional[PathLike] = None) -> str:
    if ffmpeg:
        return os.fspath(ffmpeg)
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found, import-untyped, unused-ignore]

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        raise FileNotFoundError(
            "ffmpeg was not found. Install it, or run: pip install garudascope[ffmpeg]. Y4M files work without it."
        ) from None


def _frames_of_process(
    process: "subprocess.Popen[bytes]", form: Format, report: Callable[[], str]
) -> Iterator[list[np.ndarray]]:
    assert process.stdout
    yield from _frames(process.stdout, form)
    if process.wait():
        raise ValueError(f"ffmpeg stopped with an error:\n{report()[-1500:]}")


@contextmanager
def open_video(
    path: PathLike, ffmpeg: Optional[PathLike] = None
) -> Iterator[tuple[Format, Iterator[list[np.ndarray]]]]:
    """Gives the format and the frames of the first video stream."""
    name = os.fspath(path)
    if name.lower().endswith(".y4m") and os.path.exists(name):
        with open(name, "rb") as file:
            form = _header(file)
            yield form, _frames(file, form)
        return

    if "://" not in name:
        if not os.path.exists(name):
            raise FileNotFoundError(f"no such file: {name}")
        name = "file:" + os.path.abspath(name)  # no file name is taken for an option or a protocol
    program = find_ffmpeg(ffmpeg)
    for timing in (["-fps_mode", "passthrough"], ["-vsync", "passthrough"]):  # the second before FFmpeg 5.1
        command = [program, "-nostdin", "-hide_banner", "-nostats", "-loglevel", "verbose", "-i", name, "-map", "0:v:0", *timing]
        command += ["-f", "yuv4mpegpipe", "-strict", "-1", "pipe:1"]
        with tempfile.TemporaryFile() as messages:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=messages)
            assert process.stdout

            def report(messages: Any = messages) -> str:
                messages.seek(0)
                return messages.read().decode(errors="replace").strip()

            try:
                if not process.stdout.peek(1):  # type: ignore[attr-defined]
                    process.wait()
                    text = report()
                    if "fps_mode" in text and timing[0] == "-fps_mode":
                        continue
                    raise ValueError(f"ffmpeg cannot read {os.fspath(path)}:\n{text[-1500:]}")
                form = _header(process.stdout)
                frames = _frames_of_process(process, form, report)
                first = list(islice(frames, 1))
                # Y4M has no fields for these, but ffmpeg names them for the output stream, before the
                # first frame. For the input it can name a fallback: broadcast HLG is often marked as
                # SDR there, and as HLG only inside the video.
                streams = re.findall(r"Stream #0:\d+.*?: Video: .*", report())
                line = streams[-1] if streams else ""
                form.transfer = "pq" if "smpte2084" in line else "hlg" if "arib-std-b67" in line else "sdr"
                form.chroma_position = "left" if re.search(r"\([^()]*\bleft\)", line) else "topleft"
                yield form, chain(first, frames)
                return
            finally:
                if process.poll() is None:
                    process.kill()
                process.stdout.close()
                process.wait()
