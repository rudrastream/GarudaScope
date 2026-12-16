# GarudaScope - video encoding complexity analysis
# Copyright (C) 2026 RudraStream
# Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
# SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
"""Pictures in, scores out: a thin layer over the C functions."""

import ctypes as ct
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Optional, Union

import numpy as np

from . import _library as lib

Planes = Union[np.ndarray, Sequence[np.ndarray]]

CHROMA = {"400": 0, "420": 1, "422": 2, "444": 3}
TRANSFER = {"sdr": 0, "pq": 1, "hlg": 2}
CHROMA_POSITION = {"topleft": 0, "left": 1}
DEVICE = {"cpu": 0, "cuda": 1, "auto": 2, "opencl": 3}
SIMD = {"auto": 0, "baseline": 1, "avx2": 2, "avx512": 3}

ALWAYS = ("spatial", "temporal", "level", "motion", "novelty", "tone_change")
OF_CHROMA = ("spatial_u", "spatial_v", "level_u", "level_v")
OF_SITI = ("SI", "TI")
OF_MODEL = ("rate", "psnr")
OF_HDR = ("avg_nits", "peak_nits", "dark_nits", "bright_nits", "range_stops", "peak_rgb_nits", "avg_rgb_nits")
MAPS = {"spatial": np.float32, "temporal": np.float32, "mv_x": np.int16, "mv_y": np.int16}


@dataclass
class Frame:
    """The result for one frame."""

    index: int
    shot_start: bool
    metrics: dict[str, float]
    """Scores by name, see docs/output.md."""
    maps: dict[str, np.ndarray] = field(default_factory=dict)
    """One value per block, as arrays of rows x columns."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self.__dict__["metrics"][name]
        except KeyError:
            raise AttributeError(f"this frame has no {name!r}; was it switched on?") from None


def _choice(name: str, value: object, values: dict[str, int]) -> int:
    if str(value) not in values:
        raise ValueError(f"{name} must be one of {', '.join(values)}, not {value!r}")
    return values[str(value)]


class Analyzer:
    """Analyses frames that the caller has in memory.

    Push frames in display order and pull results. push() waits while the internal queue is
    full, so call pull() regularly. One thread may push while another pulls.

    >>> with Analyzer(1920, 1080) as analyzer:
    ...     for planes in video:
    ...         analyzer.push(planes)
    ...         for frame in analyzer.ready():
    ...             print(frame.index, frame.spatial)
    ...     for frame in analyzer.finish():
    ...         print(frame.index, frame.spatial)
    """

    def __init__(
        self,
        width: int,
        height: int,
        *,
        bit_depth: int = 8,
        chroma: str = "420",
        semiplanar: bool = False,
        high_bits: bool = False,
        full_range: bool = False,
        transfer: str = "sdr",
        chroma_position: str = "topleft",
        block: int = 32,
        quant_step: float = 10.0,
        coring: float = 0.0,
        full_res: bool = False,
        luma_only: bool = False,
        siti: bool = False,
        qp: float = 0.0,
        maps: Union[bool, Sequence[str]] = False,
        device: str = "cpu",
        gpu: int = 0,
        threads: int = 0,
        simd: str = "auto",
    ):
        """
        width, height: size of the luma plane, 16 to 16384.
        bit_depth: 8, 10 or 12. Frames are uint8 arrays for 8 bit, else uint16.
        chroma: "400" (luma only), "420", "422" or "444".
        semiplanar: U and V alternate in one plane, as in NV12 and P010.
        high_bits: samples sit in the upper bits of 16, as in P010.
        full_range, transfer: the signal; "pq" and "hlg" add luminance in nits.
        chroma_position: "topleft" or "left", where 4:2:0 chroma sits. Only luminance depends on it.
        block: block size in luma samples, 8, 16, 32 or 64. Scores of different sizes are not comparable.
        quant_step: quantiser step the estimate refers to.
        coring: ignore coefficients below this value, for example 4 for film grain.
        full_res: analyse at full instead of half resolution.
        luma_only: skip the chroma planes.
        siti: also compute SI and TI (ITU-T P.910).
        qp: 1 to 51 also estimates bitrate and PSNR of an encode with this QP; 0 is off.
        maps: True for all block maps, or names out of "spatial", "temporal", "mv_x", "mv_y".
        device, gpu: "cpu", "opencl", "cuda" or "auto", and its number, see devices(). The results are the same.
        threads: worker threads, 0 for all processors.
        simd: "auto", "baseline", "avx2" or "avx512". The results are the same.
        """
        self._context: Optional[ct.c_void_p] = None
        if not (16 <= width <= 16384 and 16 <= height <= 16384):
            raise ValueError(f"frames must measure 16 to 16384 samples in each direction, not {width}x{height}")
        if bit_depth not in (8, 10, 12):
            raise ValueError(f"bit_depth must be 8, 10 or 12, not {bit_depth}")
        if block not in (8, 16, 32, 64):
            raise ValueError(f"block must be 8, 16, 32 or 64, not {block}")
        if not 0.5 <= quant_step <= 255:
            raise ValueError(f"quant_step must be 0.5 to 255, not {quant_step}")
        if not 0 <= coring <= 255:
            raise ValueError(f"coring must be 0 to 255, not {coring}")
        if qp != 0 and not 1 <= qp <= 51:
            raise ValueError(f"qp must be 0 or 1 to 51, not {qp}")
        if not 0 <= threads <= 256:
            raise ValueError(f"threads must be 0 to 256, not {threads}")
        if gpu < 0:
            raise ValueError("gpu must not be negative")
        names = tuple(MAPS) if maps is True else (maps,) if isinstance(maps, str) else tuple(maps or ())
        for name in names:
            _choice("maps", name, dict.fromkeys(MAPS, 0))

        config = lib.Config()
        lib.library.gscope_config_init(ct.byref(config))
        if config.struct_size != ct.sizeof(config):
            raise lib.GarudaScopeError("the library does not fit this package")
        config.width, config.height, config.bit_depth = width, height, bit_depth
        config.chroma = _choice("chroma", chroma, CHROMA)
        config.layout, config.high_bits, config.range = bool(semiplanar), bool(high_bits), bool(full_range)
        config.transfer = _choice("transfer", transfer, TRANSFER)
        config.chroma_position = _choice("chroma_position", chroma_position, CHROMA_POSITION)
        config.block_size, config.quant_step, config.coring = block, quant_step, coring
        config.full_resolution, config.analyse_chroma = bool(full_res), not luma_only
        config.analyse_siti, config.qp = bool(siti), qp
        config.device, config.device_index = _choice("device", device, DEVICE), gpu
        config.threads, config.simd = threads, _choice("simd", simd, SIMD)

        colour = config.chroma != 0 and not luma_only
        chroma_size = (
            (height + 1) // 2 if config.chroma == 1 else height,
            width if config.chroma == 3 else (width + 1) // 2,
        )
        self._shapes = [(height, width)]
        if config.chroma:
            self._shapes += [(chroma_size[0], 2 * chroma_size[1])] if semiplanar else [chroma_size] * 2
        self._needed = len(self._shapes) if colour else 1
        self._type = np.dtype(np.uint8 if bit_depth == 8 else np.uint16)
        self._maps = names
        self._names = (
            ALWAYS
            + (OF_CHROMA if colour else ())
            + (OF_SITI if siti else ())
            + (OF_MODEL if qp else ())
            + (OF_HDR if config.transfer else ())
        )
        self.width, self.height, self.block = width, height, block

        context = ct.c_void_p()
        lib.check(lib.library.gscope_open(ct.byref(config), ct.byref(context)))
        self._context = context
        columns, rows = ct.c_uint32(), ct.c_uint32()
        lib.library.gscope_block_count(context, ct.byref(columns), ct.byref(rows))
        self.map_shape: tuple[int, int] = (rows.value, columns.value)

    def _open(self) -> ct.c_void_p:
        if self._context is None:
            raise ValueError("the analyzer is closed")
        return self._context

    @property
    def backend(self) -> str:
        """What runs the analysis, for example "CPU, AVX2"."""
        return lib.library.gscope_backend(self._open()).decode()

    @property
    def metric_names(self) -> tuple[str, ...]:
        """The keys of Frame.metrics."""
        return self._names

    def push(self, planes: Planes) -> None:
        """Adds a frame: the luma plane alone, or a sequence of planes such as (y, u, v) or (y, uv).

        Planes are arrays of rows x columns. A semi-planar chroma plane can also be
        rows x columns x 2. The samples are copied, so the arrays can be reused.
        """
        context = self._open()
        given = [planes] if isinstance(planes, np.ndarray) else list(planes)
        if len(given) < self._needed:
            raise ValueError(
                f"expected {self._needed} planes, got {len(given)}; use chroma='400' or luma_only=True for luma alone"
            )
        picture = lib.Picture()
        keep = []  # the arrays must live until the library has copied them
        for i, (plane, shape) in enumerate(zip(given, self._shapes[: self._needed])):
            array = np.asarray(plane)
            if array.dtype != self._type:
                raise TypeError(f"plane {i} must have type {self._type}, not {array.dtype}")
            if i and array.ndim == 3 and array.shape[2] == 2:
                array = np.ascontiguousarray(array).reshape(array.shape[0], -1)
            if array.shape != shape:
                raise ValueError(f"plane {i} must have the shape {shape}, not {array.shape}")
            if array.strides[1] != array.itemsize or not array.dtype.isnative or not array.flags.aligned:
                array = np.array(array, dtype=self._type, order="C")
            keep.append(array)
            picture.plane[i] = array.ctypes.data
            picture.stride[i] = array.strides[0]
        lib.check(lib.library.gscope_push(context, ct.byref(picture)))

    def pull(self, wait: bool = True) -> Optional[Frame]:
        """The next result in order. None when no frame is pending, or, with wait=False, when none is ready."""
        context = self._open()
        metrics, maps = lib.Metrics(), lib.Maps()
        arrays = {name: np.empty(self.map_shape, MAPS[name]) for name in self._maps}
        for name, array in arrays.items():
            setattr(maps, name, array.ctypes.data_as(type(getattr(maps, name))))
        if lib.check(lib.library.gscope_pull(context, bool(wait), ct.byref(metrics), ct.byref(maps))) != lib.OK:
            return None
        values = {name: getattr(metrics, name) for name in self._names}
        return Frame(metrics.frame, bool(metrics.shot_start), values, arrays)

    def ready(self):
        """Yields the results that are ready now, without waiting."""
        while (frame := self.pull(wait=False)) is not None:
            yield frame

    def finish(self):
        """Yields all remaining results."""
        while (frame := self.pull()) is not None:
            yield frame

    def qp_offsets(self, block_map: np.ndarray, unit: int = 16, strength: float = 1.0) -> np.ndarray:
        """QP offsets for an encoder's adaptive quantisation, with mean 0.

        block_map: Frame.maps["spatial"] or ["temporal"].
        unit: the encoder's block size in luma samples, 8, 16, 32 or 64.
        strength: QP steps per doubling of complexity; 1 to 1.5 is a starting point.
        """
        context = self._open()
        if unit not in (8, 16, 32, 64):
            raise ValueError(f"unit must be 8, 16, 32 or 64, not {unit}")
        source = np.ascontiguousarray(block_map, np.float32)
        if source.shape != self.map_shape:
            raise ValueError(f"the map must have the shape {self.map_shape}, not {source.shape}")
        out = np.empty((-(-self.height // unit), -(-self.width // unit)), np.float32)
        pointer = ct.POINTER(ct.c_float)
        done = lib.library.gscope_qp_offsets(
            context, source.ctypes.data_as(pointer), unit, strength, out.ctypes.data_as(pointer)
        )
        if done != out.size:
            raise ValueError("strength must be a finite number")
        return out

    def close(self) -> None:
        """Frees the library's memory and threads. Results that were not pulled are lost."""
        context, self._context = self._context, None
        if context is not None:
            lib.library.gscope_close(context)

    def __enter__(self) -> "Analyzer":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, "_context", None) is not None:
            self.close()


def split_i420(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Splits the one-array 4:2:0 layout of OpenCV into planes, without a copy.

    >>> split_i420(cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420))
    """
    rows, width = image.shape if image.ndim == 2 else (0, 1)
    if not rows or rows % 3 or width % 2 or (rows // 3 * 2) % 2:
        raise ValueError(f"not an I420 image: shape {image.shape}")
    if not image.flags.c_contiguous:
        image = np.ascontiguousarray(image)
    height = rows // 3 * 2
    chroma = image[height:].reshape(2, height // 2, width // 2)
    return image[:height], chroma[0], chroma[1]
