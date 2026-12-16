# GarudaScope - video encoding complexity analysis
# Copyright (C) 2026 RudraStream
# Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
# SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
"""The C library, see include/garudascope/garudascope.h."""

import ctypes as ct
import os
import sys
from pathlib import Path

OK, AGAIN, END = 0, 1, 2
_ERR_ARGUMENT, _ERR_MEMORY = -1, -2

_FLOAT_P = ct.POINTER(ct.c_float)
_INT16_P = ct.POINTER(ct.c_int16)


class GarudaScopeError(RuntimeError):
    """The library could not do its work, for example because there is no usable GPU."""


class Config(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_size_t),
        ("width", ct.c_uint32),
        ("height", ct.c_uint32),
        ("bit_depth", ct.c_uint32),
        ("chroma", ct.c_int),
        ("layout", ct.c_int),
        ("high_bits", ct.c_int),
        ("transfer", ct.c_int),
        ("range", ct.c_int),
        ("block_size", ct.c_uint32),
        ("threads", ct.c_uint32),
        ("quant_step", ct.c_float),
        ("coring", ct.c_float),
        ("full_resolution", ct.c_int),
        ("analyse_chroma", ct.c_int),
        ("analyse_siti", ct.c_int),
        ("device", ct.c_int),
        ("device_index", ct.c_int),
        ("simd", ct.c_int),
        ("chroma_position", ct.c_int),
        ("qp", ct.c_float),
        ("reserved", ct.c_uint32 * 14),
    ]


class Picture(ct.Structure):
    _fields_ = [
        ("plane", ct.c_void_p * 3),
        ("stride", ct.c_ssize_t * 3),
        ("pts", ct.c_int64),
        ("user", ct.c_void_p),
        ("release", ct.c_void_p),
        ("reserved", ct.c_void_p * 4),
    ]


class Metrics(ct.Structure):
    _fields_ = [
        ("frame", ct.c_uint64),
        ("pts", ct.c_int64),
        ("user", ct.c_void_p),
        ("spatial", ct.c_double),
        ("temporal", ct.c_double),
        ("spatial_u", ct.c_double),
        ("spatial_v", ct.c_double),
        ("level", ct.c_double),
        ("level_u", ct.c_double),
        ("level_v", ct.c_double),
        ("motion", ct.c_double),
        ("novelty", ct.c_double),
        ("tone_change", ct.c_double),
        ("shot_start", ct.c_int),
        ("SI", ct.c_double),
        ("TI", ct.c_double),
        ("avg_nits", ct.c_double),
        ("peak_nits", ct.c_double),
        ("dark_nits", ct.c_double),
        ("bright_nits", ct.c_double),
        ("range_stops", ct.c_double),
        ("peak_rgb_nits", ct.c_double),
        ("avg_rgb_nits", ct.c_double),
        ("rate", ct.c_double),
        ("psnr", ct.c_double),
        ("reserved", ct.c_double * 4),
    ]


class Maps(ct.Structure):
    _fields_ = [
        ("spatial", _FLOAT_P),
        ("temporal", _FLOAT_P),
        ("mv_x", _INT16_P),
        ("mv_y", _INT16_P),
        ("reserved", ct.c_void_p * 4),
    ]


def _path() -> str:
    """GARUDASCOPE_LIBRARY can name another build of the library, for example one with CUDA."""
    if "GARUDASCOPE_LIBRARY" in os.environ:
        return os.environ["GARUDASCOPE_LIBRARY"]
    name = {"win32": "garudascope.dll", "darwin": "libgarudascope.dylib"}.get(sys.platform, "libgarudascope.so")
    path = Path(__file__).with_name(name)
    if not path.is_file():
        raise ImportError(f"{path} is missing. Install the package with pip; a source folder alone is not enough.")
    return str(path)


def _load() -> ct.CDLL:
    library = ct.CDLL(_path())
    context = ct.c_void_p
    for name, result, arguments in (
        ("gscope_version", ct.c_char_p, []),
        ("gscope_cpu", ct.c_char_p, []),
        ("gscope_status_text", ct.c_char_p, [ct.c_int]),
        ("gscope_config_init", None, [ct.POINTER(Config)]),
        ("gscope_open", ct.c_int, [ct.POINTER(Config), ct.POINTER(context)]),
        ("gscope_close", None, [context]),
        ("gscope_device_name", ct.c_char_p, [ct.c_int, ct.c_int]),
        ("gscope_backend", ct.c_char_p, [context]),
        ("gscope_block_count", ct.c_size_t, [context, ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_uint32)]),
        ("gscope_push", ct.c_int, [context, ct.POINTER(Picture)]),
        ("gscope_pull", ct.c_int, [context, ct.c_int, ct.POINTER(Metrics), ct.POINTER(Maps)]),
        ("gscope_qp_offsets", ct.c_size_t, [context, _FLOAT_P, ct.c_uint32, ct.c_float, _FLOAT_P]),
    ):
        function = getattr(library, name)
        function.restype = result
        function.argtypes = arguments
    if not library.gscope_version().startswith(b"1."):
        raise ImportError(f"GarudaScope {library.gscope_version().decode()} does not fit this package")
    return library


library = _load()


def version() -> str:
    """Version of the library."""
    return library.gscope_version().decode()


def cpu() -> str:
    """The processor, operating system and architecture, for example 'Apple M3 (macOS, ARM64)'."""
    return library.gscope_cpu().decode(errors="replace")


def devices() -> list[tuple[str, int, str]]:
    """What can run the analysis, as (device, gpu, name) for the arguments of the same names."""
    found = []
    for kind, number in (("cpu", 0), ("cuda", 1), ("opencl", 3)):
        index = 0
        while name := library.gscope_device_name(number, index):
            found.append((kind, index, name.decode(errors="replace")))
            index += 1
    return found


def check(status: int) -> int:
    """Raises an exception for error codes."""
    if status >= 0:
        return status
    text = library.gscope_status_text(status).decode()
    if status == _ERR_ARGUMENT:
        raise ValueError(text)
    if status == _ERR_MEMORY:
        raise MemoryError(text)
    raise GarudaScopeError(text)
