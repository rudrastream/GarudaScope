# GarudaScope - video encoding complexity analysis
# Copyright (C) 2026 RudraStream
# Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
# SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
"""Video encoding complexity analysis.

>>> import garudascope
>>> result = garudascope.analyze("video.mp4")
>>> result.spatial, result.temporal     # one value per frame
>>> result.shots()                      # [(0, 119), (120, 341), ...]
"""

from ._analysis import Frame, Result, analyze, stream
from ._analyzer import Analyzer, split_i420
from ._library import GarudaScopeError, cpu, devices, version

__version__ = version()
__all__ = [
    "Analyzer",
    "Frame",
    "GarudaScopeError",
    "Result",
    "analyze",
    "cpu",
    "devices",
    "split_i420",
    "stream",
    "version",
]
