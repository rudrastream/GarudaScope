# Licensing

GarudaScope is dual-licensed. Choose one:

1. **GNU General Public License, version 3 only** (`LICENSE`). Free of charge. If you
   distribute a program that includes GarudaScope, the whole program must be available
   under the GPLv3, with its source code.
2. **RudraStream Commercial License.** For use in products that are not distributed
   under the GPLv3. It is a written agreement with RudraStream. Contact: Vijayakumar
   Balakrishnan <vijayakumar@rudrastream.com>, <https://rudrastream.com>.

Without a signed commercial agreement, only the GPLv3 applies.

Source files carry this identifier:

    SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial

The FFmpeg filter `ffmpeg/vf_garudascope.c` is the exception. It is under the LGPL 2.1 or later, like most of
FFmpeg, because it becomes part of FFmpeg's source. It needs the GarudaScope library, whose licence is as above.

GarudaScope has no third-party source code and needs only the C++ standard library. Builds with
`GSCOPE_ENABLE_CUDA` also link the NVIDIA CUDA runtime, which has its own licence terms.
