# GarudaScope - video encoding complexity analysis
# Copyright (C) 2026 RudraStream
# Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
# SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
"""Adds the garudascope filter to an FFmpeg source tree: add_to_ffmpeg.py <ffmpeg directory>

Works with FFmpeg 7.1 and later. Running it again only updates the filter file."""
import re, shutil, sys
from pathlib import Path

# File, pattern of an existing line, text to put before it. \1 refers to the pattern.
EDITS = [
    ("configure", r"^  --enable-libgme ", "  --enable-libgarudascope  enable complexity analysis via GarudaScope [no]\n"),
    ("configure", r'^    libsmbclient\n"', "    libgarudascope\n"),
    ("configure", r'^gblur_vulkan_filter_deps=', 'garudascope_filter_deps="libgarudascope"\n'),
    ("configure", r"^enabled libgme ", "enabled libgarudascope    && require_pkg_config libgarudascope \"garudascope >= 1.0.0\" "
                                           "garudascope/garudascope.h gscope_open\n"),
    ("libavfilter/Makefile", r"^OBJS-\$\(CONFIG_GBLUR_FILTER\)", "OBJS-$(CONFIG_GARUDASCOPE_FILTER)            += vf_garudascope.o\n"),
    ("libavfilter/allfilters.c", r"^(extern const \w+) ff_vf_gblur;", r"\1 ff_vf_garudascope;" "\n"),
]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = Path(sys.argv[1])
    if not (root / "libavfilter/allfilters.c").is_file():
        sys.exit(f"{root} is not an FFmpeg source tree")
    texts = {}
    for name, pattern, new in EDITS:
        # Bytes in, bytes out: keep the line ends, configure breaks with CRLF.
        text = texts.setdefault(name, (root / name).read_bytes().decode())
        match = re.search(pattern, text, re.M)
        if not match:
            sys.exit(f"{name}: no line matches {pattern}; this FFmpeg version is not supported. Nothing was changed.")
        new = match.expand(new) if "\\1" in new else new
        if new not in text:
            texts[name] = text[:match.start()] + new + text[match.start():]
    for name, text in texts.items():
        (root / name).write_bytes(text.encode())
    shutil.copyfile(Path(__file__).parent / "vf_garudascope.c", root / "libavfilter/vf_garudascope.c")
    print("Added. Configure FFmpeg with --enable-gpl --enable-version3 --enable-libgarudascope")


if __name__ == "__main__":
    main()
