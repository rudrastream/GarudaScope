# GarudaScope - video encoding complexity analysis
# Copyright (C) 2026 RudraStream
# Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
# SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
"""Rewrites CUDA kernel launches as plain C++ calls to shim::launch().
Usage: translate.py <input.cu> <output.cpp>"""
import re, sys


def split(text):
    """Splits at commas that are not inside brackets."""
    parts, depth, start = [], 0, 0
    for i, c in enumerate(text):
        depth += (c in "([{") - (c in ")]}")
        if c == "," and not depth:
            parts.append(text[start:i].strip())
            start = i + 1
    return parts + [text[start:].strip()]


source = open(sys.argv[1], encoding="utf-8").read()
output, position, launches = "", 0, 0
for match in re.finditer(r"(\w+(?:<\w+>)?)<<<(.*?)>>>\(", source, re.S):
    depth, end = 1, match.end()
    while depth:
        depth += (source[end] == "(") - (source[end] == ")")
        end += 1
    grid, block = split(match[2])[:2]
    output += source[position:match.start()]
    output += f"shim::launch({grid}, {block}, [&] {{ {match[1]}({source[match.end():end]}; }})"
    position, launches = end, launches + 1
assert launches, "no kernel launches found"
open(sys.argv[2], "w", encoding="utf-8").write(output + source[position:])
