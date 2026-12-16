# GarudaScope - video encoding complexity analysis
# Copyright (C) 2026 RudraStream
# Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
# SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
"""Checks that the documentation and the code name the same things: docs_test.py <garudascope>"""
import ast, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGES = [p for p in [*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md")]]
TEXT = {p.name: p.read_text(encoding="utf-8") for p in PAGES}
failed = 0


def check(name, problems):
    global failed
    print(("FAIL  " if problems else "PASS  ") + name, *sorted(problems))
    failed += bool(problems)


def code_free(text):
    return re.sub(r"^ *```.*?^ *```", "", text, flags=re.S | re.M)


def anchors(text):
    """Heading anchors as GitHub makes them."""
    heads = re.findall(r"^#+ (.+)$", code_free(text), re.M)
    return {re.sub(r"[^\w\- ]", "", re.sub(r"\[([^]]*)\]\([^)]*\)", r"\1", h).lower()).replace(" ", "-") for h in heads}


# Links
broken = set()
for page in PAGES:
    for link in re.findall(r"\]\(([^)\s]+)\)", code_free(page.read_text(encoding="utf-8"))):
        if re.match(r"https?:|mailto:|\.\./\.\./(actions|security|issues)", link):  # the last are pages of the repository on GitHub
            continue
        file, _, anchor = link.partition("#")
        target = (page.parent / file).resolve() if file else page
        if not target.exists() or (anchor and anchor not in anchors(target.read_text(encoding="utf-8"))):
            broken.add(f"{page.name}:{link}")
check("links lead somewhere", broken)

# The command-line tool
shown = subprocess.run([sys.argv[1], "--help"], capture_output=True, text=True)
options = set(re.findall(r"^  (--[a-z0-9-]+)", shown.stdout + shown.stderr, re.M)) | {"--version", "--list-devices"}
check("command-line.md lists every option", {o for o in options if f"`{o}" not in TEXT["command-line.md"]})
unknown = set()
for name, text in TEXT.items():
    for command in re.findall(r"(?:^|[|;] *|^ +)garudascope(?:\.exe)? (--[^|\n`]*)", text, re.M):
        unknown |= {f"{name}:{o}" for o in re.findall(r"(--[a-z0-9-]+)", command) if o not in options}
check("examples use only existing options", unknown)

# The C header
header = (ROOT / "include/garudascope/garudascope.h").read_text(encoding="utf-8")
names = set(re.findall(r"\b(gscope_\w+)\(", header)) | set(re.findall(r"\b(GSCOPE_(?:ERR_\w+|OK|AGAIN|END))\b", header))
check("api.md names every function and status", {n for n in names if n not in TEXT["api.md"]})
config = re.search(r"typedef struct gscope_config \{(.*?)\}", header, re.S)[1]
members = {m for line in re.sub(r"/\*.*?\*/", "", config, flags=re.S).split(";") for m in re.findall(r"(\w+)(?=,|$)", line.strip())}
check("api.md describes every setting", {m for m in members if m and m != "struct_size" and f"`{m}`" not in TEXT["api.md"]})

# The FFmpeg filter
table = (ROOT / "ffmpeg/vf_garudascope.c").read_text(encoding="utf-8")
filter_options = set(re.findall(r'^    \{ "(\w+)",.*OFFSET', table, re.M))
check("ffmpeg.md lists every filter option", {o for o in filter_options if f"`{o}`" not in TEXT["ffmpeg.md"]})
used = {f"{n}:{o}" for n, t in TEXT.items() for group in re.findall(r"garudascope=((?:\w+=[\w.]+:?)+)", t)
        for o in re.findall(r"(\w+)=", group) if o not in filter_options}
check("filter examples use only existing options", used)

# The Python package
tree = ast.parse((ROOT / "python/garudascope/_analyzer.py").read_text(encoding="utf-8"))
analyzer = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Analyzer")
methods = {n.name: n for n in analyzer.body if isinstance(n, ast.FunctionDef)}
wanted = {a.arg for a in methods["__init__"].args.kwonlyargs} | {m for m in methods if not m.startswith("_")}
check("python.md names every option and method", {w for w in wanted if not re.search(rf"\b{w}\b", TEXT["python.md"])})
bad = set()
for name, text in TEXT.items():
    for i, block in enumerate(re.findall(r"^```python\n(.*?)^```", text, re.S | re.M)):
        try:
            ast.parse(block)
        except SyntaxError as e:
            bad.add(f"{name}, block {i}: {e}")
check("Python examples are valid", bad)

sys.exit(bool(failed))
