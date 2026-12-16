# GarudaScope - video encoding complexity analysis
# Copyright (C) 2026 RudraStream
# Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
# SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
"""End-to-end tests for the garudascope tool. Standard library only.
Usage: cli_test.py <path to garudascope>"""
import array, csv, json, math, os, random, re, subprocess, sys, tempfile

TOOL = os.path.abspath(sys.argv[1])
W, H = 320, 192
failed = 0


def check(name, ok, info=""):
    global failed
    failed += not ok
    print(("PASS  " if ok else "FAIL  ") + name + ("" if ok else f"  {info}"))


def scene(seed, k):
    """Textured luma in 8-bit scale that pans one pixel per frame."""
    r = random.Random(seed)
    fx, fy, amp, base = r.uniform(.05, .6), r.uniform(.05, .6), r.randint(20, 60), r.randint(80, 160)
    cols = [math.sin(fx * (x + k)) for x in range(W)]
    return [int(base + amp * c * s) for s in (math.sin(fy * y) for y in range(H)) for c in cols]


def video(path, frames, depth=8, colour="420", extra="", tail=b""):
    tag = colour + ("" if depth == 8 else ("" if colour == "mono" else "p") + str(depth))
    scale = 1 << depth - 8
    grey = 0 if colour == "mono" else W * H // 2
    with open(path, "wb") as f:
        f.write(f"YUV4MPEG2 W{W} H{H} F10:1 Ip A1:1 C{tag}{extra}\n".encode())
        for luma in frames:
            samples = array.array("B" if depth == 8 else "H", [v * scale for v in luma] + [128 * scale] * grey)
            if depth > 8 and sys.byteorder == "big":
                samples.byteswap()
            f.write(b"FRAME\n" + samples.tobytes())
        f.write(tail)


def run(*args, stdin=None):
    p = subprocess.run([TOOL, *map(str, args)], stdin=stdin, capture_output=True, text=True, errors="replace", timeout=120)
    return p.returncode, p.stdout + p.stderr


def rows(path):
    with open(path, newline="") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def column(path, name):
    return [r[name] for r in rows(path)]


def near(a, b, tolerance):
    return all(abs(x - y) <= tolerance * max(abs(x), abs(y), 1e-3) for x, y in zip(a, b)) and len(a) == len(b)


with tempfile.TemporaryDirectory() as d:
    os.chdir(d)
    clip = [scene(1, k) for k in range(12)] + [scene(2, k) for k in range(13)]
    for depth in (8, 10, 12):
        video(f"{depth}.y4m", clip, depth)

    code, out = run("--input", "8.y4m", "--frames-csv", "a.csv", "--siti-csv", "siti.csv", "--shots-csv", "shot.csv",
                    "--segments-csv", "seg.csv", "--yuview", "yuview.csv", "--report", "report.html")
    check("run with every output", code == 0 and len(rows("a.csv")) == 25, out)
    diff = [b - a for a, b in zip(clip[4], clip[5])]
    mean = sum(diff) / len(diff)
    ti = math.sqrt(sum((v - mean) ** 2 for v in diff) / len(diff))
    got = column("siti.csv", "TI")
    check("TI is the deviation of the frame difference", got[0] == 0 and abs(got[5] - ti) < 1e-3, (got[5], ti))
    check("the one cut is found", column("shot.csv", "first_frame") == [0, 12], column("shot.csv", "first_frame"))
    check("segments cover every frame", column("seg.csv", "frames") == [10, 10, 5])
    tc = column("a.csv", "temporal")
    check("a segment is the mean of its frames", near([sum(tc[10:20]) / 10], column("seg.csv", "temporal")[1:2], 1e-4))
    with open("report.html", encoding="utf-8") as f:
        data = json.loads(re.search(r"<script>const D=(\{.*\});", f.read()).group(1))
    check("report data", len(data["E"]) == 25 and len(data["maps"]) == 25 and data["shots"] == [0, 12])
    used = set(re.findall(r"\bD\.(\w+)", open("report.html", encoding="utf-8").read()))
    check("report script uses only fields that exist", used <= set(data) and len(used) > 8, used - set(data))
    check("YUView rows", sum(1 for line in open("yuview.csv") if line[0] != "%") == 25 * 60 * 2)

    same = True
    for options in (["--threads", 1], ["--threads", 7], ["--simd", "baseline"], ["--device", "auto"]):
        run("--input", "8.y4m", "--frames-csv", "b.csv", "--segments-csv", "seg2.csv", *options)
        same = same and open("a.csv").read() == open("b.csv").read() and open("seg.csv").read() == open("seg2.csv").read()
    check("results do not depend on threads, SIMD or device", same)
    for options in (["--block", 8], ["--block", 16], ["--full-res"], ["--full-res", "--block", 8], ["--block", 64], ["--full-res", "--block", 64]):
        run("--input", "10.y4m", "--frames-csv", "b.csv", *options)
        for path in ("baseline", "avx2", "avx512"):
            code, out = run("--input", "10.y4m", "--frames-csv", "b2.csv", "--simd", path, *options)
            if code == 1 and "does not support the requested SIMD level" in out:
                continue
            check(f"same on path {path}: " + " ".join(map(str, options)), code == 0 and open("b.csv").read() == open("b2.csv").read(), out)
    for depth in (10, 12):
        run("--input", f"{depth}.y4m", "--frames-csv", "b.csv")
        check(f"8 and {depth} bit agree", all(near(column("a.csv", c), column("b.csv", c), 0.002) for c in ("spatial", "temporal", "level")))

    # HDR: 10-bit PQ stripes around a known luminance, limited range
    def pq(nits):
        y = (nits / 10000) ** (2610 / 16384)
        return ((3424 / 4096 + 2413 / 128 * y) / (1 + 2392 / 128 * y)) ** (2523 / 32)
    energies = []
    for nits in (1, 10, 100, 1000):
        for name, low, span in (("limited", 64, 876), ("full", 0, 1023)):
            codes = [round(low + span * pq(nits * f)) for f in (.8, 1.2)]
            luma = array.array("H", [codes[(x // 4 + y // 4) % 2] for y in range(H) for x in range(W)] + [512] * (W * H // 2))
            with open("hdr.yuv", "wb") as f:
                f.write(luma.tobytes())
            run("--input", "hdr.yuv", "--size", f"{W}x{H}", "--depth", 10, "--transfer", "pq",
                "--range", name, "--luminance-csv", "hdr.csv", "--frames-csv", "b.csv")
            r = rows("hdr.csv")[0]
            check(f"PQ {name} range, {nits} nits", near([r["avg_nits"], r["peak_nits"]], [nits, 1.2 * nits], 0.02), r)
            energies.append(rows("b.csv")[0]["spatial"])
    # Threads share the rows of a frame; nothing may depend on how
    big = ["--input", "big.yuv", "--size", "1282x722", "--depth", 10, "--transfer", "hlg", "--siti"]
    with open("big.yuv", "wb") as f:
        noise = random.Random(3)
        row = [noise.randrange(64, 940) for _ in range(9000)]
        for n in range(4):
            samples = array.array("H", (row[(x + 3 * n) % 1282 + (y * 37) % 7000] for y in range(722) for x in range(1282)))
            samples.extend(row[(x * 5 + n) % 8999] // 4 + 384 for x in range(641 * 361 * 2))
            f.write(samples.tobytes())
    seen = set()
    for threads in (1, 2, 5, 16):
        code, out = run(*big, "--threads", threads, "--frames-csv", "t1.csv", "--luminance-csv", "t2.csv", "--siti-csv", "t3.csv", "--yuview", "t4.csv")
        seen.add((code, *(open(f"t{i}.csv").read() for i in (1, 2, 3, 4))))
    check("large HDR frames do not depend on threads", len(seen) == 1 and next(iter(seen))[0] == 0, out)

    # Pure red with 1000 nits: the largest component is far above the luminance
    r = pq(1000)
    codes = [round(64 + 876 * .2627 * r), round(512 - 896 * .2627 * r / 1.8814), round(512 + 896 * .7373 * r / 1.4746)]
    with open("red.yuv", "wb") as f:
        f.write(array.array("H", [codes[0]] * (W * H) + [codes[1]] * (W * H // 4) + [codes[2]] * (W * H // 4)).tobytes())
    red = ["--input", "red.yuv", "--size", f"{W}x{H}", "--depth", 10, "--transfer", "pq", "--luminance-csv", "red.csv"]
    code, out = run(*red)
    r = rows("red.csv")[0]
    check("luminance and light level of pure red", near([r["avg_nits"], r["peak_rgb_nits"], r["avg_rgb_nits"]], [262.7, 1000, 1000], 0.02), r)
    check("MaxCLL in the summary", re.search(r"MaxCLL (9[89]\d|10[01]\d) nits, MaxFALL (9[89]\d|10[01]\d) nits", out), out)
    code, out = run(*red, "--chroma-position", "left")
    check("chroma position does not matter for plain colour", code == 0 and rows("red.csv")[0] == r, out)
    code, out = run(*red, "--luma-only")
    check("no light level without chroma", code == 0 and rows("red.csv")[0]["peak_rgb_nits"] == 0 and "MaxCLL" not in out, out)
    check("dark HDR texture has energy", min(energies) > 0.02, energies)
    video("range.y4m", clip[:1], 10, extra=" XCOLORRANGE=FULL")
    run("--input", "range.y4m", "--transfer", "pq", "--luminance-csv", "h1.csv")
    run("--input", "range.y4m", "--transfer", "pq", "--luminance-csv", "h2.csv", "--range", "full")
    check("range is read from Y4M", open("h1.csv").read() == open("h2.csv").read())

    video("mono.y4m", clip[:3], colour="mono")
    code, out = run("--input", "mono.y4m", "--frames-csv", "b.csv")
    check("monochrome input", code == 0 and len(rows("b.csv")) == 3, out)
    video("cut.y4m", clip[:3], tail=b"FRAME\n" + b"\0" * 100)
    with open("cut.y4m", "rb") as f:
        code, out = run("--y4m", "--input", "-", "--frames-csv", "b.csv", stdin=f)
    check("standard input, incomplete last frame dropped", code == 0 and len(rows("b.csv")) == 3, out)
    run("--input", "8.y4m", "--start", 5, "--count", 4, "--frames-csv", "b.csv")
    check("--start and --count", len(rows("b.csv")) == 4 and near(column("b.csv", "spatial"), column("a.csv", "spatial")[5:9], 1e-6))

    with open("bad.y4m", "w") as f:
        f.write("YUV4MPEG2")
    with open("bad2.y4m", "w") as f:
        f.write("YUV4MPEG2 Wx H64\n")
    for name, want, args in (("missing file", 1, ["--input", "none.y4m"]), ("header without size", 1, ["--input", "bad.y4m"]),
                             ("damaged header", 1, ["--input", "bad2.y4m"]), ("bad number", 2, ["--input", "8.y4m", "--threads", "abc"]),
                             ("unknown option", 2, ["--input", "8.y4m", "--nope"]), ("no input", 2, []),
                             ("unwritable output", 1, ["--input", "8.y4m", "--frames-csv", "no/such/dir.csv"])):
        code, out = run(*args)
        check(f"clean error: {name}", code == want and out.startswith("garudascope: "), (code, out))
    code, out = run("--version")
    print(out.strip())
    check("--version names the processor and the code path", code == 0 and "Processor: " in out and "Code path: CPU, " in out, out)
    os.chdir("/")

print("all passed" if not failed else f"{failed} failed")
sys.exit(bool(failed))
