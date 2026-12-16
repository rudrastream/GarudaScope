# GarudaScope - video encoding complexity analysis
# Copyright (C) 2026 RudraStream
# Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
# SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
"""Predicts which resolution is best at each bitrate of a ladder, and checks it with real encodes.

Every video is encoded at 12 fixed bitrates in 4 resolutions with x264, x265, SVT-AV1 and VVenC. After
scaling back to the original size, VMAF and PSNR show the best resolution for each bitrate, the convex hull. Encoders miss
their bitrates, so qualities are interpolated at exactly the 12 bitrates. Then the
script predicts the same choice from the features of GarudaScope and other analysers, always for
contents that the predictor has not seen.

    python bitrate_ladder.py --check    tries every encoder for a minute or two, then stops
    python bitrate_ladder.py            everything; takes many hours, but can be stopped and started again
    python bitrate_ladder.py --evaluate computes the results again from the encodes that exist

It shares the set-up of compare_analysers.py, which must be in the same folder. FFmpeg needs libx264,
libx265, libsvtav1, libvvenc and libvmaf.
"""
import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import compare_analysers as ca
from compare_analysers import Failed, log, run

HERE = Path(__file__).resolve().parent
KBPS = (145, 300, 600, 900, 1600, 2400, 3400, 4500, 5800, 8100, 11600, 16800)
# Lines that Apple recommends for HEVC at these bitrates (HLS authoring specification)
HLS = (360, 432, 540, 540, 540, 720, 720, 1080, 1080, 1440, 2160, 2160)
SCALES = ((1, 1), (2, 3), (1, 2), (1, 3))  # 1080p: 1080, 720, 540 and 360 lines
MODEL_QPS = (12, 17, 22, 27, 32, 37, 42, 47)
ENCODERS = {"x264": "libx264", "x265": "libx265", "svtav1": "libsvtav1", "vvenc": "libvvenc"}
TITLES = {"x264": "x264", "x265": "x265", "svtav1": "SVT-AV1", "vvenc": "VVenC"}
METRICS = {"vmaf": "VMAF", "psnr": "PSNR"}
KEY_SECONDS = 2


# ------------------------------------------------------------------ encoding

def sizes(v):
    return [(round(v["width"] * a / b / 2) * 2, round(v["height"] * a / b / 2) * 2) for a, b in SCALES]


def variants(encoder):
    """Ways to ask for a constant bitrate, the strictest first. The first one that the encoder accepts is used for everything."""
    if encoder == "svtav1":
        return {"CBR, random access": {}, "CBR, low delay": {"svtav1-params": "pred-struct=1"}}
    if encoder == "vvenc":
        return {"rate control, peak 1.0x": {"peak": 1.0}, "rate control, peak 1.5x": {"peak": 1.5}, "rate control, no peak limit": {"peak": 0}}
    return {"CBR, buffer 1 s": {}}


def options(encoder, how, kbps, rate):
    extra = dict(variants(encoder)[how])
    key = KEY_SECONDS * rate
    peak = extra.pop("peak", 1.0)
    o = ["-c:v", ENCODERS[encoder], "-b:v", f"{kbps}k"]
    if peak:
        o += ["-maxrate", f"{round(kbps * peak)}k"]
    if encoder in ("x264", "x265"):
        o += ["-preset", "medium", "-minrate", f"{kbps}k", "-bufsize", f"{kbps}k",
              f"-{encoder}-params", f"keyint={key}:min-keyint={key}:scenecut=0" + (":log-level=error" if encoder == "x265" else "")]
    elif encoder == "svtav1":
        o += ["-preset", "8", "-bufsize", f"{kbps}k", "-g", str(key)]
    else:
        o += ["-preset", "faster", "-period", str(KEY_SECONDS)]
    for name, value in extra.items():
        o += [f"-{name}", value]
    return o


def raw(size, rate, path):
    return ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{size[0]}x{size[1]}", "-r", rate, "-i", path]


def encode(t, encoder, how, kbps, source, size, rate, frames, out):
    start = time.perf_counter()
    text = run([t["ffmpeg"], "-hide_banner", "-nostats", "-benchmark", "-y", *raw(size, rate, source), "-frames:v", frames,
                *(["-pix_fmt", "yuv420p10le"] if encoder == "vvenc" else []), *options(encoder, how, kbps, rate), out])
    wall = time.perf_counter() - start
    m = re.search(r"utime=([\d.]+)s stime=([\d.]+)s", text)
    # The size of the packets, without the container
    packets = run([t["ffprobe"], "-v", "error", "-select_streams", "v", "-show_entries", "packet=size", "-of", "csv=p=0", out])
    count = [int(x) for x in re.findall(r"\d+", packets)]
    if len(count) < frames:
        raise Failed(f"{encoder} returned {len(count)} of {frames} frames")
    return {"kbps": sum(count) * 8 / 1000 / (frames / rate), "wall": wall, "cpu": float(m[1]) + float(m[2]) if m else None}


def quality(t, coded, v, original, frames, work):
    """VMAF and luma PSNR in the original size, the mean over all frames."""
    w, h = v["width"], v["height"]
    model = "vmaf_4k_v0.6.1" if h >= 2160 else "vmaf_v0.6.1"
    graph = (f"[0:v]scale={w}:{h}:flags=bicubic:sws_dither=none,format=yuv420p,settb=1/{v['rate']},setpts=N[a];[1:v]settb=1/{v['rate']},setpts=N[b];"
             f"[a][b]libvmaf=model=version={model}:feature=name=psnr:n_threads={t['threads']}:log_fmt=json:log_path=quality.json")
    # A relative path, as the colon of a Windows drive would end the option
    run([t["ffmpeg"], "-v", "error", "-y", *coded, *raw((w, h), v["rate"], original), "-lavfi", graph, "-f", "null", "-"], cwd=work)
    frame = [f["metrics"] for f in json.loads((work / "quality.json").read_text())["frames"]]
    if len(frame) != frames:
        raise Failed(f"quality of {len(frame)} instead of {frames} frames")
    return {"vmaf": sum(f["vmaf"] for f in frame) / frames, "psnr": sum(f["psnr_y"] for f in frame) / frames}


def get_ffmpeg(a):
    for f in (a.ffmpeg, shutil.which("ffmpeg")):
        if not f:
            continue
        missing = [n for n in ENCODERS.values() if n not in run([f, "-hide_banner", "-encoders"])]
        if "libvmaf" not in run([f, "-hide_banner", "-filters"]):
            missing.append("libvmaf")
        if missing:
            raise Failed(f"{f} lacks {', '.join(missing)}. A full build of FFmpeg has all of them, on Windows for example: winget install Gyan.FFmpeg\n"
                         "Install it, open a new window and start again, or name the program with --ffmpeg.")
        probe = Path(f).with_name("ffprobe" + Path(f).suffix)
        return f, str(probe) if probe.exists() else ca.program("ffprobe")
    raise Failed("FFmpeg was not found. On Windows: winget install Gyan.FFmpeg")


def check(t, v, work, results, encoders):
    """Finds the settings that each encoder accepts in all four sizes, and shows how well it keeps the bitrate."""
    version = run([t["ffmpeg"], "-version"]).splitlines()[0]
    file = results / "settings.json"
    if file.exists():
        chosen = json.loads(file.read_text())
        if chosen.get("ffmpeg") == version and all(e in chosen for e in encoders):
            return chosen
        if (results / "videos").exists() and any((results / "videos").iterdir()):
            raise Failed(f"The encodes in {results} were made with another FFmpeg or other encoders. Use a new folder with --results.")
    chosen = {"ffmpeg": version}
    frames = min(v["frames"], 2 * v["rate"])
    sources = prepare(t, v, frames, work)
    log(f"Trying the encoders with {frames} frames of {v['name']} at 1600 kbit/s")
    for e in encoders:
        errors = []
        for how in variants(e):
            try:
                rates, vmaf = [], 0
                for source, size in zip(sources, sizes(v)):
                    rates.append(encode(t, e, how, 1600, source, size, v["rate"], frames, work / "check.mkv")["kbps"])
                    vmaf = quality(t, ["-i", "check.mkv"], v, sources[0], frames, work)["vmaf"]
            except Failed as error:
                errors.append(f"{how}: {error}")
                continue
            chosen[e] = how
            log(f"  {TITLES[e]}: {how}; " + ", ".join(f"{s[1]} lines {r:.0f} kbit/s" for s, r in zip(sizes(v), rates)) + f"; VMAF of the smallest {vmaf:.1f}")
            break
        if e not in chosen:
            raise Failed(f"{TITLES[e]} accepted none of the settings.\n" + "\n".join(errors))
    file.write_text(json.dumps(chosen, indent=1))
    return chosen


def prepare(t, v, frames, work):
    """The clip with 8 bit in all four sizes."""
    files = []
    for i, size in enumerate(sizes(v)):
        out = work / f"size{i}.yuv"
        if i == 0:
            source = ["-f", "rawvideo", "-pix_fmt", "yuv420p10le" if v["ten"] else "yuv420p", "-s", f"{size[0]}x{size[1]}", "-r", v["rate"], "-i", v["path"]]
            change = ["-vf", "scale=sws_dither=none,format=yuv420p"] if v["ten"] else []
        else:
            source, change = raw(sizes(v)[0], v["rate"], files[0]), ["-vf", f"scale={size[0]}:{size[1]}:flags=lanczos:sws_dither=none,format=yuv420p"]
        run([t["ffmpeg"], "-v", "error", "-y", *source, "-frames:v", frames, *change, "-f", "rawvideo", out])
        if out.stat().st_size != size[0] * size[1] * 3 // 2 * frames:
            raise Failed("a scaled video has a wrong size")
        files.append(out)
    return files


# ------------------------------------------------------------------ features

def analyse(t, v, files, frames, work):
    """GarudaScope in all four sizes, the loss by scaling alone, and the features of the other analysers."""
    import pandas as pd
    out, start = {"sizes": []}, time.perf_counter()
    for file, size in zip(files, sizes(v)):
        common = [t["garudascope"], "--quiet", "--input", file, "--size", f"{size[0]}x{size[1]}", "--frames-csv", work / "g.csv"]
        run(common)
        g = pd.read_csv(work / "g.csv")
        one = {"spatial": float(g.spatial.mean()), "temporal": float(g.temporal[1:].mean()), "rate": [], "psnr": []}
        for qp in MODEL_QPS:
            run([*common, "--qp", qp])
            g = pd.read_csv(work / "g.csv")
            one["rate"].append(float(g.rate.mean()) * size[0] * size[1] * v["rate"] / 1000)  # kbit/s
            one["psnr"].append(float(g.psnr.mean()))
        out["sizes"].append(one)
    out["seconds"] = time.perf_counter() - start
    for file, size, one in zip(files, sizes(v), out["sizes"]):
        one["scaled"] = {"vmaf": 100.0, "psnr": 100.0} if file == files[0] else quality(t, raw(size, v["rate"], file.name), v, files[0], frames, work)
    clip = dict(v, frames=frames)
    out["others"] = ca.features(clip, files[0], t, work)
    run([t["garudascope"], "--quiet", "--input", files[0], "--size", f"{v['width']}x{v['height']}", "--siti-csv", work / "s.csv"])
    s = pd.read_csv(work / "s.csv")
    out["others"].update(SI=float(s.SI.mean()), TI=float(s.TI[1:].mean()))
    return out


def measure(v, a, t, results, progress):
    frames = min(v["frames"], round(a.seconds * v["rate"]))
    file = results / "videos" / f"{v['name']}.json"
    file.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(file.read_text()) if file.exists() else {}
    setup = {"frames": frames, "kbps": KBPS, "scales": SCALES, "version": 1}
    setup = json.loads(json.dumps(setup))
    if data.get("setup") != setup:
        data = {"setup": setup, "encodes": {}}
    if data.get("build") != t["build"]:
        data.pop("analysis", None)

    def save():
        new = file.with_suffix(".new")
        new.write_text(json.dumps(data))
        new.replace(file)

    todo = [(e, i, k) for e in a.encoders for i in range(len(SCALES)) for k in KBPS if f"{e}_{i}_{k}" not in data["encodes"]]
    progress["left"] -= len(SCALES) * len(KBPS) * len(a.encoders) - len(todo)
    if todo or "analysis" not in data:
        work = results / "work"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        files = prepare(t, v, frames, work)
        if "analysis" not in data:
            log("  features")
            data["analysis"], data["build"] = analyse(t, v, files, frames, work), t["build"]
            save()
        for e, i, k in todo:
            start = time.perf_counter()
            one = encode(t, e, t["settings"][e], k, files[i], sizes(v)[i], v["rate"], frames, work / "coded.mkv")
            one.update(quality(t, ["-i", "coded.mkv"], v, files[0], frames, work))
            data["encodes"][f"{e}_{i}_{k}"] = one
            save()
            progress["left"] -= 1
            log(f"  {TITLES[e]}, {sizes(v)[i][1]} lines, {k} kbit/s: {one['kbps']:.0f} kbit/s, VMAF {one['vmaf']:.1f}, PSNR {one['psnr']:.1f} "
                f"({time.perf_counter() - start:.0f} s; {progress['left']} encodes to go)")
        shutil.rmtree(work, ignore_errors=True)
    return data


# ------------------------------------------------------------------ ladders

def at_bitrates(d, encoder, metric):
    """Quality of each size at exactly the bitrates of the ladder.

    Encoders miss a bitrate, some by far, so the quality is interpolated between the real bitrates of the encodes. Where
    a size needs more than the bitrate even at its lowest setting, it has no value there."""
    import numpy as np
    out = np.full((len(SCALES), len(KBPS)), np.nan)
    for i in range(len(SCALES)):
        points = sorted((d["encodes"][f"{encoder}_{i}_{k}"]["kbps"], d["encodes"][f"{encoder}_{i}_{k}"][metric]) for k in KBPS)
        rate, q = np.log([p[0] for p in points]), np.maximum.accumulate([p[1] for p in points])
        for n, k in enumerate(KBPS):
            if math.log(k) >= rate[0] - math.log(1.02):
                out[i, n] = np.interp(math.log(k), rate, q)
    return out


def rungs(d, encoder):
    """Bitrates that at least one size reaches"""
    return [n for n in range(len(KBPS)) if usable(d, encoder, n)]


def usable(d, encoder, n):
    return [i for i in range(len(SCALES)) if not math.isnan(d["quality"][encoder, "psnr"][i, n])]


def allowed(d, encoder, n, i):
    """The chosen size, or the next smaller one that reaches the bitrate, or the next larger one."""
    sizes_ = usable(d, encoder, n)
    return next((j for j in sizes_ if j >= i), sizes_[-1])


def value(d, encoder, i, n, metric):
    return float(d["quality"][encoder, metric][i, n])


def hull(d, encoder, metric):
    return [max(usable(d, encoder, n), key=lambda i: value(d, encoder, i, n, metric)) if usable(d, encoder, n) else 0 for n in range(len(KBPS))]


def switch_points(d, encoder, metric):
    """log2 of the bitrate from which each larger size is better, in bits per pixel of the original.

    Between two bitrates of the ladder the point is interpolated. If the order never changes, the point lies just
    outside the ladder."""
    pixels, points = d["width"] * d["height"] * d["rate"] / 1000, []
    used = rungs(d, encoder)
    x = [math.log2(KBPS[n] / pixels) for n in used]
    for i in range(len(SCALES) - 1):
        gain = []
        for n in used:
            ok = usable(d, encoder, n)
            gain.append(-100.0 if i not in ok else 0.0 if i + 1 not in ok else value(d, encoder, i, n, metric) - value(d, encoder, i + 1, n, metric))
        # The cut with the fewest contradictions, weighted by their size
        cost = [sum(max(g, 0) for g in gain[:n]) + sum(max(-g, 0) for g in gain[n:]) for n in range(len(used) + 1)]
        n = cost.index(min(cost))
        if n == 0:
            points.append(x[0] - 0.5)
        elif n == len(used):
            points.append(x[-1] + 0.5)
        else:
            lo, hi = min(gain[n - 1], 0), max(gain[n], 0)
            share = 0.5 if lo <= -100 or hi == lo else -lo / (hi - lo)
            points.append(x[n - 1] + share * (x[n] - x[n - 1]))
    return points


def from_points(d, points):
    """Sizes of the ladder for switching points; larger sizes must not start before smaller ones."""
    pixels, out = d["width"] * d["height"] * d["rate"] / 1000, []
    points = [max(points[i:]) for i in range(len(points))]
    for k in KBPS:
        x = math.log2(k / pixels)
        out.append(next((i for i, p in enumerate(points) if x >= p), len(points)))
    return out


def regression(train, d, encoder, metric, names):
    """Switching points from a linear model of the logarithms of the original height and of some features."""
    import numpy as np
    def row(x):
        return [1.0, math.log2(x["height"])] + [math.log2(max(x["features"][n], 1e-4)) for n in names]
    A, Y = np.array([row(x) for x in train]), np.array([x["points"][encoder, metric] for x in train])
    centre, spread = A[:, 1:].mean(0), A[:, 1:].std(0) + 1e-9
    A[:, 1:] = (A[:, 1:] - centre) / spread
    # A light ridge, as there are few videos; the constant is not held back.
    w = np.linalg.solve(A.T @ A + np.diag([0.0] + [1.0] * (A.shape[1] - 1)), A.T @ Y)
    x = np.array(row(d))
    x[1:] = (x[1:] - centre) / spread
    return from_points(d, list(x @ w))


def model_points(d, metric="psnr"):
    """The choice of GarudaScope's encoder model alone: for each bitrate, the size with the least error from coding and scaling."""
    import numpy as np
    def choose(factor):
        out = []
        for k in KBPS:
            best, pick = -1.0, len(SCALES) - 1
            for i, s in enumerate(d["analysis"]["sizes"]):
                r = np.log2(np.maximum(np.array(s["rate"][::-1]) * factor, 1e-3))  # rising
                p = np.array(s["psnr"][::-1])
                x = math.log2(k)
                if x < r[0]:
                    continue  # the size needs more even at the highest QP
                coded = float(np.interp(x, r, p))
                total = -10 * math.log10(10 ** (-coded / 10) + 10 ** (-s["scaled"]["psnr"] / 10))
                if total > best:
                    best, pick = total, i
            out.append(pick)
        return out
    return choose


def model_with_factor(train, d, encoder, metric):
    """The same with one number, the efficiency of the encoder, learnt from other videos of the same size."""
    import numpy as np
    train = [x for x in train if x["height"] == d["height"]] or train
    best = None
    for step in range(-12, 13):
        f = 2 ** (step / 4)
        loss = sum(np.mean(losses(x, encoder, metric, x["model"](f))) for x in train)
        if best is None or loss < best[0] - 1e-9 or (abs(loss - best[0]) <= 1e-9 and abs(step) < abs(best[2])):
            best = (loss, f, step)
    return d["model"](best[1])


def static(train, d, encoder, metric):
    """One ladder for all: at each bitrate the size that is best on average for other videos of the same size."""
    same = [x for x in train if x["height"] == d["height"]] or train
    def mean(i, n):
        return sum(value(x, encoder, allowed(x, encoder, n, i), n, metric) for x in same if usable(x, encoder, n))
    return [max(range(len(SCALES)), key=lambda i: mean(i, n)) for n in range(len(KBPS))]


def recommended(d):
    """The sizes closest to those of the HLS authoring specification"""
    return [min(range(len(SCALES)), key=lambda i: abs(math.log(sizes(d)[i][1] / min(h, d["height"])))) for h in HLS]


def losses(d, encoder, metric, picks):
    best = hull(d, encoder, metric)
    return [value(d, encoder, best[n], n, metric) - value(d, encoder, allowed(d, encoder, n, picks[n]), n, metric) for n in rungs(d, encoder)]


def bd_rate(d, encoder, metric, picks, reference):
    """Bitrate in percent that the picks need more than the reference for the same quality."""
    import numpy as np
    from scipy.interpolate import PchipInterpolator
    def curve(sizes_):
        rate, q = [], []
        for n in rungs(d, encoder):
            one = value(d, encoder, allowed(d, encoder, n, sizes_[n]), n, metric)
            if not q or one > q[-1] + 1e-3:
                rate.append(KBPS[n])
                q.append(one)
        return np.log(rate), np.array(q)
    (ra, qa), (rb, qb) = curve(picks), curve(reference)
    lo, hi = max(qa[0], qb[0]), min(qa[-1], qb[-1])
    if len(qa) < 3 or len(qb) < 3 or hi <= lo:
        return float("nan")
    x = np.linspace(lo, hi, 400)
    return float(100 * (math.exp(np.mean(PchipInterpolator(qa, ra)(x) - PchipInterpolator(qb, rb)(x))) - 1))


METHODS = {
    "hull": "Convex hull (all 48 encodes)",
    "scores": "GarudaScope, scores",
    "model": "GarudaScope, encoder model, no training",
    "factor": "GarudaScope, encoder model, one factor",
    "vca": "VCA E, h",
    "evca": "EVCA SC, TC",
    "siti": "SI, TI",
    "mean": "Bits per pixel, learnt",
    "static": "One ladder per original size, learnt",
    "hls": "Recommended ladder (HLS)",
    "native": "Always the original size",
}
LEARNT = {"scores": ("spatial", "temporal"), "vca": ("vca_E", "vca_h"), "evca": ("evca_SC", "evca_TC"), "siti": ("SI", "TI"), "mean": ()}


def choices(videos, d, encoder, metric):
    train = [x for x in videos if x["content"] != d["content"]]
    out = {"hull": hull(d, encoder, metric), "native": [0] * len(KBPS), "hls": recommended(d), "static": static(train, d, encoder, metric),
           "model": d["model"](1.0), "factor": model_with_factor(train, d, encoder, metric)}
    for name, features in LEARNT.items():
        out[name] = regression(train, d, encoder, metric, features)
    return out


def evaluate(videos, encoders, results, info):
    import numpy as np
    import pandas as pd
    for d in videos:
        s = d["analysis"]["sizes"]
        d["features"] = {**d["analysis"]["others"], "spatial": s[0]["spatial"], "temporal": s[0]["temporal"]}
        d["quality"] = {(e, m): at_bitrates(d, e, m) for e in encoders for m in METRICS}
        d["points"] = {(e, m): switch_points(d, e, m) for e in encoders for m in METRICS}
        d["model"] = model_points(d)
    if len({d["content"] for d in videos}) < 4:
        log("At least four different contents are needed for the evaluation.")
        return
    rows, ladders = [], []
    for d in videos:
        for e in encoders:
            for m in METRICS:
                picks = choices(videos, d, e, m)
                for method, p in picks.items():
                    lost, best = losses(d, e, m, p), picks["hull"]
                    used = rungs(d, e)
                    real, best = [allowed(d, e, n, p[n]) for n in used], [best[n] for n in used]
                    # Where two sizes are as good as equal, either is right.
                    right = [a == b or x < (0.5 if m == "vmaf" else 0.05) for a, b, x in zip(real, best, lost)]
                    rows.append({"video": d["name"], "content": d["content"], "height": d["height"], "encoder": e, "metric": m, "method": method,
                                 "loss": float(np.mean(lost)), "worst": float(max(lost)), "same": 100 * float(np.mean([a == b for a, b in zip(real, best)])),
                                 "right": 100 * float(np.mean(right)), "bd_hull": bd_rate(d, e, m, p, picks["hull"]), "bd_static": bd_rate(d, e, m, p, picks["static"])})
                    ladders.append({"video": d["name"], "encoder": e, "metric": m, "method": method, **{KBPS[n]: sizes(d)[i][1] for n, i in zip(used, real)}})
    table = pd.DataFrame(rows)
    table.to_csv(results / "ladder_results.csv", index=False)
    pd.DataFrame(ladders).to_csv(results / "ladders.csv", index=False)

    # Intervals: draw whole contents, the mean over the encoders; loss of each method minus that of GarudaScope's scores
    rng, lines = np.random.default_rng(1), []
    for m in METRICS:
        part = table[table.metric == m]
        wide = part.groupby(["content", "method"]).loss.mean().unstack()
        draws = rng.integers(0, len(wide), (2000, len(wide)))
        for method in METHODS:
            q = part[part.method == method]
            gap = (wide[method] - wide["scores"]).to_numpy()
            low, high = np.percentile(gap[draws].mean(axis=1), [2.5, 97.5])
            lines.append({"metric": m, "method": method, "loss": q.loss.mean(), "worst": q.worst.max(), "same": q["same"].mean(), "right": q.right.mean(),
                          "bd_hull": q.bd_hull.mean(), "bd_static": q.bd_static.mean(), "low": low, "high": high,
                          **{f"loss_{e}": q[q.encoder == e].loss.mean() for e in encoders}, **{f"bd_{e}": q[q.encoder == e].bd_hull.mean() for e in encoders}})
    total = pd.DataFrame(lines)
    total.to_csv(results / "ladder_summary.csv", index=False)
    figure(videos, encoders, results)
    page(total, encoders, results, info)
    part = total[total.metric == "vmaf"].set_index("method")
    print("\nMean over videos and encoders, for VMAF\n")
    print(part[["loss", "right", "bd_hull", "bd_static"]].rename(index=METHODS).round(2).rename(
        columns={"loss": "VMAF lost", "right": "right size, %", "bd_hull": "BD-rate to hull, %", "bd_static": "to learnt ladder, %"}).to_string(), "\n")


def figure(videos, encoders, results):
    """Quality over bitrate for three videos, from easy to hard."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = sorted(videos, key=lambda d: d["features"]["temporal"])
    shown = [order[0], order[len(order) // 2], order[-1]]
    colours = ["#1F5FA8", "#E08A1E", "#3A8F5C", "#8C8C8C"]
    fig, axes = plt.subplots(len(shown), len(encoders), figsize=(3.4 * len(encoders), 2.7 * len(shown)), squeeze=False, sharex=True, layout="constrained")
    for line, d in zip(axes, shown):
        for ax, e in zip(line, encoders):
            for i, (_, h) in enumerate(sizes(d)):
                one = [d["encodes"][f"{e}_{i}_{k}"] for k in KBPS]
                ax.plot([x["kbps"] for x in one], [x["vmaf"] for x in one], marker=".", color=colours[i], lw=1.2, label=["Original size", "2/3", "1/2", "1/3"][i])
            best = hull(d, e, "vmaf")
            ax.plot([KBPS[n] for n in rungs(d, e)], [value(d, e, best[n], n, "vmaf") for n in rungs(d, e)], color="black", lw=0.8, ls="--", label="Convex hull")
            ax.set_xscale("log")
            ax.set_title(f"{d['content']}, {d['height']} lines, {TITLES[e]}", fontsize=8)
            ax.grid(alpha=0.25)
        line[0].set_ylabel("VMAF")
    for ax in axes[-1]:
        ax.set_xlabel("kbit/s")
    axes[0][0].legend(fontsize=7)
    fig.savefig(results / "ladder_examples.pdf")
    fig.savefig(results / "ladder_examples.png", dpi=130)
    plt.close(fig)


def page(total, encoders, results, info):
    import base64
    parts = []
    for m, title in METRICS.items():
        t = total[total.metric == m].set_index("method")
        head = "<th>" + "</th><th>".join(["Choice of the size", f"{title} lost, mean", "lost, worst", "Same as hull", "Right within " + ("0.5" if m == "vmaf" else "0.05 dB"), "BD-rate to hull",
                                          "BD-rate to the learnt ladder", "Lost more than GarudaScope's scores, 95 %", *[f"lost, {TITLES[e]}" for e in encoders]]) + "</th>"
        body = "".join(f"<tr><td>{METHODS[i]}</td><td>{r.loss:.2f}</td><td>{r.worst:.1f}</td><td>{r['same']:.0f} %</td><td>{r.right:.0f} %</td><td>{r.bd_hull:+.1f} %</td><td>{r.bd_static:+.1f} %</td>"
                       f"<td>{r.low:+.2f} to {r.high:+.2f}</td>" + "".join(f"<td>{r[f'loss_{e}']:.2f}</td>" for e in encoders) + "</tr>" for i, r in t.iterrows())
        parts.append(f"<h2>{title}</h2><table><tr>{head}</tr>{body}</table>")
    image = base64.b64encode((results / "ladder_examples.png").read_bytes()).decode()
    (results / "ladder_report.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Bitrate ladder</title><style>body{font:15px system-ui;max-width:1200px;margin:2em auto;padding:0 1em}"
        "table{border-collapse:collapse}td,th{padding:.3em .6em;border-bottom:1px solid #ccc;text-align:right;font-weight:normal}td:first-child,th:first-child{text-align:left}img{max-width:100%}</style>"
        f"<h1>Which resolution at which bitrate?</h1><p>{info}</p><p>Each choice is made for contents that its predictor has not seen. Lower is better for losses and BD-rates.</p>"
        + "".join(parts) + f"<h2>Examples</h2><img src='data:image/png;base64,{image}'>", encoding="utf-8")


# ------------------------------------------------------------------ main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="*", help="folders with .yuv files; default: hdr_jvet and vtm_video_sequences next to this folder")
    p.add_argument("--check", action="store_true", help="only try the encoders")
    p.add_argument("--evaluate", action="store_true", help="use only the encodes that exist")
    p.add_argument("--seconds", type=float, default=5, help="length of the clips (default: 5)")
    p.add_argument("--min-height", type=int, default=720, help="leave out smaller videos (default: 720)")
    p.add_argument("--encoders", nargs="+", default=list(ENCODERS), choices=list(ENCODERS), help="default: all four")
    p.add_argument("--results", help="folder for the results (default: results-ladder)")
    p.add_argument("--garudascope", help="path of garudascope.exe")
    p.add_argument("--ffmpeg", help="path of an ffmpeg with all encoders and libvmaf")
    a = p.parse_args()
    a.frames = 0
    ca.enter_environment(__file__)

    folders = [Path(f) for f in a.folders] or ca.default_folders()
    results = Path(a.results or HERE / "results-ladder").resolve()
    results.mkdir(parents=True, exist_ok=True)
    videos = [v for v in ca.find_videos(folders, a) if v["height"] >= a.min_height]
    if not videos:
        raise Failed("No videos were found. Name their folders on the command line.")
    done, failed = [], []
    if a.evaluate:
        for v in videos:
            file = results / "videos" / f"{v['name']}.json"
            data = json.loads(file.read_text()) if file.exists() else {}
            if "analysis" in data and all(f"{e}_{i}_{k}" in data["encodes"] for e in a.encoders for i in range(len(SCALES)) for k in KBPS):
                done.append({**v, **data})
        settings = json.loads((results / "settings.json").read_text())
    else:
        ffmpeg, ffprobe = get_ffmpeg(a)
        ca.use_fast_cores()
        t = {"ffmpeg": ffmpeg, "ffprobe": ffprobe, "garudascope": ca.get_garudascope(a), "threads": ca.thread_count()}
        t["build"] = hashlib.sha256(Path(t["garudascope"]).read_bytes()).hexdigest()
        work = results / "work"
        work.mkdir(exist_ok=True)
        settings = t["settings"] = check(t, next((v for v in videos if v["height"] == 1080), videos[0]), work, results, a.encoders)
        if a.check:
            log(f"All encoders work. Start without --check for {len(videos)} videos and {len(videos) * len(a.encoders) * len(SCALES) * len(KBPS)} encodes.")
            return
        t["evca"], t["vca"] = ca.checkout("EVCA", "https://github.com/cd-athena/EVCA.git", ca.EVCA_VERSION), ca.get_vca()
        progress = {"left": len(videos) * len(a.encoders) * len(SCALES) * len(KBPS)}
        log(f"{len(videos)} videos, {progress['left']} encodes")
        for n, v in enumerate(sorted(videos, key=lambda v: v["width"] * v["height"] * v["rate"]), 1):
            log(f"[{n}/{len(videos)}] {v['name']}")
            try:
                done.append({**v, **measure(v, a, t, results, progress)})
            except Failed as e:
                with open(results / "errors.log", "a", encoding="utf-8") as f:
                    f.write(f"{time.ctime()} {v['name']}\n{e}\n\n")
                log(f"  FAILED: {str(e).splitlines()[0]} Details: {results / 'errors.log'}")
                failed.append(v["name"])
    info = (f"{len(done)} videos, clips of up to {a.seconds:g} seconds, bitrates {', '.join(map(str, KBPS))} kbit/s. "
            + "; ".join(f"{TITLES[e]}: {settings[e]}" for e in a.encoders) + f". {settings['ffmpeg']}.")
    evaluate(done, a.encoders, results, info)
    if failed:
        log("These videos failed and are missing: " + ", ".join(failed) + ". Start again to retry them.")
    log(f"Done. Open {results / 'ladder_report.html'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
    try:
        main()
    except Failed as error:
        sys.exit(f"\nStopped: {error}")
    except KeyboardInterrupt:
        sys.exit("\nStopped. Start again to go on from here.")
