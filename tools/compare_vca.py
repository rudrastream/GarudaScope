# GarudaScope - video encoding complexity analysis
# Copyright (C) 2026 RudraStream
# Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
# SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
"""Compares GarudaScope with the Video Complexity Analyzer (VCA) of the ATHENA
laboratory on your own videos. Both tools run as separate programs.

  python tools/compare_vca.py --garudascope build/garudascope --vca path/to/vca \\
      --out results video1.mp4 video2.y4m ...

Needs Python 3.8 and an ffmpeg with libx264 and libx265. Measures:

  bitrate  How well each tool's scores follow the size of x264 and x265 encodes.
  shots    How many cuts each tool finds between clips from different videos.
  speed    Frames per second on one clip, alternating between the tools.

Every video is cut into short clips, spread evenly and scaled to one height.
Writes report.md, clips.csv and results.json."""
import argparse, csv, json, math, os, platform, random, re, statistics, subprocess, sys, tempfile, time

ENCODERS = {"x264": ["-c:v", "libx264", "-preset", "medium", "-crf", "23"],
            "x265": ["-c:v", "libx265", "-preset", "medium", "-crf", "28", "-x265-params", "log-level=error"]}

# The best shot settings found for VCA on the test clips of docs/comparison.md.
TUNED = ["--max-epsthresh", "1000000000", "--min-epsthresh", "1.5", "--max-sadthresh", "200"]
NAMES = {"garudascope": "GarudaScope, default", "vca": "VCA, default", "vca_tuned": "VCA, tuned"}


def run(command, check=True):
    p = subprocess.run([str(c) for c in command], capture_output=True, text=True, errors="replace")
    if check and p.returncode:
        sys.exit(f"failed: {' '.join(map(str, command))}\n{(p.stderr or p.stdout)[-800:]}")
    return p.stdout + p.stderr


def rows(path):
    with open(path, newline="") as f:
        return [{k.strip(): float(v) for k, v in r.items() if k and v not in (None, "")} for r in csv.DictReader(f)]


def mean(values):
    return sum(values) / len(values)


# ---------------------------------------------------------------- statistics

def ranks(v):
    order = sorted(range(len(v)), key=v.__getitem__)
    out, i = [0.0] * len(v), 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2
        i = j + 1
    return out


def pearson(a, b):
    ma, mb = mean(a), mean(b)
    va, vb = sum((x - ma) ** 2 for x in a), sum((y - mb) ** 2 for y in b)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb) if va and vb else 0.0


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def fit(x, y):
    """Least squares with intercept."""
    x = [[1.0] + r for r in x]
    n = len(x[0])
    m = [[sum(r[i] * r[j] for r in x) + (1e-9 if i == j else 0) for j in range(n)] + [sum(r[i] * t for r, t in zip(x, y))] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda k: abs(m[k][i]))
        m[i], m[p] = m[p], m[i]
        for k in range(n):
            if k != i:
                f = m[k][i] / m[i][i]
                m[k] = [a - f * b for a, b in zip(m[k], m[i])]
    return [m[i][n] / m[i][i] for i in range(n)]


def prediction_error(clips, features, target):
    """Median error in percent of log-linear bitrate predictions. Each source video is
    predicted by a model that never saw it."""
    x = [[math.log(c[f] + 1e-3 * scale(clips, f)) for f in features] for c in clips]
    y = [math.log(c[target]) for c in clips]
    errors = []
    for source in sorted({c["source"] for c in clips}):
        train = [i for i, c in enumerate(clips) if c["source"] != source]
        w = fit([x[i] for i in train], [y[i] for i in train])
        errors += [abs(math.exp(w[0] + sum(a * b for a, b in zip(w[1:], x[i])) - y[i]) - 1)
                   for i, c in enumerate(clips) if c["source"] == source]
    return 100 * statistics.median(errors)


def scale(clips, feature):
    return mean([c[feature] for c in clips]) or 1.0


def interval(clips, feature, other, target, rounds=2000):
    """95 % bootstrap interval of the difference in rank correlation, over source videos."""
    groups = {}
    for c in clips:
        groups.setdefault(c["source"], []).append(c)
    rng, names, found = random.Random(1), sorted(groups), []
    for _ in range(rounds):
        pick = [c for n in rng.choices(names, k=len(names)) for c in groups[n]]
        t = [c[target] for c in pick]
        found.append(spearman([c[feature] for c in pick], t) - spearman([c[other] for c in pick], t))
    found.sort()
    return found[int(0.025 * rounds)], found[int(0.975 * rounds) - 1]


# ------------------------------------------------------------------ the tools

class Tools:
    def __init__(self, a):
        self.a = a

    def garudascope(self, video, out, *options):
        return run([self.a.garudascope, "--input", video, *out, *options])

    def vca(self, video, out, *options):
        return run([self.a.vca, "--input", video, *out, *options])


def source(a, video):
    """FFmpeg input options. Raw .yuv files state their format in the name: Name_1920x1080_50.yuv."""
    if not video.lower().endswith(".yuv"):
        return ["-i", video]
    name = os.path.basename(video)
    m = re.search(r"_(\d+)x(\d+)_(\d+)", name)
    if not m:
        sys.exit(f"{name}: raw files need a name like Name_1920x1080_50.yuv")
    ten = "10bit" in name.lower() or name in a.ten_bit
    return ["-f", "rawvideo", "-pix_fmt", "yuv420p10le" if ten else "yuv420p", "-s", f"{m[1]}x{m[2]}", "-r", m[3], "-i", video]


def probe(a, video):
    if video.lower().endswith(".yuv"):
        options = source(a, video)
        w, h = map(int, options[5].split("x"))
        return os.path.getsize(video) // (w * h * 3 // 2 * (2 if "10le" in options[3] else 1)), float(options[7])
    s = json.loads(run([a.ffprobe, "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                        "stream=width,height,avg_frame_rate,nb_read_packets", "-of", "json", video]))["streams"][0]
    num, den = map(int, s["avg_frame_rate"].split("/"))
    return int(s["nb_read_packets"]), num / den


def make_clips(a, work):
    clips = []
    for number, video in enumerate(a.videos):
        frames, rate = probe(a, video)
        count = max(1, min(a.clips, frames // a.frames))
        for k in range(count):
            start = int((frames - a.frames) * k / max(1, count - 1)) if frames > a.frames else 0
            path = os.path.join(work, f"s{number}_{k}.y4m")
            run([a.ffmpeg, "-v", "error", "-y", *source(a, video), "-map", "0:v:0", "-vf",
                 f"select=gte(n\\,{start}),setpts=N/30/TB,scale=-2:{a.height}:flags=lanczos,setsar=1,format=yuv420p",
                 "-r", "30", "-frames:v", a.frames, path])
            clips.append({"source": os.path.basename(video), "clip": k, "path": path})
        print(f"  {os.path.basename(video)}: {count} clip(s)", flush=True)
    return clips


def encoded_bits(a, work, path, encoder, intra, samples):
    out = os.path.join(work, "encode.bin")
    run([a.ffmpeg, "-v", "error", "-y", "-i", path, *ENCODERS[encoder], *(["-g", "1"] if intra else []), "-f",
         "h264" if encoder == "x264" else "hevc", out])
    return 8 * os.path.getsize(out) / samples


def bitrate_test(a, tools, work, clips):
    for c in clips:
        with open(c["path"], "rb") as f:
            header = f.readline().decode()
        w, h = (int(re.search(rf" {k}(\d+)", header)[1]) for k in "WH")
        mine, theirs = os.path.join(work, "g.csv"), os.path.join(work, "v.csv")
        tools.garudascope(c["path"], ["--frames-csv", mine])
        tools.vca(c["path"], ["--complexity-csv", theirs])
        g, v = rows(mine), rows(theirs)
        samples = w * h * len(g)
        c.update(width=w, height=h, frames=len(g))
        # The first frame has no temporal score.
        c["g_spatial"], c["g_temporal"] = mean([r["spatial"] for r in g]), mean([r["temporal"] for r in g[1:]])
        c["v_E"], c["v_h"] = mean([r["E"] for r in v]), mean([r["h"] for r in v[1:]])
        for e in ENCODERS:
            c[e + "_intra"] = encoded_bits(a, work, c["path"], e, True, samples)
            c[e + "_inter"] = encoded_bits(a, work, c["path"], e, False, samples)
    result = {}
    for e in ENCODERS:
        for kind, mine, theirs in (("intra", "g_spatial", "v_E"), ("inter", "g_temporal", "v_h")):
            t = [c[f"{e}_{kind}"] for c in clips]
            result[f"{e}_{kind}"] = {"garudascope": spearman([c[mine] for c in clips], t), "vca": spearman([c[theirs] for c in clips], t),
                                     "difference_95": interval(clips, mine, theirs, f"{e}_{kind}")}
        result[e + "_model"] = {"garudascope": prediction_error(clips, ["g_spatial", "g_temporal"], e + "_inter"),
                                "vca": prediction_error(clips, ["v_E", "v_h"], e + "_inter")}
    return result


def shot_test(a, tools, work, clips):
    rng = random.Random(1)
    size = {}
    edited = {os.path.basename(v) for v in a.edited}
    for c in clips:
        if c["source"] in edited:
            continue
        size.setdefault((c["width"], c["height"]), []).append(c)
    pool = max(size.values(), key=len)
    found = {t: {"cuts": 0, "found": 0, "extra": 0} for t in NAMES}
    joined, listing = os.path.join(work, "joined.y4m"), os.path.join(work, "shots.csv")
    for _ in range(a.joins):
        parts = [rng.choice(pool)]
        while len(parts) < 4:
            c = rng.choice(pool)
            if c["source"] != parts[-1]["source"]:
                parts.append(c)
        with open(joined, "wb") as out:
            for i, c in enumerate(parts):
                with open(c["path"], "rb") as f:
                    header = f.readline()
                    if not i:
                        out.write(header)
                    out.write(f.read())
        cuts, at = [], 0
        for c in parts[:-1]:
            at += c["frames"]
            cuts.append(at)
        tools.garudascope(joined, ["--shots-csv", listing])
        mine = [int(r["first_frame"]) for r in rows(listing)]
        tools.vca(joined, ["--shot-csv", listing])
        theirs = [int(r["Start POC"]) for r in rows(listing)]
        tools.vca(joined, ["--shot-csv", listing], *TUNED)
        tuned = [int(r["Start POC"]) for r in rows(listing)]
        for name, starts in (("garudascope", mine), ("vca", theirs), ("vca_tuned", tuned)):
            hits = sum(c in starts for c in cuts)
            found[name]["cuts"] += len(cuts)
            found[name]["found"] += hits
            found[name]["extra"] += len(set(starts) - {0}) - hits
    return found


def speed_test(a, tools, work):
    video = a.speed_video or a.videos[0]
    result = []
    for height in a.speed_heights:
        clip, scores = os.path.join(work, "speed.y4m"), os.path.join(work, "speed.csv")
        run([a.ffmpeg, "-v", "error", "-y", *source(a, video), "-map", "0:v:0", "-vf", f"scale=-2:{height}:flags=lanczos,format=yuv420p",
             "-frames:v", a.speed_frames, clip])
        setups = [("garudascope", "default", tools.garudascope, []), ("vca", "default", tools.vca, []),
                  ("vca", "E and h only", tools.vca, ["--no-entropy", "--no-edgedensity"])]
        for threads in (1, 0):
            rate = {i: [] for i in range(len(setups))}
            for repeat in range(a.repeats + 1):
                for i, (_, _, tool, options) in enumerate(setups):
                    output = ["--frames-csv" if tool == tools.garudascope else "--complexity-csv", scores]
                    begin = time.perf_counter()
                    tool(clip, output, *options, "--threads", threads)
                    seconds = time.perf_counter() - begin
                    if repeat:  # the first round only warms up the file cache
                        rate[i].append(len(rows(scores)) / seconds)
            for i, (name, mode, _, _) in enumerate(setups):
                result.append({"height": height, "threads": threads or "all", "tool": name, "mode": mode, "fps": statistics.median(rate[i])})
    return result


# ------------------------------------------------------------------- report

def report(a, clips, bitrate, shots, speed, versions):
    n, sources = len(clips), len({c["source"] for c in clips})
    out = [f"Versions: {versions['garudascope']}; VCA {versions['vca']}; {versions['ffmpeg']}.", "",
           f"{n} clips of up to {a.frames} frames from {sources} videos, scaled to height {a.height}.", "",
           "### Agreement with real encodes", "",
           "Spearman rank correlation between the score of a clip and its encoded size. 1 is a perfect ranking.", "",
           "| Encode | Scores | GarudaScope | VCA | Difference, 95 % interval |", "| --- | --- | --- | --- | --- |"]
    for e in ENCODERS:
        for kind, names, label in (("intra", "`spatial` / `E`", "all intra"), ("inter", "`temporal` / `h`", "normal")):
            r = bitrate[f"{e}_{kind}"]
            lo, hi = r["difference_95"]
            out.append(f"| {e}, {label} | {names} | {r['garudascope']:.3f} | {r['vca']:.3f} | {lo:+.3f} to {hi:+.3f} |")
    out += ["", "Median error when the bitrate of a normal encode is predicted from the two scores of each tool, for videos the",
            "model has not seen:", "", "| Encoder | GarudaScope | VCA |", "| --- | --- | --- |"]
    out += [f"| {e} | {bitrate[e + '_model']['garudascope']:.0f} % | {bitrate[e + '_model']['vca']:.0f} % |" for e in ENCODERS]
    out += ["", "### Shot detection", "", "Cuts between clips of different videos, exact frame required.", "",
            "| Tool | Cuts | Found | Other starts reported |", "| --- | --- | --- | --- |"]
    out += [f"| {NAMES[t]} | {s['cuts']} | {s['found']} | {s['extra']} |" for t, s in shots.items()]
    out += ["", "### Speed", "", f"Frames per second from start to exit of the program, reading the file included. Median of {a.repeats} runs on {versions['cpu']}, {os.cpu_count()} logical processors.", "",
            "| Height | Worker threads | GarudaScope | VCA, default | VCA, `E` and `h` only |", "| --- | --- | --- | --- | --- |"]
    for height in a.speed_heights:
        for threads in (1, "all"):
            v = [s["fps"] for s in speed if s["height"] == height and s["threads"] == threads]
            out.append(f"| {height} | {threads} | {v[0]:.0f} | {v[1]:.0f} | {v[2]:.0f} |")
    return "\n".join(out) + "\n"


def cpu_name():
    try:
        return re.search(r"model name\s*: (.*)", open("/proc/cpuinfo").read())[1]
    except (OSError, TypeError):
        return platform.processor() or platform.machine()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("videos", nargs="+")
    p.add_argument("--garudascope", required=True)
    p.add_argument("--vca", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ffmpeg", default="ffmpeg")
    p.add_argument("--ffprobe", default="ffprobe")
    p.add_argument("--clips", type=int, default=5, help="clips per video")
    p.add_argument("--frames", type=int, default=60, help="frames per clip")
    p.add_argument("--height", type=int, default=360)
    p.add_argument("--joins", type=int, default=40, help="joined videos with three cuts each")
    p.add_argument("--edited", type=lambda v: v.split(","), default=[], metavar="A,B",
                   help="videos with cuts of their own, left out of the shot test")
    p.add_argument("--ten-bit", type=lambda v: v.split(","), default=[], metavar="A,B", help="raw videos with 10 bits")
    p.add_argument("--speed-video", help="default: the first video")
    p.add_argument("--speed-heights", type=lambda v: [int(h) for h in v.split(",")], default=[1080], metavar="H,H")
    p.add_argument("--speed-frames", type=int, default=120)
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tools = Tools(a)
    versions = {"garudascope": run([a.garudascope, "--version"]).splitlines()[0], "cpu": cpu_name(),
                "vca": re.search(r"Analyzer (\S+)", run([a.vca, "--help"], check=False))[1], "ffmpeg": " ".join(run([a.ffmpeg, "-version"]).split()[:3])}
    with tempfile.TemporaryDirectory() as work:
        print("Cutting clips", flush=True)
        clips = make_clips(a, work)
        print("Encoding and scoring", flush=True)
        bitrate = bitrate_test(a, tools, work, clips)
        print("Shot detection", flush=True)
        shots = shot_test(a, tools, work, clips)
        for c in clips:
            os.remove(c.pop("path"))
        print("Speed", flush=True)
        speed = speed_test(a, tools, work)
    text = report(a, clips, bitrate, shots, speed, versions)
    with open(os.path.join(a.out, "report.md"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(a.out, "clips.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, clips[0].keys())
        w.writeheader()
        w.writerows(clips)
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump({"versions": versions, "bitrate": bitrate, "shots": shots, "speed": speed}, f, indent=2)
    print(text)


if __name__ == "__main__":
    main()
