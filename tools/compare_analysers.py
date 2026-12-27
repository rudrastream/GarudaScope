# GarudaScope - video encoding complexity analysis
# Copyright (C) 2026 RudraStream
# Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
# SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
"""Compares video complexity analysers: GarudaScope, VCA, EVCA, IVCA and SI/TI.

For every .yuv file in the given folders it
  1. computes the features of every analyser,
  2. encodes the video with x264 and x265 at fixed QP 22, 27, 32 and 37, all-intra and random access,
  3. measures bitrate and encoding time.
Spatial features are then correlated with the all-intra encodes, temporal features with the random
access encodes.

    python compare_analysers.py            everything (an hour or more)
    python compare_analysers.py --quick    30 frames per video, to see that it works

The first run sets up a private Python environment and downloads EVCA and VCA. A stopped run goes on
where it ended. Needs Python 3.10 or newer, git, and CMake with a C++ compiler for VCA.
"""
import argparse
import base64
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE / "tools"
# EVCA loads pytorch-wavelets, which does not ask for all it needs: PyWavelets and the pkg_resources of older setuptools.
PACKAGES = ["numpy", "pandas", "matplotlib", "torch", "torch-dct", "pytorch-wavelets", "PyWavelets", "setuptools<81", "imageio-ffmpeg", "scipy"]
EVCA_VERSION = "c716154"
VCA_VERSION = "f2f470c"
QPS = (22, 27, 32, 37)
ENCODERS = ("x264", "x265")
BLOCK = 32

# Frames that do not belong to the scene
USABLE = {"BasketballDrive_1920x1080_50": 500}

# Configurations: (name, kind of the features that are compared with it)
MODES = {"ai": ("All-intra", "spatial"), "ra": ("Random access", "temporal")}
TARGETS = {"bpp": "Bits per pixel", "time": "Encoding time"}

# column: (name in the report, kind)
FEATURES = {
    "gs_spatial": ("GarudaScope spatial", "spatial"), "vca_E": ("VCA E", "spatial"), "evca_SC": ("EVCA SC", "spatial"),
    "SI": ("SI", "spatial"),
    "gs_temporal": ("GarudaScope temporal", "temporal"), "vca_h": ("VCA h", "temporal"), "evca_TC": ("EVCA TC", "temporal"),
    "ivca_h": ("IVCA h (rebuilt)", "temporal"), "ivca_C": ("IVCA C (rebuilt)", "temporal"), "TI": ("TI", "temporal"),
    "gs_rate": ("GarudaScope rate (QP)", "temporal"),
}
OURS = {"ai": "gs_spatial", "ra": "gs_temporal"}

# IVCA: the paper leaves these open, so they are our choice.
IVCA_WINDOW = 5   # blocks compared at once
IVCA_REACH = 4    # largest displacement in blocks
# From the paper: weights of I frames and of the three layers; GOP of 4, a key frame every 250
IVCA_I, IVCA_LAYERS, IVCA_GOP, IVCA_INTRA = 0.11, (0.04, 0.0001, 0.0005), 4, 250


def column(feature, qp):
    """GarudaScope's rate is estimated for each QP. The other features do not know the QP."""
    return f"{feature}_{qp}" if feature == "gs_rate" else feature


def of_kind(kind):
    return [f for f, (_, k) in FEATURES.items() if k == kind]


class Failed(Exception):
    pass


def log(text):
    print(time.strftime("%H:%M:%S ") + text, flush=True)


def run(command, cwd=None, env=None):
    command = [str(c) for c in command]
    r = subprocess.run(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise Failed(f"{Path(command[0]).name} failed ({r.returncode}):\n  {' '.join(command)}\n{r.stdout[-2500:]}")
    return r.stdout


# ------------------------------------------------------------------ set-up

def enter_environment(script=__file__):
    """Restarts the script in its own environment, which is made on the first run."""
    home = TOOLS / "python"
    python = home / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if Path(sys.prefix).resolve() == home.resolve():
        return
    if sys.version_info < (3, 10):
        sys.exit("Python 3.10 or newer is needed.")
    ready = home / "ready.txt"
    if not ready.exists() or ready.read_text() != " ".join(PACKAGES):
        log("Setting up Python packages. The first time this downloads several hundred MB.")
        run([sys.executable, "-m", "venv", home])
        run([python, "-m", "pip", "install", "--upgrade", "pip"])
        try:
            run([python, "-m", "pip", "install", *PACKAGES])
            run([python, "-c", "import pandas, matplotlib, torch, torch_dct, pytorch_wavelets, imageio_ffmpeg, scipy"])
        except Failed as e:
            raise Failed(f"{e}\nIf PyTorch does not support Python {sys.version_info.major}.{sys.version_info.minor} yet, install Python 3.12, "
                         f"delete {home} and start with: py -3.12 compare_analysers.py")
        ready.write_text(" ".join(PACKAGES))
    sys.exit(subprocess.call([str(python), str(Path(script).resolve()), *sys.argv[1:]]))


def program(name, *places):
    found = shutil.which(name)
    if found:
        return found
    for p in places:
        if Path(p).exists():
            return str(p)
    raise Failed(f"{name} was not found. Please install it and start again.")


def checkout(name, url, version):
    folder = TOOLS / name
    if not (folder / ".git").exists():
        log(f"Downloading {name}")
        run([program("git", r"C:\Program Files\Git\cmd\git.exe"), "clone", "-q", url, folder])
    run([program("git", r"C:\Program Files\Git\cmd\git.exe"), "checkout", "-q", version], cwd=folder)
    return folder


def cmake_build(source, build, *options):
    cmake = program("cmake", r"C:\Program Files\CMake\bin\cmake.exe")
    text = run([cmake, "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release", *options])
    return text + run([cmake, "--build", build, "--config", "Release", "--parallel"])


def find_binary(folder, name):
    name += ".exe" if os.name == "nt" else ""
    for f in sorted(Path(folder).rglob(name)):
        if f.is_file():
            return f
    return None


def get_vca():
    """The VCA program, or None if it cannot be built here."""
    build = TOOLS / "VCA-build"
    found = find_binary(build, "vca")
    if found:
        return found
    try:
        source = checkout("VCA", "https://github.com/cd-athena/VCA.git", VCA_VERSION)
        log("Building VCA")
        # Without assembly: the same numbers, only slower, and NASM is not needed.
        cmake_build(source, build, "-DENABLE_NASM=OFF")
        return find_binary(build, "vca")
    except Failed as e:
        (TOOLS / "VCA-build.log").write_text(str(e), encoding="utf-8")
        log(f"VCA could not be built, see {TOOLS / 'VCA-build.log'}")
        return None


def get_garudascope(a):
    if a.garudascope:
        return Path(a.garudascope)
    for source in (HERE.parent, HERE / "GarudaScope", HERE.parent / "GarudaScope", Path.home() / "Downloads" / "GarudaScope"):
        if (source / "CMakeLists.txt").is_file() and (source / "include" / "garudascope").is_dir():
            found = find_binary(source / "build", "garudascope")
            if not found:
                log("Building GarudaScope")
                cmake_build(source, TOOLS / "GarudaScope-build", "-DGSCOPE_BUILD_TESTS=OFF")
                found = find_binary(TOOLS / "GarudaScope-build", "garudascope")
            return found
    raise Failed("GarudaScope was not found. Name its program with --garudascope.")


def get_ffmpeg(a):
    """An FFmpeg with x264 and x265: the given one, the installed one or one from the packages."""
    import imageio_ffmpeg
    os.environ.pop("IMAGEIO_FFMPEG_EXE", None)  # otherwise the package names another program than its own
    for f in (a.ffmpeg, shutil.which("ffmpeg"), imageio_ffmpeg.get_ffmpeg_exe()):
        if f and all(x in run([f, "-hide_banner", "-encoders"]) for x in ("libx264", "libx265")):
            return f
    raise Failed("No FFmpeg with libx264 and libx265 was found. Name one with --ffmpeg.")


# ------------------------------------------------------------------ videos

def default_folders():
    for base in (HERE, HERE.parent, Path.home() / "Downloads"):
        folders = [base / n for n in ("hdr_jvet", "vtm_video_sequences") if (base / n).is_dir()]
        if folders:
            return folders
    return []


def find_videos(folders, a):
    videos = []
    for folder in folders:
        for path in sorted(Path(folder).glob("*.yuv")):
            m = re.search(r"_(\d+)x(\d+)_(\d+)", path.stem)
            if not m:
                log(f"left out: {path.name}, size and frame rate are not in the name")
                continue
            w, h, rate = map(int, m.groups())
            with open(path, "rb") as f:
                start = f.read(min(w * h, 1 << 20) // 2 * 2)
            # 10-bit samples have small high bytes. Campfire is 10-bit without saying so in its name.
            ten = "_8bit" not in path.stem and bool(start) and max(start[1::2]) <= 3
            frames = path.stat().st_size // (w * h * 3 // 2 * (2 if ten else 1))
            frames = min(frames, USABLE.get(path.stem, frames))
            used = min(frames, a.frames) if a.frames else frames
            if used < min(60, a.frames or 60):
                log(f"left out: {path.name}, it has only {frames} frames")
                continue
            videos.append({"name": path.stem, "path": path, "width": w, "height": h, "rate": rate, "ten": ten, "frames": used,
                           "content": re.sub(r"(Text)?_.*", "", path.stem)})
    return videos


# ------------------------------------------------------------------ features

def ivca(energy):
    """IVCA from its paper (Liao et al., ISCAS 2025), on the block energies of VCA, shape (frames, rows, columns).

    Returns the temporal feature with motion in the feature domain, and the weighted complexity."""
    import numpy as np
    frames, rows, columns = energy.shape
    half = IVCA_WINDOW // 2

    def similarity(now, before, axis):
        """For every block the best normalised correlation of a window along one axis with a shifted one."""
        def windows(x):
            pad = [(0, 0), (0, 0)]
            pad[axis] = (half, half)
            return np.lib.stride_tricks.sliding_window_view(np.pad(x, pad, mode="edge"), IVCA_WINDOW, axis=axis)
        a, b = windows(now), windows(before)
        length_a, length_b = np.sqrt((a * a).sum(-1)), np.sqrt((b * b).sum(-1))
        at, best = np.arange(now.shape[axis]), np.zeros(now.shape)
        for j in range(-IVCA_REACH, IVCA_REACH + 1):
            to = np.clip(at + j, 0, now.shape[axis] - 1)
            dot = (a * np.take(b, to, axis=axis)).sum(-1)
            best = np.maximum(best, dot / np.maximum(length_a * np.take(length_b, to, axis=axis), 1e-12))
        return np.minimum(best, 1.0)

    h, total = [], 0.0
    for p in range(frames):
        if p % IVCA_INTRA == 0:
            total += IVCA_I * energy[p].mean()
        if p == 0:
            continue
        across, down = similarity(energy[p], energy[p - 1], 1), similarity(energy[p], energy[p - 1], 0)
        both = across + down
        mu = np.where(both <= 1, 1 - both, 1 - np.maximum(across, down))
        h.append((mu * np.abs(energy[p] - energy[p - 1])).mean())
        if p % IVCA_INTRA:
            layer = 0 if p % IVCA_GOP == 0 else 1 if p % IVCA_GOP == IVCA_GOP // 2 else 2
            total += IVCA_LAYERS[layer] * h[-1]
    return float(np.mean(h)), float(total / frames)


def features(v, yuv, t, work):
    import numpy as np
    import pandas as pd
    size, out = f"{v['width']}x{v['height']}", {}

    def table(path):
        return pd.read_csv(path, skipinitialspace=True)

    def mean(column, skip=0):
        values = column.to_numpy(float)
        if len(values) != v["frames"]:
            raise Failed(f"{column.name}: {len(values)} rows for {v['frames']} frames")
        return float(values[skip:].mean())

    # EVCA keeps whole groups of frames in memory; the size of the group does not change the result.
    group = 4 if v["height"] > 1080 else 16
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONUTF8="1")
    for method in ("EVCA", "VCA"):
        run([sys.executable, "main.py", "-i", yuv, "-r", size, "-b", BLOCK, "-g", group, "-m", method, "-c", work / "e.csv",
             *(["-bi", "1"] if method == "VCA" else [])], cwd=t["evca"], env=env)
        e = table(work / f"e_{method}_{yuv.stem}.csv")
        if method == "EVCA":
            out.update(evca_SC=mean(e.SC), evca_TC=mean(e.TC, 1))
    energy = table(work / "e_SC_blocks.csv").to_numpy(float).T.reshape(v["frames"], v["height"] // BLOCK, v["width"] // BLOCK)
    out["ivca_h"], out["ivca_C"] = ivca(energy)
    if t["vca"]:
        run([t["vca"], "--input", yuv, "--input-res", size, "--input-fps", v["rate"], "--block-size", BLOCK, "--complexity-csv", work / "v.csv"])
        c = table(work / "v.csv")
        out.update(vca_E=mean(c.E), vca_h=mean(c.h, 1), vca_source="VCA program")
    else:
        out.update(vca_E=mean(e.E), vca_h=mean(e.h, 1), vca_source="EVCA's own VCA mode")
    return out


def garudascope(v, yuv, t, work):
    """Scores of GarudaScope with SI and TI, and its estimates for each QP."""
    import pandas as pd
    run([t["garudascope"], "--quiet", "--input", yuv, "--size", f"{v['width']}x{v['height']}", "--frames-csv", work / "g.csv", "--siti-csv", work / "s.csv"])
    g, s = pd.read_csv(work / "g.csv"), pd.read_csv(work / "s.csv")
    if len(g) != v["frames"]:
        raise Failed(f"{len(g)} rows for {v['frames']} frames")
    # The first frame has no temporal features.
    out = {"gs_spatial": float(g.spatial.mean()), "gs_temporal": float(g.temporal[1:].mean()), "SI": float(s.SI.mean()), "TI": float(s.TI[1:].mean())}
    for q in QPS:
        try:
            run([t["garudascope"], "--quiet", "--input", yuv, "--size", f"{v['width']}x{v['height']}", "--qp", q, "--frames-csv", work / "q.csv"])
        except Failed as e:
            if "unknown option '--qp'" in str(e):
                raise SystemExit("\nThis garudascope is too old: it has no --qp. Build the current version and start again.")
            raise
        g = pd.read_csv(work / "q.csv")
        if len(g) != v["frames"]:
            raise Failed(f"{len(g)} rows for {v['frames']} frames")
        out[f"gs_rate_{q}"] = float(g.rate.mean())
    return out


# ------------------------------------------------------------------ encoding

def thread_count():
    """Threads that this program may use."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return FAST_THREADS or os.cpu_count() or 4


FAST_THREADS = 0


def use_fast_cores():
    """Some processors have fast and slow cores, which would make times random. Keeps to the fast ones; encoders inherit that."""
    global FAST_THREADS
    if os.name != "nt":
        return
    try:
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        size = ctypes.c_ulong(0)
        kernel.GetSystemCpuSetInformation(None, 0, ctypes.byref(size), None, 0)
        data = ctypes.create_string_buffer(size.value)
        if not kernel.GetSystemCpuSetInformation(data, size, ctypes.byref(size), None, 0):
            return
        cores, at, raw = [], 0, data.raw
        while at + 19 <= size.value:  # SYSTEM_CPU_SET_INFORMATION: size, type, id, group, logical processor, ..., efficiency class
            length = int.from_bytes(raw[at:at + 4], "little")
            if length == 0:
                break
            if int.from_bytes(raw[at + 12:at + 14], "little") == 0:
                cores.append((raw[at + 14], raw[at + 18]))
            at += length
        best = max(c for _, c in cores)
        fast = [n for n, c in cores if c == best]
        if len(fast) < len(cores) and kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), sum(1 << n for n in fast)):
            FAST_THREADS = len(fast)
            log(f"Using the {len(fast)} fast cores of {len(cores)}, so that times can be compared")
    except Exception as e:  # only a refinement
        log(f"Using all cores ({e})")


def intra_period(rate):
    return max(8, round(rate / 8) * 8)  # about one second


def encode(v, yuv, encoder, mode, qp, t, work):
    name = "encoded." + ("h264" if encoder == "x264" else "hevc")
    period = 1 if mode == "ai" else intra_period(v["rate"])
    settings = f"qp={qp}:keyint={period}:min-keyint={period}:scenecut=0" + (":open-gop=1" if mode == "ra" else "") + ":log-level=error" * (encoder == "x265")
    times = []
    for _ in range(t["repeat"]):
        text = run([t["ffmpeg"], "-hide_banner", "-nostats", "-benchmark", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{v['width']}x{v['height']}",
                    "-r", v["rate"], "-i", yuv, "-c:v", "lib" + encoder, "-preset", t["preset"], f"-{encoder}-params", settings, name], cwd=work)
        bench = re.search(r"bench: utime=([\d.]+)s stime=([\d.]+)s rtime=([\d.]+)s", text)
        frames = re.findall(r"frame=\s*(\d+)", text)
        if not bench or not frames or int(frames[-1]) != v["frames"]:
            raise Failed(f"{encoder} {mode} QP {qp}: no time or a wrong number of frames\n{text[-1500:]}")
        times.append((float(bench[1]) + float(bench[2]), float(bench[3])))
    bits, pixels = 8 * (work / name).stat().st_size, v["width"] * v["height"] * v["frames"]
    cpu, wall = min(times)
    return {"bpp": bits / pixels, "kbps": bits * v["rate"] / v["frames"] / 1000, "time": cpu / pixels * 1e6, "cpu_seconds": cpu, "wall_seconds": wall}


def measure(v, a, t, results):
    """All numbers of one video. Each is saved at once, so that a stopped run loses little."""
    store = results / "videos" / (v["name"] + ".json")
    setup = {"frames": v["frames"], "preset": a.preset, "version": 1}
    data = json.loads(store.read_text()) if store.exists() else {}
    if data.get("setup") != setup:
        data = {"setup": setup, "features": {}}
    if t["vca"] and data["features"].get("vca_source") != "VCA program":
        data["features"] = {}  # measured before VCA could be built
    if data.get("repeat") != a.repeat:
        data["repeat"], data["timed"] = a.repeat, {}
    if data.get("build") != t["build"]:
        data["model"] = None  # another version of GarudaScope
    missing = [(e, m, q) for m in MODES for e in ENCODERS for q in QPS if f"{e}_{m}_{q}" not in data["timed"]]
    if data["features"] and data.get("model") and not missing:
        return data

    def save():
        store.parent.mkdir(parents=True, exist_ok=True)
        part = store.with_suffix(".part")
        part.write_text(json.dumps(data, indent=1))
        os.replace(part, store)

    work = results / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    # Every tool and encoder gets the same 8-bit picture, because EVCA reads nothing else.
    yuv = work / "video.yuv"
    run([t["ffmpeg"], "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p10le" if v["ten"] else "yuv420p",
         "-s", f"{v['width']}x{v['height']}", "-r", v["rate"], "-i", v["path"], "-frames:v", v["frames"],
         *(["-vf", "scale=sws_dither=none,format=yuv420p"] if v["ten"] else []), "-f", "rawvideo", yuv])
    if yuv.stat().st_size != v["width"] * v["height"] * 3 // 2 * v["frames"]:
        raise Failed("the converted video has a wrong size")
    if not data["features"]:
        log("  features")
        data["features"] = features(v, yuv, t, work)
        save()
    if not data.get("model"):
        log("  GarudaScope")
        data["model"], data["build"] = garudascope(v, yuv, t, work), t["build"]
        save()
    for e, m, q in missing:
        log(f"  {MODES[m][0].lower()}, {e} QP {q}")
        data["timed"][f"{e}_{m}_{q}"] = encode(v, yuv, e, m, q, t, work)
        save()
    shutil.rmtree(work, ignore_errors=True)
    return data


# ------------------------------------------------------------------ evaluation

def pearson(x, y):
    import numpy as np
    x, y = np.asarray(x, float) - np.mean(x), np.asarray(y, float) - np.mean(y)
    d = math.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d else float("nan")


def spearman(x, y):
    import pandas as pd
    return pearson(pd.Series(x).rank(), pd.Series(y).rank())


def correlations(table):
    import pandas as pd
    found = []
    for mode, (_, kind) in MODES.items():
        for e in ENCODERS:
            for q in QPS:
                for target in TARGETS:
                    y = table[f"{e}_{mode}_{q}_{target}"]
                    for f in of_kind(kind):
                        x = table[column(f, q)]
                        found.append({"mode": mode, "encoder": e, "qp": q, "target": target, "feature": f, "spearman": spearman(x, y), "pearson": pearson(x, y)})
    return pd.DataFrame(found)


def differences(table, rounds=1000):
    """Is GarudaScope's feature really better? Intervals from drawing whole contents again."""
    import numpy as np
    import pandas as pd
    groups = [g.index.to_numpy() for _, g in table.groupby("content")]
    rng, found = np.random.default_rng(1), []

    def score(t, f, e, mode, target):
        return np.nanmean([spearman(t[column(f, q)], t[f"{e}_{mode}_{q}_{target}"]) for q in QPS])
    draws = [table.loc[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])].reset_index(drop=True) for _ in range(rounds)]
    for mode, our in OURS.items():
        for target in TARGETS:
            for e in ENCODERS:
                ours = [score(d, our, e, mode, target) for d in draws]
                for f in of_kind(MODES[mode][1]):
                    if f.startswith("gs_"):
                        continue
                    low, high = np.nanpercentile(np.array(ours) - [score(d, f, e, mode, target) for d in draws], [2.5, 97.5])
                    found.append({"mode": mode, "encoder": e, "target": target, "feature": f, "low": low, "high": high,
                                  "difference": score(table, our, e, mode, target) - score(table, f, e, mode, target)})
    return pd.DataFrame(found)


def best_of(part):
    """The largest correlation of each column, without the feature that knows the QP."""
    return part.drop(index="gs_rate", errors="ignore").max()


def latex(c, measure_name):
    lines = [f"% {measure_name}; the largest value of each column is bold, not counting rate (QP), which knows the quantiser",
             r"\begin{tabular}{@{}l" + "rrrr" * len(TARGETS) + "@{}}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{x}}}" for x in TARGETS.values()) + r"\\",
             "QP & " + " & ".join(str(q) for _ in TARGETS for q in QPS) + r"\\"]
    for mode, (title, kind) in MODES.items():
        for e in ENCODERS:
            lines.append(r"\midrule" + "\n" + rf"\multicolumn{{{1 + 4 * len(TARGETS)}}}{{@{{}}l}}{{\textbf{{{title}, {e}}}}}\\")
            part = c[(c["mode"] == mode) & (c.encoder == e)].pivot(index="feature", columns=["target", "qp"], values=measure_name)
            best = best_of(part)
            for f in of_kind(kind):
                cells = [(part.loc[f, (t, q)], best[(t, q)]) for t in TARGETS for q in QPS]
                lines.append(" & ".join([FEATURES[f][0], *(rf"\textbf{{{x:.2f}}}" if x == b else f"{x:.2f}" for x, b in cells)]) + r"\\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", ""])


def figures(table, c, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = []

    def save(fig, name):
        fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(folder / f"{name}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        names.append(name)
    for mode, (title, kind) in MODES.items():
        rows = of_kind(kind)
        fig, axes = plt.subplots(1, 4, figsize=(14, 0.8 + 0.42 * len(rows)), sharey=True, layout="constrained")
        for ax, (t, e) in zip(axes, [(t, e) for t in TARGETS for e in ENCODERS]):
            m = c[(c["mode"] == mode) & (c.encoder == e) & (c.target == t)].pivot(index="feature", columns="qp", values="spearman").loc[rows]
            shown = ax.imshow(m.to_numpy(), cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
            ax.set_xticks(range(len(QPS)), [f"QP {q}" for q in QPS])
            ax.set_yticks(range(len(rows)), [FEATURES[f][0] for f in rows])
            ax.set_title(f"{TARGETS[t]}, {e}", fontsize=10)
            for i in range(m.shape[0]):
                for j in range(m.shape[1]):
                    x = m.iat[i, j]
                    ax.text(j, i, f"{x:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(x) > 0.65 else "black")
        fig.suptitle(title)
        fig.colorbar(shown, ax=axes, label="Spearman correlation")
        save(fig, f"spearman_{mode}")
        shown = [f for f in rows if f not in ("gs_rate", "ivca_C")]
        fig, axes = plt.subplots(2, len(shown), figsize=(2.7 * len(shown), 5), sharey="row", layout="constrained")
        for line, t in zip(axes, TARGETS):
            for ax, f in zip(line, shown):
                y = table[f"x265_{mode}_27_{t}"]
                ax.scatter(table[f], y, s=18, color="#1F5FA8")
                ax.set_yscale("log")
                ax.set_title(f"{FEATURES[f][0]}: {spearman(table[f], y):.2f}", fontsize=9)
                ax.grid(alpha=0.25)
            line[0].set_ylabel(TARGETS[t] + (", s per Mpixel" if t == "time" else ""))
        fig.suptitle(f"{title}, x265 QP 27")
        save(fig, f"scatter_{mode}")
    return names


def report(table, c, d, names, folder, info):
    style = ("body{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:2em auto;padding:0 1em;color:#222}table{border-collapse:collapse;font-size:13px;margin:1em 0}"
             "td,th{padding:3px 9px;border-bottom:1px solid #ddd;text-align:right}td:first-child,th:first-child{text-align:left}b{color:#1F5FA8}img{max-width:100%}")
    out = [f"<!DOCTYPE html><meta charset=utf-8><title>Comparison of complexity analysers</title><style>{style}</style><h1>Comparison of complexity analysers</h1>"]
    out += [f"<p>{x}</p>" for x in info]
    large = table[table.height >= 1080]
    sets = [("", c)] + ([(f", only the {len(large)} videos with 1080 lines or more", correlations(large))] if large.content.nunique() >= 5 else [])
    for mode, (title, kind) in MODES.items():
        for target, target_name in TARGETS.items():
            for extra, values in sets:
                out.append(f"<h2>{title}: {target_name.lower()}{extra}</h2>")
                for measure_name in ("spearman", "pearson"):
                    part = values[(values["mode"] == mode) & (values.target == target)].pivot(index="feature", columns=["encoder", "qp"], values=measure_name)
                    best = best_of(part)
                    out.append(f"<table><tr><th>{measure_name.capitalize()}" + "".join(f"<th>{e} QP {q}" for e in ENCODERS for q in QPS) + "<th>Mean")
                    for f in of_kind(kind):
                        cells = [(part.loc[f, (e, q)], best[(e, q)]) for e in ENCODERS for q in QPS]
                        out.append(f"<tr><td>{FEATURES[f][0]}" + "".join(f"<td><b>{x:.3f}</b>" if x == b else f"<td>{x:.3f}" for x, b in cells) + f"<td>{part.loc[f].mean():.3f}")
                    out.append("</table>")
    out.append("<h2>GarudaScope against the others</h2><p><i>spatial</i> is compared for all-intra and <i>temporal</i> for random access. Difference of the mean Spearman "
               "correlation over the four QP, with its 95 % interval. Where the interval contains 0, these videos do not prove a difference.</p>"
               "<table><tr><th>Compared with<th>Configuration<th>Encoder<th>Target<th>Difference<th>95 % interval")
    for x in d.to_dict("records"):
        out.append(f"<tr><td>{FEATURES[x['feature']][0]}<td>{MODES[x['mode']][0]}<td>{x['encoder']}<td>{TARGETS[x['target']]}<td>{x['difference']:+.3f}<td>{x['low']:+.3f} to {x['high']:+.3f}")
    out.append("</table><h2>Figures</h2>")
    for n in names:
        out.append(f"<p><img alt='{n}' src='data:image/png;base64,{base64.b64encode((folder / (n + '.png')).read_bytes()).decode()}'>")
    shown = ["video", "width", "height", "rate", "frames", *(x for f in FEATURES for x in dict.fromkeys(column(f, q) for q in QPS))]
    out.append("<h2>Videos</h2><div style='overflow-x:auto'>" + table[shown].to_html(index=False, float_format=lambda x: f"{x:.4g}", border=0) + "</div>")
    (folder / "report.html").write_text("\n".join(out), encoding="utf-8")


def summary(c):
    texts = []
    for mode, (title, kind) in MODES.items():
        show = c[c["mode"] == mode].groupby(["feature", "target", "encoder"]).spearman.mean().unstack(["target", "encoder"])
        show = show.loc[of_kind(kind), [(t, e) for t in TARGETS for e in ENCODERS]]
        texts.append(f"{title}\n" + show.rename(index=lambda f: FEATURES[f][0]).round(3).to_string())
    return "\n\n".join(texts)


def evaluate(rows, a, results):
    import pandas as pd
    folder = results / "intra_and_random_access"
    folder.mkdir(exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(folder / "videos.csv", index=False)
    if len(table) < 5:
        raise Failed(f"Only {len(table)} videos were measured; correlations need at least 5.")
    log("Computing the correlations")
    c, d = correlations(table), differences(table)
    c.to_csv(folder / "correlations.csv", index=False)
    d.to_csv(folder / "differences.csv", index=False)
    for kind in ("spearman", "pearson"):
        (folder / f"table_{kind}.tex").write_text(latex(c, kind))
    info = [f"{len(table)} videos of {table.content.nunique()} contents; x264 and x265 with preset {a.preset} at constant QP {', '.join(map(str, QPS))}. "
            f"All tools and encoders got the same 8-bit 4:2:0 pictures. Blocks of {BLOCK}; every feature is the mean over the frames.",
            "<b>Spatial features are compared with all-intra encodes, temporal features with random access encodes</b>: an intra picture about every second "
            "(a multiple of 8 frames), open GOP, B-frames as in the preset, no extra intra pictures at scene changes.",
            f"Encoding time is the processor time of all threads, user and system, per pixel; {'the shortest of ' + str(a.repeat) + ' runs' if a.repeat > 1 else 'one run'}. "
            "It includes reading the uncompressed video.",
            "<b>IVCA is rebuilt from its paper</b>, because its authors published no code. The paper does not state the window and the search range; "
            f"{IVCA_WINDOW} blocks and {IVCA_REACH} blocks in each direction are our choice. Its results are therefore an indication only.",
            "<b>GarudaScope rate (QP) knows the quantiser of the encode</b>; every other feature is one number per video, whatever the QP. It is shown for information and not marked as the best.",
            f"VCA: {table.vca_source.iloc[0]}. SI and TI are computed by GarudaScope. The largest value of each column is blue."]
    report(table, c, d, figures(table, c, folder), folder, info)
    print("\nMean Spearman correlation over QP 22, 27, 32 and 37\n\n" + summary(c))
    large = table[table.height >= 1080]
    if large.content.nunique() >= 5:
        print(f"\nOnly the {len(large)} videos with 1080 lines or more\n\n" + summary(correlations(large)))


# ------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="*", help="folders with .yuv files; default: hdr_jvet and vtm_video_sequences next to this folder")
    p.add_argument("--quick", action="store_true", help="30 frames per video, results in results-quick")
    p.add_argument("--frames", type=int, default=0, help="at most this many frames per video (default: all)")
    p.add_argument("--preset", default="medium", help="preset of both encoders (default: medium)")
    p.add_argument("--repeat", type=int, default=1, help="encode this many times and take the shortest time (default: 1)")
    p.add_argument("--results", help="folder for the results")
    p.add_argument("--garudascope", help="path of garudascope.exe")
    p.add_argument("--ffmpeg", help="path of an ffmpeg with libx264 and libx265")
    a = p.parse_args()
    if a.quick:
        a.frames = 30
    enter_environment()

    folders = [Path(f) for f in a.folders] or default_folders()
    results = Path(a.results or HERE / ("results-quick" if a.quick else "results")).resolve()
    results.mkdir(parents=True, exist_ok=True)
    videos = find_videos(folders, a)
    if not videos:
        raise Failed("No videos were found. Name their folders on the command line.")
    tools = {"ffmpeg": get_ffmpeg(a), "garudascope": get_garudascope(a), "preset": a.preset, "repeat": max(1, a.repeat),
             "evca": checkout("EVCA", "https://github.com/cd-athena/EVCA.git", EVCA_VERSION), "vca": get_vca()}
    tools["build"] = hashlib.sha256(Path(tools["garudascope"]).read_bytes()).hexdigest()
    use_fast_cores()
    log(f"{len(videos)} videos, {sum(v['frames'] for v in videos)} frames")

    rows, failed = [], []
    for i, v in enumerate(videos, 1):
        log(f"[{i}/{len(videos)}] {v['name']}, {v['frames']} frames")
        try:
            data = measure(v, a, tools, results)
        except Failed as e:
            with open(results / "errors.log", "a", encoding="utf-8") as f:
                f.write(f"{time.ctime()} {v['name']}\n{e}\n\n")
            log(f"  FAILED: {str(e).splitlines()[0]} Details: {results / 'errors.log'}")
            failed.append(v["name"])
            continue
        row = {"video": v["name"], **{k: v[k] for k in ("content", "width", "height", "rate", "frames")}, **data["features"], **data["model"]}
        for key, numbers in data["timed"].items():
            row.update({f"{key}_{n}": x for n, x in numbers.items()})
        rows.append(row)
    evaluate(rows, a, results)
    if failed:
        log("These videos failed and are missing: " + ", ".join(failed) + ". Start again to retry them.")
    log(f"Done. Open {results / 'intra_and_random_access' / 'report.html'}")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
    try:
        main()
    except Failed as error:
        sys.exit(f"\nStopped: {error}")
    except KeyboardInterrupt:
        sys.exit("\nStopped. Start again to go on from here.")
