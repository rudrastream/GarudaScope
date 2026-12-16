# Recipes

Complete commands and scripts for common tasks. The shell commands are for Linux and macOS; those without a loop or a
variable work unchanged in the Windows command prompt, on one line. The Python recipes work everywhere.

**Command line**
- [Analyse any video](#analyse-any-video)
- [Analyse part of a video](#analyse-part-of-a-video)
- [Analyse a whole folder](#analyse-a-whole-folder)
- [HDR10 and HLG](#hdr10-and-hlg)
- [Film grain](#film-grain)
- [Scores per HLS or DASH segment](#scores-per-hls-or-dash-segment)
- [Key frames at shots with any FFmpeg](#key-frames-at-shots-with-any-ffmpeg)

**FFmpeg filter**
- [Encode with key frames at shots](#encode-with-key-frames-at-shots)
- [HLS ladder with aligned shots](#hls-ladder-with-aligned-shots)
- [A thumbnail of every shot](#a-thumbnail-of-every-shot)
- [Scores as JSON or CSV](#scores-as-json-or-csv)
- [Show the scores in the picture](#show-the-scores-in-the-picture)

**Python**
- [Rank a library](#rank-a-library)
- [Choose a varied test set](#choose-a-varied-test-set)
- [Plot scores and shots](#plot-scores-and-shots)
- [Heatmap over a picture](#heatmap-over-a-picture)
- [Encode every shot on its own](#encode-every-shot-on-its-own)
- [Predict the bitrate of your encoder](#predict-the-bitrate-of-your-encoder)

## Command line

### Analyse any video

```sh
ffmpeg -v error -i video.mp4 -f yuv4mpegpipe -strict -1 - | garudascope --y4m --input - --frames-csv frames.csv --report report.html
```

### Analyse part of a video

Ten seconds from minute 2 on. `-ss` before `-i` is fast, because FFmpeg skips the part before:

```sh
ffmpeg -v error -ss 120 -t 10 -i video.mp4 -f yuv4mpegpipe -strict -1 - | garudascope --y4m --input - --frames-csv part.csv
```

### Analyse a whole folder

Linux and macOS:

```sh
for f in *.mp4; do
    ffmpeg -v error -nostdin -i "$f" -f yuv4mpegpipe -strict -1 - | garudascope --y4m --input - --quiet --segments-csv "${f%.*}.csv"
done
```

Windows command prompt. In a .bat file, write `%%f` instead of `%f`:

```bat
for %f in (*.mp4) do ffmpeg -v error -i "%f" -f yuv4mpegpipe -strict -1 - | garudascope --y4m --input - --quiet --segments-csv "%~nf.csv"
```

### HDR10 and HLG

Y4M does not name the transfer function, so state it:

```sh
ffmpeg -v error -i hdr10.mkv -f yuv4mpegpipe -strict -1 - | garudascope --y4m --input - --transfer pq --luminance-csv luminance.csv
ffmpeg -v error -i hlg.ts -f yuv4mpegpipe -strict -1 - | garudascope --y4m --input - --transfer hlg --luminance-csv luminance.csv
```

`ffprobe -v error -select_streams v:0 -read_intervals "%+#1" -show_entries frame=color_transfer video.mkv` tells which one a file uses: `smpte2084` is PQ,
`arib-std-b67` is HLG. [hdr.md](hdr.md) explains the values and has a summary per shot.

### Film grain

Compare the scores with and without coring. A big difference means that much of the bitrate goes into grain, and that denoising or
film grain synthesis may pay off:

```sh
garudascope --input film.y4m --segments-csv with-grain.csv
garudascope --input film.y4m --coring 4 --segments-csv without-grain.csv
```

### Scores per HLS or DASH segment

Use the segment length of your packager, then sort by the `temporal` column to find the segments that need most:

```sh
garudascope --input video.y4m --segment-length 4 --segments-csv segments.csv
tail -n +2 segments.csv | sort -t, -k5 -rg | head
```

### Key frames at shots with any FFmpeg

This needs no special FFmpeg. The time is half a frame early on purpose: FFmpeg puts the key frame on the first frame at or after
it, and rounding must not push it one frame further. Set `fps` to the frame rate of the video.

```sh
fps=24
garudascope --input video.y4m --quiet --shots-csv shots.csv
times=$(awk -F, -v fps=$fps 'NR > 1 && $2 > 0 { printf "%s%.5f", s, ($2 - 0.5) / fps; s = "," }' shots.csv)
ffmpeg -i video.mp4 -force_key_frames "$times" -c:v libx264 -crf 23 -sc_threshold 0 out.mp4
```

The video must have a constant frame rate, and at least one cut.

## FFmpeg filter

These need an FFmpeg that was [built with the filter](ffmpeg.md#build).

### Encode with key frames at shots

```sh
ffmpeg -i video.mp4 -vf garudascope=keyframes=1 -force_key_frames source -c:v libx264 -crf 23 -sc_threshold 0 -c:a copy out.mp4
ffmpeg -i video.mp4 -vf garudascope=keyframes=1 -force_key_frames source -c:v libx265 -crf 26 -x265-params scenecut=0 -c:a copy out.mp4
```

### HLS ladder with aligned shots

One analysis serves all renditions, so their key frames fall on the same frames:

```sh
ffmpeg -i video.mp4 -filter_complex "[0:v]garudascope=keyframes=1,split=2[a][b];[b]scale=640:-2[small]" \
    -map "[a]" -map "[small]" -force_key_frames source -c:v libx264 -sc_threshold 0 -b:v:0 3M -b:v:1 800k \
    -f hls -hls_time 2 -hls_playlist_type vod -master_pl_name master.m3u8 -var_stream_map "v:0 v:1" v%v.m3u8
```

Segments then start at shots, so their length varies. For live streams or players that need a fixed length, keep your fixed key
frames instead.

### A thumbnail of every shot

```sh
ffmpeg -i video.mp4 -vf "garudascope,metadata=mode=select:key=lavfi.garudascope.shot_start:value=1,scale=320:-2" -fps_mode passthrough shot_%03d.png
```

### Scores as JSON or CSV

```sh
ffprobe -v error -f lavfi -i "movie=video.mp4,garudascope" -show_entries frame=pts_time:frame_tags -of json
ffprobe -v error -f lavfi -i "movie=video.mp4,garudascope" -show_entries frame=pts_time:frame_tags=lavfi.garudascope.spatial,lavfi.garudascope.temporal -of csv=p=0
```

### Show the scores in the picture

```sh
ffmpeg -i video.mp4 -vf "garudascope,drawtext=fontfile=DejaVuSans.ttf:text='spatial %{metadata\:lavfi.garudascope.spatial}  temporal %{metadata\:lavfi.garudascope.temporal}':x=20:y=20:fontsize=28:fontcolor=white:box=1:boxcolor=black@0.6" overlay.mp4
```

Give the path of any font file; an FFmpeg with fontconfig also works without `fontfile`.

## Python

Install the package first, see [python.md](python.md). The scripts use `video.mp4` or the folder `videos` as examples.

### Rank a library

A table with one row per video, hardest first. Several videos are analysed at the same time:

```python
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import garudascope
import pandas as pd


def summary(path):
    result = garudascope.analyze(path, threads=2, siti=True)
    return {
        "video": path.name,
        "frames": len(result),
        "shots": len(result.shot_starts),
        "spatial": result.spatial.mean(),
        "temporal": result.temporal.mean(),
        "hardest_second": result.per_segment(1)["temporal"].max(),
        "SI": result.SI.max(),
        "TI": result.TI.max(),
    }


with ThreadPoolExecutor(4) as pool:
    table = pd.DataFrame(pool.map(summary, sorted(Path("videos").glob("*.mp4"))))
table.sort_values("temporal", ascending=False).to_csv("library.csv", index=False)
print(table.sort_values("temporal", ascending=False).round(3).to_string(index=False))
```

Threads are enough here, because the library works outside of Python's global lock.

### Choose a varied test set

Picks videos that lie far apart in `spatial` and `temporal`, from the table above:

```python
import numpy as np
import pandas as pd

table = pd.read_csv("library.csv")
points = np.log(table[["spatial", "temporal"]] + 1e-3).to_numpy()
points = (points - points.mean(0)) / points.std(0)

chosen = [int(np.argmax(np.linalg.norm(points, axis=1)))]
while len(chosen) < min(3, len(points)):
    distance = np.linalg.norm(points[:, None] - points[chosen], axis=2).min(axis=1)
    chosen.append(int(np.argmax(distance)))
print(table.iloc[chosen][["video", "spatial", "temporal"]])
```

### Plot scores and shots

```python
import garudascope
import matplotlib.pyplot as plt
import numpy as np

result = garudascope.analyze("video.mp4")
time = np.arange(len(result)) / result.fps
plt.figure(figsize=(10, 4))
plt.plot(time, result.spatial, label="spatial")
plt.plot(time, result.temporal, label="temporal")
for start in result.shot_starts:
    plt.axvline(start / result.fps, color="grey", linewidth=0.5)
plt.xlabel("seconds")
plt.ylabel("estimated bits per sample")
plt.legend()
plt.savefig("scores.png", dpi=150)
```

### Heatmap over a picture

```python
import cv2
import garudascope
import numpy as np

wanted = 300
for frame in garudascope.stream("video.mp4", block=16, maps=["spatial"]):
    if frame.index == wanted:
        break
video = cv2.VideoCapture("video.mp4")
for _ in range(wanted + 1):
    ok, picture = video.read()

height, width = picture.shape[:2]
rows, columns = frame.maps["spatial"].shape
heat = np.clip(frame.maps["spatial"] * 255, 0, 255).astype(np.uint8)
heat = cv2.resize(heat, (columns * 16, rows * 16), interpolation=cv2.INTER_NEAREST)[:height, :width]
cv2.imwrite("heatmap.png", cv2.addWeighted(picture, 0.5, cv2.applyColorMap(heat, cv2.COLORMAP_JET), 0.5, 0))
```

### Encode every shot on its own

Cuts the video at its shots and gives every shot its own quality. Very short shots join the one before. The rule for the CRF is only
an example:

```python
import subprocess

import garudascope

source = "video.mp4"
result = garudascope.analyze(source)
starts = [0]
for start in result.shot_starts[1:]:
    if start - starts[-1] >= 24:
        starts.append(int(start))

files = []
for number, (first, end) in enumerate(zip(starts, [*starts[1:], len(result)])):
    temporal = result.temporal[first:end].mean()
    crf = 25 if temporal > 0.05 else 22
    name = f"part{number:03d}.mp4"
    select = f"trim=start_frame={first}:end_frame={end},setpts=PTS-STARTPTS"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", source, "-an", "-vf", select, "-c:v", "libx264", "-crf", str(crf), name],
        check=True,
    )
    files.append(name)

with open("parts.txt", "w") as f:
    f.writelines(f"file '{name}'\n" for name in files)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-i", "parts.txt", "-c", "copy", "joined.mp4"], check=True)
```

### Predict the bitrate of your encoder

Encode some examples with your own settings, fit a small model, and use it for new videos. The logarithm of the bitrate follows
the logarithms of the two scores quite well:

```python
import os
import subprocess
from pathlib import Path

import garudascope
import numpy as np


def features(path):
    result = garudascope.analyze(path)
    return [1.0, np.log(result.spatial.mean() + 1e-3), np.log(result.temporal[1:].mean() + 1e-3)], result


def encoded_kbps(path, result):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-an", "-c:v", "libx264", "-crf", "23", "test.mp4"], check=True)
    return os.path.getsize("test.mp4") * 8 / 1000 / (len(result) / result.fps)


x, y = [], []
for path in sorted(Path("videos").glob("*.mp4")):
    row, result = features(path)
    x.append(row)
    y.append(np.log(encoded_kbps(path, result) / (result.width * result.height * result.fps)))
weights = np.linalg.lstsq(np.array(x), np.array(y), rcond=None)[0]

row, result = features("video.mp4")
kbps = np.exp(np.dot(row, weights)) * result.width * result.height * result.fps
print(f"expected bitrate at CRF 23: {kbps:.0f} kbit/s")
```

Use at least 30 varied examples, better single shots than whole videos, and keep some of them aside to check the error. A model holds only
for one encoder, preset and CRF. Fit one per rendition for a bitrate ladder.
