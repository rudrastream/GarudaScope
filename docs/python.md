# GarudaScope for Python

How hard is a video to encode? GarudaScope gives an answer for every frame and block, finds the shots, and
computes SI/TI and HDR luminance. It runs in native code on all processor cores and returns NumPy arrays.

    pip install garudascope

It needs Python 3.9 and NumPy. Video files other than Y4M are read with the `ffmpeg` program. If you do not have
it: `pip install garudascope[ffmpeg]`.

- [Analyse a video](#analyse-a-video)
- [Options](#options)
- [Block maps](#block-maps)
- [Long and live video](#long-and-live-video)
- [Frames from your own program](#frames-from-your-own-program)
- [Analyzer: full control](#analyzer-full-control)
- [Reference](#reference)
- [Errors](#errors)
- [Build from source](#build-from-source)

## Analyse a video

```python
import garudascope

result = garudascope.analyze("video.mp4")

result.spatial          # one value per frame: estimated bits per sample without prediction
result.temporal         # the same after motion compensation
result.shots()          # [(0, 119), (120, 341), ...]
result.per_shot()       # mean scores of every shot
result.per_segment(4)   # ... of every 4 seconds
result.to_pandas()      # a table with one row per frame; needs pandas
```

`analyze` takes the name of a file, a URL that FFmpeg can open, or [frames](#frames-from-your-own-program). On 30 seconds of animation:

```text
>>> result
<Result: 720 frames 1280x720, 4 shots, mean spatial=0.1868, mean temporal=0.03523>
>>> result.shots()
[(0, 284), (285, 377), (378, 552), (553, 719)]
>>> pd.DataFrame(result.per_shot()).iloc[:, :6].round(3)
   first_frame  frames  spatial  temporal    level  motion
0            0     285    0.155     0.035  155.621   5.330
1          285      93    0.296     0.044  120.678   0.442
2          378     175    0.069     0.013  153.659   1.308
3          553     167    0.304     0.055  107.179   0.505
```

`result.to_pandas().to_csv("frames.csv")` writes a file like that of the command-line tool.

| Score | Meaning |
| --- | --- |
| `spatial`, `temporal` | Estimated bits per luma sample, without and with motion compensation |
| `level` | Mean luma, 8-bit scale |
| `motion` | Mean motion vector length in luma samples |
| `novelty` | Share of blocks that the previous frame cannot predict, 0 to 1 |
| `tone_change` | Change of the luma histogram since the previous frame, 0 to 1 |
| `spatial_u`, `spatial_v`, `level_u`, `level_v` | The same for the chroma planes |
| `SI`, `TI` | With `siti=True`: spatial and temporal information as in ITU-T P.910 |
| `rate`, `psnr` | With `qp`: [estimated bitrate and PSNR](output.md#estimates-for-an-encode) at this QP |
| `avg_nits`, `peak_nits`, `dark_nits`, `bright_nits`, `range_stops`, `peak_rgb_nits`, `avg_rgb_nits` | For PQ and HLG video: [luminance and light levels](hdr.md) in nits |

`spatial` and `temporal` estimate effort at one reference quantiser step, not bitrates. Use `qp` for an estimate at the
quantiser of your encode.

## Options

```python
garudascope.analyze("video.mp4", siti=True, block=16, maps=True, threads=8)
```

| Option | Default | Meaning |
| --- | --- | --- |
| `block` | 32 | Block size in luma samples: 8, 16, 32 or 64. Scores of different sizes are not comparable |
| `full_res` | `False` | Analyse at full instead of half resolution |
| `luma_only` | `False` | Skip the chroma planes |
| `siti` | `False` | Also compute SI and TI |
| `qp` | 0 | 1 to 51 also estimates bitrate and PSNR of an encode with this QP |
| `maps` | `False` | `True`, or names out of `"spatial"`, `"temporal"`, `"mv_x"`, `"mv_y"` |
| `quant_step`, `coring` | 10, 0 | Reference quantiser step; threshold for small coefficients, for example 4 for film grain |
| `transfer`, `full_range` | from the file | `"sdr"`, `"pq"` or `"hlg"`; signal range |
| `chroma_position` | from the file | `"topleft"` or `"left"`: where 4:2:0 chroma sits; only luminance depends on it |
| `threads` | 0 | Worker threads, 0 for all processors |
| `device`, `gpu` | `"cpu"`, 0 | `"opencl"`, `"auto"`, or `"cuda"` with a library built for it. `devices()` lists them |
| `ffmpeg` | from the system | Path of the `ffmpeg` program |

## Block maps

```python
import matplotlib.pyplot as plt

result = garudascope.analyze("video.mp4", maps=["spatial"])
plt.imshow(result.maps["spatial"][100])     # frames x rows x columns
```

| Map | Type | Content |
| --- | --- | --- |
| `spatial`, `temporal` | `float32` | Scores of the block |
| `mv_x`, `mv_y` | `int16` | Motion vector to the previous frame, in luma samples |

Rows and columns count blocks, so block `[2, 5]` with `block=32` covers the samples from x = 160, y = 64 on. Partial blocks at the right and
bottom edge count as whole ones. Maps of a long video take much memory: a two-hour film in 1080p has about 350 million blocks of 32x32. Use
`stream` for those.

## Long and live video

`stream` takes the same arguments as `analyze`, but gives one frame at a time, as soon as it is ready:

```python
for frame in garudascope.stream("video.mp4", maps=["spatial"]):
    if frame.shot_start:
        print("new shot at", frame.index, frame.spatial, frame.maps["spatial"].max())
```

Memory use stays constant, whatever the length. You can leave the loop at any time; FFmpeg is then stopped.

## Frames from your own program

`analyze` and `stream` also take any sequence, list or generator of frames. A frame is one luma array of rows x columns, or a sequence of
planes:

| Frame | Meaning |
| --- | --- |
| `y` | Luma only |
| `(y, u, v)` | Planar 4:2:0, 4:2:2 or 4:4:4; the shapes tell which |
| `(y, uv)` | Semi-planar like NV12. `uv` is rows x 2 * columns, or rows x columns x 2 |

8-bit frames have the type `uint8`, others `uint16` with `bit_depth=10` or `12`:

```python
result = garudascope.analyze(luma)                                     # an array of frames x rows x columns
result = garudascope.analyze(frames, bit_depth=10)                     # 10-bit planes
result = garudascope.analyze(frames, bit_depth=10, high_bits=True)     # P010
```

Frames in memory have no frame rate, so pass it where it matters: `result.per_segment(4, fps=25)`.

### OpenCV

OpenCV delivers BGR pictures. Convert them and split the result into planes:

```python
import cv2

def pictures(path):
    video = cv2.VideoCapture(path)
    while True:
        ok, image = video.read()
        if not ok:
            return
        yield garudascope.split_i420(cv2.cvtColor(image, cv2.COLOR_BGR2YUV_I420))

result = garudascope.analyze(pictures("video.mp4"))
```

A round trip through BGR changes the samples a little, so the scores differ slightly from those of the file itself.

### PyAV

```python
import av
import numpy as np

def pictures(path):
    for frame in av.open(path).decode(video=0):
        frame = frame.reformat(format="yuv420p")
        yield [np.frombuffer(p, np.uint8).reshape(p.height, p.line_size)[:, : p.width] for p in frame.planes]

result = garudascope.analyze(pictures("video.mp4"))
```

## Analyzer: full control

`Analyzer` is for programs that receive frames one by one, such as an encoder:

```python
with garudascope.Analyzer(1280, 720, block=16, maps=["spatial"]) as analyzer:
    for planes in frames:
        analyzer.push(planes)
        for frame in analyzer.ready():
            offsets = analyzer.qp_offsets(frame.maps["spatial"], unit=16, strength=1.5)
    for frame in analyzer.finish():
        offsets = analyzer.qp_offsets(frame.maps["spatial"], unit=16, strength=1.5)
```

Results lag a few frames behind, because several frames are analysed at the same time. `ready()` gives those that are done, `finish()` waits
for the rest. `qp_offsets` turns a map into QP offsets for an encoder's adaptive quantisation, one value per 16x16 block here.

One thread may push while another pulls, and the library does not hold Python's global lock, so other Python threads keep running.

## Reference

**Functions**

| Function | Result |
| --- | --- |
| `analyze(source, *, ffmpeg=None, **options)` | `Result` of the whole video |
| `stream(source, *, ffmpeg=None, **options)` | Iterator of `Frame` |
| `split_i420(image)` | The planes `(y, u, v)` of an array in OpenCV's I420 layout, without a copy |
| `devices()` | List of (device, gpu, name) for the options `device` and `gpu` |
| `cpu()`, `version()` | Processor and system; version of the library |

**`Result`**

| Member | Content |
| --- | --- |
| `metrics` | Dictionary of arrays with one value per frame. Each is also an attribute, such as `result.spatial` |
| `maps` | Dictionary of arrays of frames x rows x columns |
| `shot_starts` | Array with the first frame of every shot |
| `shots()` | List of (first frame, last frame) |
| `per_shot()`, `per_segment(seconds, fps=None)` | Dictionary with `first_frame`, `frames` and the mean of every score |
| `light_levels()` | [MaxCLL and MaxFALL](hdr.md#maxcll-and-maxfall) of a PQ video in nits |
| `to_pandas()` | Table with one row per frame and the column `shot_start` |
| `fps`, `width`, `height`, `block` | About the video and the analysis; `fps` is 0 when unknown |
| `len(result)` | Number of frames |

**`Frame`**

| Member | Content |
| --- | --- |
| `index` | Number of the frame, from 0 |
| `shot_start` | `True` for the first frame of a shot |
| `metrics` | Dictionary of scores. Each is also an attribute, such as `frame.spatial` |
| `maps` | Dictionary of arrays of rows x columns |

**`Analyzer(width, height, **options)`** takes the [options](#options) above and the format of the frames: `bit_depth=8`, `chroma="420"`,
`semiplanar=False`, `high_bits=False`, and `simd="auto"` to force a code path.

| Member | Meaning |
| --- | --- |
| `push(planes)` | Add a frame. Waits while the queue is full. The samples are copied |
| `pull(wait=True)` | The next `Frame`, or `None` when none is pending, or with `wait=False` when none is ready |
| `ready()`, `finish()` | Iterate over the results that are ready now, or over all that remain |
| `qp_offsets(block_map, unit=16, strength=1.0)` | Array of QP offsets with mean 0 |
| `map_shape`, `metric_names`, `backend` | Rows and columns of the maps; names of the scores; code path |
| `close()` | Free memory and threads. `with` does it for you |

## Errors

| Exception | Cause |
| --- | --- |
| `ValueError` | A wrong option, shape or format, or a file that FFmpeg cannot read. The text says which |
| `TypeError` | Wrong sample type, such as `float64`, or an unknown option |
| `FileNotFoundError` | The video or the `ffmpeg` program does not exist |
| `garudascope.GarudaScopeError` | The library could not work, for example because there is no usable GPU |

## Build from source

`pip install .` in the source folder needs a C++17 compiler; pip fetches CMake itself. For NVIDIA GPUs:

    pip install . -C cmake.define.GSCOPE_ENABLE_CUDA=ON

To use a library that you built yourself, name it in the environment variable `GARUDASCOPE_LIBRARY`. It must be a shared library
(`-DBUILD_SHARED_LIBS=ON`) of the same version.

## Licence

GPLv3, or a commercial licence from RudraStream for products that are not distributed under the GPL. Write to
Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>.
