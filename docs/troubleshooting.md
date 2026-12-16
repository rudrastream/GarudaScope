# Troubleshooting and questions

- [Input and pipes](#input-and-pipes)
- [Results](#results)
- [Speed](#speed)
- [Python](#python)
- [FFmpeg filter](#ffmpeg-filter)
- [Building](#building)
- [Report a problem](#report-a-problem)

## Input and pipes

### The pipe does not work in PowerShell

Windows PowerShell 5 and PowerShell before 7.4 treat the data between two programs as text and damage it. The tool then reports
a broken header or stops early. Use the command prompt (cmd), PowerShell 7.4 or later, or let PowerShell call cmd:

```powershell
cmd /c "ffmpeg -i video.mp4 -f yuv4mpegpipe -strict -1 - | garudascope --y4m --input - --frames-csv frames.csv"
```

### Messages of the tool

| Message | Cause and remedy |
| --- | --- |
| `cannot open '...'` | The file does not exist or may not be read. Quote names with spaces |
| `raw YUV needs --size (or use --y4m)` | The name does not end in `.y4m`. Add `--size`, or `--y4m` if it is Y4M |
| `the input has no complete frame to analyse` | FFmpeg failed before the pipe, the size or depth is wrong, or `--start` is past the end. Run the FFmpeg command alone and read its messages |
| `this processor does not support the requested SIMD level` | Remove `--simd`; the tool picks a path that works |
| `the requested device is not available` | `garudascope --list-devices` shows what there is. See [opencl.md](opencl.md#problems) and [cuda.md](cuda.md#common-errors) |

### `Codec not supported` or `'yuv4mpegpipe' can only handle ...` from FFmpeg

Y4M holds planar YUV and gray only. Add `-pix_fmt yuv420p`, or `yuv420p10le` for 10 bit, and `-strict -1`.

### The scores look like noise, or a raw file gives nonsense

Size, depth or chroma format of the raw file are probably wrong. Look at the report: a wrong width shows as diagonal stripes in the
heatmap. 10-bit samples in the *upper* bits (P010) also need conversion:
`ffmpeg -f rawvideo -pix_fmt p010le -s 1920x1080 -i in.yuv -pix_fmt yuv420p10le out.yuv`.

## Results

### Why does the first frame have a high `temporal` score?

There is nothing to predict it from, so it costs what it costs spatially. Leave it out of means over very short clips.

### A shot is missing, or there is one too many

Fades and flashes normally start no shots. Dissolves are mostly missed, because no single frame changes much, and glitch effects or a very
strong flash can look like cuts. [method.md](method.md#shots) has the rules and a test. Drop very short shots if they disturb you:

```python
shots = [s for s in result.shots() if s[1] - s[0] >= 12]
```

### Two versions of the same video have different scores

That is expected after scaling, cropping, denoising or lossy encoding. Analyse the source at the resolution you will encode. Scores
of the same video in 8 and 10 bit agree closely.

### The scores differ from another tool's

There is no common scale. Compare rankings, not values. SI and TI are defined by ITU-T P.910, but implementations differ in the
treatment of borders, range and bit depth.

### Can I turn a score into a bitrate or a CRF?

Not directly, because that depends on your encoder and its settings. With some encodes as examples you can fit a model: see
[the recipe](recipes.md#predict-the-bitrate-of-your-encoder).

### Are the results the same on every computer?

Yes. They do not depend on processor, operating system, threads or GPU. They can change between versions if
[CHANGELOG.md](../CHANGELOG.md) says so.

## Speed

### It is slower than expected

1. **Decoding is often the limit**, not the analysis. Compare with `ffmpeg -i video.mp4 -f null -`.
2. **Reading uncompressed video needs a fast disk.** 1080p at 500 frames per second is 1.5 GB/s. Run twice: the second time the file
   comes from memory. `--benchmark` shows the speed [without any reading](command-line.md#output).
3. **Check the build.** It must be a release build: `--config Release` with Visual Studio, `-DCMAKE_BUILD_TYPE=Release`
   elsewhere.
4. `--siti`, `--transfer`, `--full-res` and small blocks cost time; `--luma-only` saves some.

### Many videos at once

The tool uses all processors for one video, which is efficient for large pictures. For many small videos, run several at a time with
fewer threads each, such as `--threads 2`.

## Python

| Message | Remedy |
| --- | --- |
| `... is missing. Install the package with pip` | You are in the source folder, or copied only the Python files. Run `pip install .` |
| `ffmpeg was not found` | Install FFmpeg, run `pip install imageio-ffmpeg`, or pass `ffmpeg="C:/path/ffmpeg.exe"` |
| `pass bit_depth=10 or 12 for frames that are not uint8` | `uint16` arrays do not say how many bits are in use |
| `a frame must be a luma plane ... For BGR images` | Convert with OpenCV, see [python.md](python.md#opencv) |
| `this result has no 'SI'; was it switched on?` | Pass `siti=True`. Chroma scores need chroma planes, luminance needs PQ or HLG |

### Memory grows with long videos

`analyze(..., maps=True)` keeps the maps of all frames. Use `stream()`, or ask only for the map you need.

## FFmpeg filter

### `No such filter: 'garudascope'`

This `ffmpeg` was built without it. Check which program runs (`which ffmpeg`, on Windows `where ffmpeg`) and see
[ffmpeg.md](ffmpeg.md#build).

### `garudascope >= 1.0.0 not found using pkg-config`

`PKG_CONFIG_PATH` must name the folder that holds `garudascope.pc`, `lib/pkgconfig` or `lib64/pkgconfig` below the install folder. If
the end of `ffbuild/config.log` shows missing C++ symbols, add `--pkg-config-flags=--static`.

### Key frames are still at other places

- `keyframes=1` only marks frames. `-force_key_frames source` makes the encoder obey.
- The encoder adds its own: turn off its detection (`-sc_threshold 0`, for x265 `scenecut=0`). It also starts one after
  its longest interval, 250 frames for x264. `-g` changes that.

### The QP offsets have no effect

The encoder's adaptive quantisation must be on but weak: `aq-strength=0.01`, not 0. Put the filter after `scale`.

## Building

| Message | Remedy |
| --- | --- |
| `No CMAKE_CXX_COMPILER could be found` | Install a compiler, see [getting started](getting-started.md#build-the-tool) |
| `Performing Test GSCOPE_ARM64 - Failed` | Not an error. CMake tries which processor it builds for |
| `No CUDA toolset found` | See [cuda.md](cuda.md#common-errors) |
| `patch does not apply`, strange shell errors on Windows | Line endings. Use `git am --keep-cr`, and clone FFmpeg with `git -c core.autocrlf=false clone` |

## Report a problem

Open an [issue](https://github.com/rudrastream/GarudaScope/issues) or write to Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>. For security problems, see
[SECURITY.md](../SECURITY.md). Please include

- the output of `garudascope --version`
- the full command and its full output
- for building problems, the output of `ctest --test-dir build -C Release --output-on-failure`
- if possible, a short clip that shows the problem
