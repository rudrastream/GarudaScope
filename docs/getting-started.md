# Getting started

This page takes you from the source to your first results. It needs about ten minutes.

- [What GarudaScope does](#what-garudascope-does)
- [Which form to use](#which-form-to-use)
- [Build the tool](#build-the-tool)
- [First analysis](#first-analysis)
- [Read the results](#read-the-results)
- [Next steps](#next-steps)

## What GarudaScope does

Some videos need ten times the bitrate of others for the same quality. GarudaScope looks at the pictures *before* encoding and
tells you, for every frame and every block:

- **`spatial`**: how much detail a picture has. This is what an intra picture (a key frame) costs.
- **`temporal`**: how much is left after predicting the picture from the one before, with motion compensation. This is what
  the other pictures cost.

Both are estimated bits per sample. The tool also finds where shots start, and can measure SI and TI (ITU-T P.910) and
the luminance of HDR video. Typical uses:

- choose bitrates and resolutions per title, per shot or per segment
- place key frames at shots
- distribute bits inside a picture (adaptive quantisation)
- pick a varied test set out of a large library
- find the hard parts of a video before a long encode
- find the dark and the bright scenes of [HDR video](hdr.md), in nits

It does not encode anything, and it does not judge the quality of an encoded video.

## Which form to use

| You want to | Use | Guide |
| --- | --- | --- |
| Analyse files, get CSV or a web page | The `garudascope` command-line tool | [command-line.md](command-line.md) |
| Work with the numbers in Python, or analyse NumPy frames | The Python package | [python.md](python.md) |
| Analyse and encode in one FFmpeg command | The FFmpeg filter | [ffmpeg.md](ffmpeg.md) |
| Build it into an encoder or player | The C library | [api.md](api.md) |

All four run the same code and give the same numbers.

## Build the tool

You need CMake 3.16 or later and a C++17 compiler.

**Windows.** Install [Visual Studio](https://visualstudio.microsoft.com) with "Desktop development with C++" and
[CMake](https://cmake.org/download/). In a command prompt, in the source folder:

```bat
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
build\Release\garudascope --version
```

**Linux.** On Debian and Ubuntu, `sudo apt install build-essential cmake ffmpeg` installs all you need.
**macOS.** `xcode-select --install` and `brew install cmake ffmpeg`. Then on both:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
build/garudascope --version
```

The last command shows the processor and the code path, for example:

```text
GarudaScope 1.0.0
Processor: Intel(R) Core(TM) Ultra 7 255HX (Windows, x86-64)
Code path: CPU, AVX2
```

Either add the folder of the program to `PATH`, or run `cmake --install build` (with `sudo` or as administrator), so that
you can type `garudascope` from anywhere. The rest of the documentation assumes that.

You also want [FFmpeg](https://ffmpeg.org/download.html), because the tool itself reads only uncompressed video.

## First analysis

```sh
ffmpeg -i video.mp4 -f yuv4mpegpipe -strict -1 - | garudascope --y4m --input - --frames-csv frames.csv --shots-csv shots.csv --report report.html
```

FFmpeg decodes the video and passes it on; nothing is written to disk in between. On Windows, use the command prompt
(cmd) for this, not Windows PowerShell 5, which damages binary data in pipes. See
[troubleshooting](troubleshooting.md#the-pipe-does-not-work-in-powershell).

The tool ends with a summary:

```text
Analysed 720 frames in 0.930724 s (773.591 fps, CPU, AVX-512): mean spatial 0.186799, mean temporal 0.035226, 4 shot(s)
```

Open `report.html` in a browser. It shows the scores over time, a heatmap of every frame and a table of the shots. The page
is one file and works offline, so you can send it to others.

## Read the results

`shots.csv` of 30 seconds of animation in 720p, shortened to the first columns:

```text
shot,first_frame,frames,spatial,temporal,level,motion
0,0,285,0.154954,0.034797,155.621,5.33004
1,285,93,0.295835,0.0439853,120.678,0.441816
2,378,175,0.0690593,0.0128289,153.659,1.30799
3,553,167,0.303807,0.0545504,107.179,0.505366
```

- Shot 0 fades in from black. That starts no extra shot.
- Shots 1 and 3 have the most detail, more than four times as much as shot 2: their key frames will be large.
- Shot 3 has the highest `temporal` score, so it will need the highest bitrate.
- Shot 0 moves most (`motion` 5.3 samples per frame), but the motion is easy to predict: `temporal` is a quarter of
  `spatial`.

For orientation, some real clips, all scaled to 640x360 and analysed with the defaults:

| Clip | `spatial` | `temporal` | Why |
| --- | --- | --- | --- |
| Cars on a road, fixed camera | 0.03 | 0.013 | Smooth surfaces, little motion |
| Music video | 0.08 | 0.092 | Soft pictures, but fast cuts and camera motion |
| Animation | 0.27 | 0.036 | Sharp detail, easy to predict |
| Classroom, fixed camera | 0.19 | 0.007 | Detailed but almost still |
| Busy street, fixed camera | 0.26 | 0.051 | Detailed, people moving |
| Trees and water, moving camera | 0.44 | 0.22 | Fine texture that moves irregularly |

Three rules help to compare numbers:

1. **Compare only scores with the same settings.** `--block`, `--quant-step` and `--full-res` change the scale.
2. **Compare at the same resolution.** The scores are per sample, and a video has less detail per sample at a higher
   resolution.
3. **The scores rank content, they are not bitrates.** To get bitrates, fit them to a few encodes of your own; there is a
   [recipe](recipes.md#predict-the-bitrate-of-your-encoder).

## Next steps

- [recipes.md](recipes.md): commands and scripts to copy for common tasks
- [output.md](output.md): every file and column
- [method.md](method.md): how the numbers are computed
- [troubleshooting.md](troubleshooting.md): when something goes wrong
