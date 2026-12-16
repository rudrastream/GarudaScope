<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="GarudaScope" width="420">
  </picture>
</h1>

[![Ubuntu](../../actions/workflows/ubuntu.yml/badge.svg?branch=main)](../../actions/workflows/ubuntu.yml)
[![Windows](../../actions/workflows/windows.yml/badge.svg?branch=main)](../../actions/workflows/windows.yml)
[![macOS](../../actions/workflows/macos.yml/badge.svg?branch=main)](../../actions/workflows/macos.yml)

Every change is built and tested on Ubuntu and Windows for x86-64 and ARM64 and on macOS for Apple silicon, with the static and the shared library.

GarudaScope measures how hard a video is to encode, much faster than real time. Use the numbers
to pick bitrate ladders, split a title into shots, or allocate bits before encoding.

With four threads of a laptop processor it analyses about 1050 frames per second in 1080p and 170 in 4K with 10 bit (Intel Core Ultra 7 255HX, frames already in memory).
Decoding the video usually takes longer than that.

- **Spatial and motion-compensated complexity** in one unit, estimated bits per sample,
  per frame and per block.
- **Bitrate and PSNR estimates** for a given QP, from a small [model of an encoder](docs/method.md#encoder-model).
- **Shot detection** that works while the video is still arriving and ignores fades and flashes.
- **8, 10 and 12 bit**, 4:0:0 to 4:4:4. Scores agree across bit depths.
- **[HDR](docs/hdr.md)**: PQ (HDR10) and HLG. Average, peak, highlights and blacks of every frame in nits, MaxCLL and MaxFALL for HDR10.
- **SI and TI** as in ITU-T P.910.
- **Interactive HTML report** with a chart, a block heatmap and a shot table.
- **Made for the CPU**: AVX-512, AVX2, SSE2 and NEON code paths, chosen at run time. Computers with few cores can use a GPU through OpenCL or CUDA.
- **Parallel in two ways**: many frames at once for speed, and the rows of one frame for a short delay in live encoding.
- **Repeatable**: the same output for any number of threads, on every code path, on CPU and GPU.
- **Made for encoders**: zero-copy input, NV12 and P010, block maps and QP offsets per block.
- **Python package** with NumPy arrays, for files and for frames in memory.
- **FFmpeg filter**: scores as metadata, key frames at shots, QP offsets for x264 and x265.
- C API and command-line tool, C++17, no dependencies, no assembler needed.

## Build

Needs CMake 3.16 and a C++17 compiler.

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build --config Release
    ctest --test-dir build -C Release --output-on-failure

The tool is `build/garudascope`, or `build\Release\garudascope.exe` with Visual Studio.

| CMake option | Default | Effect |
| --- | --- | --- |
| `GSCOPE_ENABLE_OPENCL` | `ON` | Use OpenCL devices where the system has them; needs no SDK |
| `GSCOPE_ENABLE_CUDA` | `OFF` | Add analysis on NVIDIA GPUs |
| `GSCOPE_BUILD_CLI` | `ON` | Build the command-line tool |
| `GSCOPE_BUILD_TESTS` | `ON` | Build the tests |
| `GSCOPE_BUILD_EXAMPLES` | `OFF` | Build the [x264 example](examples/x264_encode.c); needs libx264 |
| `BUILD_SHARED_LIBS` | `OFF` | Build the library as a shared library (`.dll`, `.so`, `.dylib`) instead of a static one |
| `GSCOPE_BUILD_BOTH` | `OFF` | Build the shared and the static library together |

### Processors

CMake detects the target and prints it, for example `GarudaScope: building for macOS, ARM64 (NEON)`. On
x86-64 one program holds all code paths and picks one when it starts. `garudascope --version` shows the
processor and the choice.

| Target | Code paths |
| --- | --- |
| x86-64, Intel and AMD (Windows, Linux, macOS) | AVX-512, AVX2, SSE2 |
| ARM64 (Apple silicon, Linux, Windows) | NEON |
| Anything else | plain C++ |

AVX-512 is automatic from Intel Ice Lake and AMD Zen 4 on. Earlier AVX-512 processors can lose clock speed with
wide vectors, so they use AVX2 unless you ask with `--simd avx512`.

For one macOS program that runs natively on Apple silicon and Intel:

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64"

### With CUDA

Needs the [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit-archive) and CMake 3.18. To
build for the GPU in your own machine (`native` needs CMake 3.24):

    cmake -S . -B build-cuda -DGSCOPE_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
    cmake --build build-cuda --config Release
    ctest --test-dir build-cuda -C Release --output-on-failure

Then run any command with `--device cuda`. [docs/cuda.md](docs/cuda.md) covers toolkit versions,
builds for other GPUs, and common errors.

## Use

Uncompressed Y4M or raw YUV directly, anything else through FFmpeg:

    garudascope --input video.y4m --frames-csv frames.csv --shots-csv shots.csv --report report.html
    ffmpeg -i video.mp4 -f yuv4mpegpipe -strict -1 - | garudascope --y4m --input - --report report.html

More examples:

    # Mean scores of every 4 seconds
    garudascope --input video.y4m --segment-length 4 --segments-csv segments.csv

    # HDR10, with luminance in nits. Y4M does not name the transfer function, so state it
    garudascope --input hdr.y4m --transfer pq --luminance-csv luminance.csv

    # SI and TI
    garudascope --input video.y4m --siti-csv siti.csv

    # Raw 10-bit YUV
    garudascope --input clip.yuv --size 3840x2160 --depth 10 --fps 50 --frames-csv frames.csv

    # On a graphics card, for computers with few cores
    garudascope --input video.y4m --device opencl --frames-csv frames.csv

In Python, after `pip install .`:

```python
import garudascope

result = garudascope.analyze("video.mp4")
print(result.spatial, result.shots())
```

In FFmpeg, after [building it with the filter](docs/ffmpeg.md#build), for example with key frames at shots:

    ffmpeg -i in.mp4 -vf garudascope=keyframes=1 -force_key_frames source -c:v libx264 -sc_threshold 0 out.mp4

In a C or C++ program, after `cmake --install build`, through `find_package(GarudaScope)` or `pkg-config garudascope`.

## Documentation

| Start here | |
| --- | --- |
| [Getting started](docs/getting-started.md) | Build, first analysis, how to read the numbers |
| [Recipes](docs/recipes.md) | Commands and scripts to copy for common tasks |
| [Troubleshooting](docs/troubleshooting.md) | Error messages and frequent questions |

| Guides and references | |
| --- | --- |
| [Command-line tool](docs/command-line.md) | Every option, with advice on when to use it |
| [Output files](docs/output.md) | Every file and column |
| [Python package](docs/python.md) | Files, NumPy frames, block maps, reference |
| [FFmpeg filter](docs/ffmpeg.md) | Build, scores, key frames, QP offsets |
| [HDR](docs/hdr.md) | Luminance in nits for PQ and HLG, formats, limits |
| [C library](docs/api.md) | First program, use in an encoder, reference |
| [OpenCL](docs/opencl.md) | Use GPUs from AMD, Intel, NVIDIA and Apple |
| [CUDA](docs/cuda.md) | Build and use for NVIDIA GPUs |
| [Comparison](docs/comparison.md) | Accuracy and speed next to ATHENA's VCA |
| [Method](docs/method.md) | How the numbers are computed, and their limits |
| [Changelog](CHANGELOG.md) | What changed |

## Status

On JVET test sequences, the scores follow the size of x264 and x265 encodes with a rank correlation of 0.87 to 0.90, and shot detection found 120 of 120
cuts without false starts. [docs/comparison.md](docs/comparison.md) has the details and a comparison with ATHENA's VCA. Check your own content before
relying on thresholds.

OpenCL is tested on GPUs from NVIDIA and Intel. CUDA has not run on a GPU yet, so run its test before relying on it.

## Licence

GPLv3, or a commercial licence from [RudraStream](https://rudrastream.com) for products
that are not distributed under the GPL. See [LICENSING.md](LICENSING.md)
or write to Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>.
