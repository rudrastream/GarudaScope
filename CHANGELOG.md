# Changelog

## 1.0.0 (2026-12-25)

First version of the new code base. Scores are not comparable with earlier software.

- Spatial and motion-compensated complexity of luma and chroma in one unit, estimated bits per sample, per frame and block of 8, 16, 32 or 64
  luma samples.
- Estimated bitrate and PSNR for a given QP from a model of an encoder (`--qp`).
- Shot detection while streaming, robust against fades, flashes and changes of exposure.
- Threads share frames and the rows of a frame, so that a single frame is fast, too. Files are read ahead.
- 8, 10 and 12 bit; 4:0:0, 4:2:0, 4:2:2 and 4:4:4; PQ and HLG [luminance in nits](docs/hdr.md), MaxCLL and MaxFALL, for limited and full range.
- SI and TI as in ITU-T P.910.
- C API for encoders and video libraries: zero-copy input, NV12 and P010, time stamps, block maps, QP offsets
  per block, CMake package and pkg-config file, and an x264 example.
- FFmpeg filter for FFmpeg 7.1 and later.
- Python package for Python 3.9 and later.
- The `garudascope` tool, CSV output and an interactive HTML report.
- AVX-512, AVX2, SSE2 and NEON code paths with identical results. The processor is detected at run time;
  `--simd` overrides the choice and `--version` shows it.
- Universal macOS builds for Apple silicon and Intel.
- OpenCL support (`--device opencl`), found at run time, with the same results as the CPU; `--list-devices`.
- `--benchmark` measures the analysis without reading files.
- Optional CUDA support for NVIDIA GPUs (`GSCOPE_ENABLE_CUDA`, `--device cuda`) with the same results
  as the CPU.
- Logo and program icon.
- Comparison with ATHENA's VCA and the script that makes it (`tools/compare_vca.py`), and with EVCA,
  IVCA and SI/TI (`tools/compare_analysers.py`).
- Static library, shared library, or both in one build (`GSCOPE_BUILD_BOTH`).
- Prediction of bitrate ladders, tested with x264, x265, SVT-AV1 and VVenC (`tools/bitrate_ladder.py`).
- Guides, recipes and references in `docs/`.
- Two-pass motion search that suits CPU and GPU.
- Licensed under the GPLv3 or a commercial licence.
