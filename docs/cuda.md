# NVIDIA GPU support

GarudaScope can run its block analysis on an NVIDIA GPU through CUDA. It is optional and off by
default. The results are the same as on the CPU. [OpenCL](opencl.md) also works with NVIDIA GPUs and needs no toolkit.

## What runs where

| Stage | Device |
| --- | --- |
| Conversion to the analysis plane | GPU |
| Spatial and temporal block scores, luma and chroma | GPU |
| Motion search | GPU |
| Tone histograms for shot detection | GPU |
| Full-size detail for `spatial`; half-sample refinement and chroma residual for `temporal` | CPU |
| SI, TI, HDR luminance and the encoder model (`--qp`) | CPU |
| Frame averages, shot decisions, file input and output | CPU |

## When it helps

CUDA has not been measured yet. With [OpenCL](opencl.md#when-it-helps), a laptop's graphics card was slower than its 20-thread processor in every test. The
frames have to be copied to the card with CUDA too, so do not expect much more. Measure before you decide:

    garudascope --input video.y4m --count 60 --benchmark 10 --device cpu
    garudascope --input video.y4m --count 60 --benchmark 10 --device cuda

## Build

Requirements:

- An NVIDIA GPU and driver. `nvidia-smi` shows both, and the CUDA version the driver supports.
- The CUDA Toolkit, in a version that is **not newer than the one `nvidia-smi` shows**. Older versions
  are in the [archive](https://developer.nvidia.com/cuda-toolkit-archive).
- A compiler that the toolkit supports. Visual Studio 2026 needs CUDA 13.2 or later.
- CMake 3.18, or 3.24 for `native`.

On Windows, install Visual Studio first and the toolkit second, so that the toolkit can add its Visual
Studio integration.

For the GPU in this machine:

    cmake -S . -B build-cuda -DGSCOPE_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native

For a build that runs on other machines, list the GPU generations. This covers Turing to Blackwell:

    cmake -S . -B build-cuda -DGSCOPE_ENABLE_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=75-real;80-real;86-real;89-real;120"

The other machines need only a driver, not the toolkit. Such a build also runs without an NVIDIA GPU, on
the CPU.

## Use

| Command line | API (`gscope_config.device`) | Behaviour |
| --- | --- | --- |
| `--device cpu` (default) | `GSCOPE_DEVICE_CPU` | CPU |
| `--device cuda` | `GSCOPE_DEVICE_CUDA` | GPU, or an error when there is none |
| `--device auto` | `GSCOPE_DEVICE_AUTO` | A graphics card if there is one and fewer than four processor threads, else the CPU |

`--gpu <n>` (`device_index`) selects a GPU when there are several. `--threads` sets how many frames are
in flight; the default with a GPU is at most 4.

## Tests

- `cuda` compares GPU and CPU results for eight formats and requires them to be identical. It reports
  "Skipped" when there is no usable GPU.
- `cuda_emulated` (Linux) runs the same CUDA source on the CPU, so it needs neither a GPU nor the
  toolkit.

## Common errors

| Message | Cause and remedy |
| --- | --- |
| `No CUDA toolset found` (CMake) | The toolkit or its Visual Studio integration is missing. Install it, or run its installer again with **Custom** and tick **Visual Studio Integration**. Then delete the build folder. |
| `unsupported Microsoft Visual Studio version` | The toolkit is older than the compiler. Install a newer toolkit. |
| `the requested device is not available` | The build has no CUDA support, or no GPU or driver was found. Check `nvidia-smi`. |
| `internal error` on the first frame | Often a program built for another GPU generation, or a toolkit newer than the driver. Build with `native`, or update the driver. |

## Licence of the CUDA runtime

CUDA builds link NVIDIA's runtime library, which has its own licence terms. Check them before you
distribute such a build. See [LICENSING.md](../LICENSING.md).
