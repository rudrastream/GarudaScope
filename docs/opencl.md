# OpenCL support

GarudaScope can run its block analysis on any OpenCL 1.2 device: graphics cards from AMD, Intel and NVIDIA, the graphics unit inside a
processor, and Macs. The results are the same as on the CPU.

There is nothing to install for building. The program looks for OpenCL when it starts an analysis, and works without it where there is none. On
Windows, OpenCL comes with the graphics driver.

- [Use](#use)
- [OpenCL or CUDA?](#opencl-or-cuda)
- [When it helps](#when-it-helps)
- [Requirements](#requirements)
- [Tests](#tests)
- [Problems](#problems)

## Use

See which devices there are. On a laptop with two GPUs, the list looks like this:

```sh
garudascope --list-devices
```

```text
--device cpu --gpu 0   <name of the processor>
--device opencl --gpu 0   <name of the graphics card>
--device opencl --gpu 1   <name of the GPU in the processor>
```

Then pick one:

```sh
garudascope --input video.y4m --device opencl --frames-csv frames.csv
garudascope --input video.y4m --device opencl --gpu 1 --frames-csv frames.csv
```

| Command line | C (`gscope_config.device`) | Behaviour |
| --- | --- | --- |
| `--device cpu` (default) | `GSCOPE_DEVICE_CPU` | CPU |
| `--device opencl` | `GSCOPE_DEVICE_OPENCL` | The OpenCL device number `--gpu`, or an error when there is none |
| `--device auto` | `GSCOPE_DEVICE_AUTO` | A graphics card if there is one and fewer than four processor threads, else the CPU. CUDA goes before OpenCL |

Graphics cards come first in the list, then graphics units inside a processor, then everything else. `auto` takes only graphics cards with their
own memory, because the other devices are often slower than the CPU code. Name them to use them.

In Python: `garudascope.analyze("video.mp4", device="opencl", gpu=0)`. In FFmpeg: `-vf garudascope=device=opencl:gpu=0`. In C,
`gscope_device_name()` gives the names for a menu.

## OpenCL or CUDA?

| | OpenCL | CUDA |
| --- | --- | --- |
| Graphics cards | AMD, Intel, NVIDIA, Apple | NVIDIA |
| Build | Always included | Needs the CUDA Toolkit and [an option](cuda.md#build) |
| First frame | The driver compiles the kernels first, which can take a second; many drivers remember the result | At once |

## When it helps

**On most computers the CPU is faster.** Use a GPU when the processor has few cores, or when its cores are busy with other work; measure first whether it
helps there.

The analysis needs little computing per sample, while every frame has to be copied to the graphics card first. SI, TI and HDR luminance always run on the CPU.

Measure on your own computer, without the time for reading files:

```sh
garudascope --input video.y4m --count 60 --benchmark 10 --device cpu
garudascope --input video.y4m --count 60 --benchmark 10 --device opencl
```

## Requirements

OpenCL 1.2 with the full profile, rounding to nearest, work-groups of 64, and little-endian memory. Every current desktop driver offers that.
Devices that lack something do not appear in the list.

On Linux, install the driver's OpenCL package and the loader, for example `ocl-icd-libopencl1` with `intel-opencl-icd`, `mesa-opencl-icd`
or the NVIDIA driver. `clinfo` shows what the system offers.

To build without OpenCL: `-DGSCOPE_ENABLE_OPENCL=OFF`.

## Tests

`opencl_0`, `opencl_1` and `opencl_2` compare the first three devices with the CPU in eight formats and require identical numbers. They report
"Skipped" where there is no such device. On a machine without a graphics card, the [PoCL](https://portablecl.org) driver can run them on the CPU.

So far they have passed on Windows on an NVIDIA GeForce RTX 5070 Laptop GPU and on the Intel Graphics of a Core Ultra 7 255HX, and on Linux
with PoCL and Intel's OpenCL driver for processors.

## Problems

| What happens | Remedy |
| --- | --- |
| The device is missing from `--list-devices` | Update the graphics driver. On Linux, check that `clinfo` shows it |
| `the requested device is not available`, but it is in the list | The driver rejects the program. Set the environment variable `GARUDASCOPE_DEBUG=1` and run again: its messages then appear |
| A test fails | Please [report it](troubleshooting.md#report-a-problem) with the name of the device and the driver version, and use the CPU until then |
