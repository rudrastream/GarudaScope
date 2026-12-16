# C API

Everything is in [`garudascope/garudascope.h`](../include/garudascope/garudascope.h), in plain C.
[`examples/x264_encode.c`](../examples/x264_encode.c) is a complete encoder that uses it.

- [First program](#first-program)
- [Link](#link)
- [In an encoder](#in-an-encoder)
- [Pictures](#pictures)
- [Rules](#rules)
- [Functions](#functions)
- [Structures](#structures)
- [Status codes](#status-codes)
- [Compatibility](#compatibility)

## First program

Reads raw 8-bit 4:2:0 video and prints the scores of every frame. Save it as `scores.c`:

```c
#include <garudascope/garudascope.h>
#include <stdio.h>
#include <stdlib.h>

static void print(const gscope_metrics *m)
{
    printf("%llu%s spatial %.4f temporal %.4f\n", (unsigned long long)m->frame, m->shot_start ? " [shot]" : "",
           m->spatial, m->temporal);
}

int main(int argc, char **argv)
{
    if (argc != 4)
        return fprintf(stderr, "usage: scores <in.yuv> <width> <height>\n"), 2;
    const int width = atoi(argv[2]), height = atoi(argv[3]);
    FILE *in = fopen(argv[1], "rb");

    gscope_config config;
    gscope_config_init(&config);
    config.width = (uint32_t)width;
    config.height = (uint32_t)height;
    gscope_context *ctx = NULL;
    const gscope_status status = gscope_open(&config, &ctx);
    if (!in || status != GSCOPE_OK)
        return fprintf(stderr, "cannot start: %s\n", in ? gscope_status_text(status) : "no such file"), 1;

    const size_t luma = (size_t)width * height, chroma = (size_t)((width + 1) / 2) * ((height + 1) / 2);
    unsigned char *samples = malloc(luma + 2 * chroma);
    gscope_picture picture = {0};
    picture.plane[0] = samples;
    picture.plane[1] = samples + luma;
    picture.plane[2] = samples + luma + chroma;
    picture.stride[0] = width;
    picture.stride[1] = picture.stride[2] = (width + 1) / 2;

    gscope_metrics m;
    while (samples && fread(samples, 1, luma + 2 * chroma, in) == luma + 2 * chroma) {
        if (gscope_push(ctx, &picture) != GSCOPE_OK) /* copies the samples */
            break;
        while (gscope_pull(ctx, 0, &m, NULL) == GSCOPE_OK)
            print(&m);
    }
    while (gscope_pull(ctx, 1, &m, NULL) == GSCOPE_OK) /* wait for the rest */
        print(&m);
    gscope_close(ctx);
    free(samples);
    fclose(in);
    return 0;
}
```

```sh
cc scores.c -o scores $(pkg-config --cflags --libs --static garudascope)
./scores clip.yuv 1280 720
```

The pattern is always the same:

```c
gscope_config config;
gscope_config_init(&config);
config.width = 1920;
config.height = 1080;

gscope_context *ctx;
if (gscope_open(&config, &ctx) != GSCOPE_OK) { /* invalid configuration */ }

gscope_metrics m;
gscope_picture picture = {0};
while (next_picture(&picture)) {              /* your decoder */
    gscope_push(ctx, &picture);
    while (gscope_pull(ctx, 0, &m, NULL) == GSCOPE_OK)
        use(&m);
}
while (gscope_pull(ctx, 1, &m, NULL) == GSCOPE_OK)  /* wait for the rest */
    use(&m);
gscope_close(ctx);
```

## Link

The library is static by default. `-DBUILD_SHARED_LIBS=ON` makes it shared, and `-DGSCOPE_BUILD_BOTH=ON` builds both at once:

| | Shared | Static |
|---|---|---|
| CMake target with both | `GarudaScope::garudascope` | `GarudaScope::garudascope_static` |
| Windows, Visual Studio | `garudascope.dll` with `garudascope.lib` | `garudascope_static.lib` (`garudascope.lib` if built alone) |
| Linux | `libgarudascope.so` | `libgarudascope.a` |
| macOS | `libgarudascope.dylib` | `libgarudascope.a` |

The command-line program uses the static library if there is one, so it needs no other file. Under Windows a
program that uses the shared library needs `garudascope.dll` in its own folder or in the `PATH`.

With CMake, installed or as a subdirectory:

```cmake
find_package(GarudaScope 1.0 REQUIRED)        # or add_subdirectory(garudascope)
target_link_libraries(encoder PRIVATE GarudaScope::garudascope)
```

With pkg-config: `pkg-config --cflags --libs garudascope`, with `--static` if only the static library is installed. If both are,
the linker takes the shared one; name the file `libgarudascope.a` to get the other.
A C program that links the static library also needs the C++ runtime; both ways above take care of it.

## In an encoder

Push pictures in display order ahead of encoding, and use the results for each picture as they arrive:

| Encoder decision | Use |
| --- | --- |
| Start a closed GOP | `metrics.shot_start` |
| Frame QP, or bits per segment | `metrics.spatial` for intra pictures, `metrics.temporal` for the others |
| QP per block | `gscope_qp_offsets()` on `maps.spatial` |
| Candidates for motion search | `maps.mv_x`, `maps.mv_y`: the vector to the previous picture, in luma samples |
| Skip work in easy blocks | `maps.temporal` near 0 |

`gscope_qp_offsets()` fits x264 (`quant_offsets`, unit 16), x265 (`quantOffsets`, unit 16, or 8 with
`--qg-size 8`), and any encoder that takes a QP per block. Encoders with integer maps need rounding, and AV1
encoders a conversion to their own quantiser index. Set `config.block_size` to the unit or smaller.

On five short 640x360 clips with x264 at constant quality, strength 1.5 needed 6 to 23 % fewer bits for the same
SSIM than no adaptive quantisation. x264's own method saved 4 to 25 %. PSNR changed by -2 to +15 % bits. That is a
small test, so tune the strength on your own content. Use the offsets instead of the encoder's own adaptive
quantisation, not on top of it.

## Pictures

- **Layouts:** planar, or NV12, NV16 and P010 with `config.layout = GSCOPE_SEMIPLANAR`. P010 also needs
  `config.high_bits = 1` and `config.bit_depth = 10`.
- **Without a copy:** set `picture.release`. The library then reads your memory in place and calls
  `release(user)` once when it is done, from any thread. Add a reference to the frame before the push and drop it
  in the callback. The library still copies when it has to: semi-planar or `high_bits` input, SI and TI, GPU.
- **Time stamps:** `pts` and `user` come back with the result of the same picture.
- Pictures must be in system memory, also for analysis on a GPU.

## Rules

- Results come back in push order. `gscope_pull` returns `GSCOPE_AGAIN` (only with `wait = 0`) when none
  is ready and `GSCOPE_END` when every pushed frame has been returned. You can push more after that.
- Results need only the picture itself and the one before, so there is nothing to flush.
- **Threads:** with many pictures in the queue, every thread analyses a picture of its own. Threads without one help with the pictures in progress, row by row.
  An encoder that pushes one picture and waits for its result therefore also gains from several threads, and the results stay the same.
- Pull regularly: finished results are kept until you take them.
- One thread may push while another pulls. Two pushes, or two pulls, must not overlap, and nothing may overlap
  `gscope_close`. Different contexts are independent.
- After a seek, open a new context, because the next picture is compared with the one before.
- For block maps, size the arrays with `gscope_block_count()` and pass a `gscope_maps`.
- To use a GPU, set `config.device` to `GSCOPE_DEVICE_OPENCL` or, in a build with CUDA, `GSCOPE_DEVICE_CUDA`. `GSCOPE_DEVICE_AUTO` takes a
  graphics card only when there are few processor threads. `gscope_open` returns `GSCOPE_ERR_DEVICE` when the requested device is not available.
  `gscope_backend()` tells what is in use. The results do not depend on the device. See [opencl.md](opencl.md) and [cuda.md](cuda.md).
- The library picks the fastest code path for the processor. `config.simd` can force one; `gscope_open` returns
  `GSCOPE_ERR_SIMD` when the processor lacks it. `gscope_cpu()` describes the processor and system.
- Errors are negative; `gscope_status_text()` describes them. After `GSCOPE_ERR_INTERNAL` from a pull, close
  the context.

## Functions

| Function | Purpose |
| --- | --- |
| `gscope_config_init` | Fill a `gscope_config` with the defaults. Always call it first |
| `gscope_open` | Check the configuration, start the worker threads, return a context |
| `gscope_push` | Add the next picture in display order. Waits while the queue is full |
| `gscope_pull` | Get the next result in the same order, with or without waiting |
| `gscope_block_count` | Number of blocks, columns and rows of the block maps |
| `gscope_qp_offsets` | Turn a block map into QP offsets for an encoder |
| `gscope_close` | Stop the threads and free everything. Results that were not pulled are lost |
| `gscope_device_name` | Names of the processor, CUDA and OpenCL devices |
| `gscope_backend` | What runs the analysis, for example `CPU, AVX2` |
| `gscope_cpu` | Processor, system and architecture |
| `gscope_version` | Version of the library, for example `1.0.0` |
| `gscope_status_text` | Description of a status code |

## Structures

**`gscope_config`**

| Member | Default | Meaning |
| --- | --- | --- |
| `width`, `height` | must be set | Luma size, 16 to 16384 |
| `bit_depth` | 8 | 8, 10 or 12. Above 8, samples are 16-bit little-endian |
| `chroma` | `GSCOPE_420` | `GSCOPE_400`, `GSCOPE_420`, `GSCOPE_422` or `GSCOPE_444` |
| `layout`, `high_bits` | `GSCOPE_PLANAR`, 0 | See [Pictures](#pictures) |
| `transfer` | `GSCOPE_SDR` | `GSCOPE_PQ` and `GSCOPE_HLG` turn on the [luminance metrics](hdr.md) |
| `range` | `GSCOPE_RANGE_LIMITED` | Or `GSCOPE_RANGE_FULL`. Used for luminance only |
| `chroma_position` | `GSCOPE_CHROMA_TOPLEFT` | Or `GSCOPE_CHROMA_LEFT`. Where 4:2:0 chroma sits; used for luminance only |
| `block_size` | 32 | 8, 16, 32 or 64 luma samples |
| `quant_step`, `coring` | 10, 0 | Reference quantiser step; threshold for small coefficients |
| `full_resolution` | 0 | 1 analyses every sample instead of half resolution |
| `analyse_chroma` | 1 | 0 skips the chroma planes, which may then be `NULL` |
| `analyse_siti` | 0 | 1 also computes SI and TI |
| `qp` | 0 | 1 to 51 also estimates [bitrate and PSNR](output.md#estimates-for-an-encode) of an encode with this QP |
| `threads` | 0 | 0 means one per hardware thread |
| `device`, `device_index` | `GSCOPE_DEVICE_CPU`, 0 | CPU, OpenCL or CUDA device, see [opencl.md](opencl.md) and [cuda.md](cuda.md) |
| `simd` | `GSCOPE_SIMD_AUTO` | `GSCOPE_SIMD_BASELINE`, `GSCOPE_SIMD_AVX2`, `GSCOPE_SIMD_AVX512` |

**`gscope_picture`**: `plane` and `stride` (in bytes) for up to three planes, `pts` and `user` that come back with the result, and
`release` for use without a copy.

**`gscope_metrics`**: `frame`, `pts`, `user`, `shot_start` and the scores. The names are those of the CSV columns in
[output.md](output.md).

**`gscope_maps`**: pointers to your arrays `spatial`, `temporal`, `mv_x` and `mv_y`, each with `gscope_block_count()` items, row by row.
Leave those that you do not need at `NULL`.

## Status codes

| Code | Meaning | What to do |
| --- | --- | --- |
| `GSCOPE_OK` | Done | |
| `GSCOPE_AGAIN` | No result is ready yet | Push more, or pull later |
| `GSCOPE_END` | Every pushed picture has been pulled | Push more, or close |
| `GSCOPE_ERR_ARGUMENT` | Wrong configuration, missing plane, stride too small | Fix the call |
| `GSCOPE_ERR_MEMORY` | Out of memory | Close other contexts, use fewer threads |
| `GSCOPE_ERR_INTERNAL` | The analysis failed | Close the context |
| `GSCOPE_ERR_DEVICE` | The requested device is not available | Use `GSCOPE_DEVICE_AUTO` |
| `GSCOPE_ERR_SIMD` | The processor lacks the requested instructions | Use `GSCOPE_SIMD_AUTO` |

## Compatibility

Programs built for one 1.x version also run with later 1.x versions of the shared library. For that, start from
`gscope_config_init()` and set the other structures to zero (`= {0}`): later versions may use the reserved
members. `GSCOPE_VERSION_MAJOR`, `_MINOR` and `_PATCH` give the version of the header, `gscope_version()` that
of the library.
