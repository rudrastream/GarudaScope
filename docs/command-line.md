# Command-line tool

    garudascope --input <file> [options]

The tool reads uncompressed video, analyses it and writes the results you ask for. Without any output option it only prints the
summary. Every option has exactly one form, `--name` or `--name value`.

- [Input](#input)
- [Analysis](#analysis)
- [Output](#output)
- [Exit codes](#exit-codes)

## Input

| Option | Default | Meaning |
| --- | --- | --- |
| `--input <file>` | required | A Y4M or raw YUV file, or `-` for standard input |
| `--y4m` | from the name | Read the input as Y4M. Needed only for standard input and files not named `.y4m` |
| `--size <W>x<H>` | from Y4M | Frame size of raw YUV, 16 to 16384 in each direction |
| `--depth <8\|10\|12>` | from Y4M, else 8 | Bit depth. More than 8 bit means 16-bit little-endian samples |
| `--chroma <400\|420\|422\|444>` | from Y4M, else 420 | Chroma format |
| `--fps <rate>` | from Y4M, else 25 | Frame rate. Only the length of segments depends on it |
| `--range <limited\|full>` | from Y4M, else limited | Signal range. Only the HDR luminance depends on it |
| `--start <n>` | 0 | Skip the first n frames |
| `--count <n>` | all | Analyse at most n frames |

**Y4M** carries its own size, format and frame rate, so it needs nothing else:

```sh
garudascope --input video.y4m --frames-csv frames.csv
```

**Raw YUV** has no header. State what is in the file:

```sh
garudascope --input clip.yuv --size 1920x1080 --frames-csv frames.csv
garudascope --input clip.yuv --size 3840x2160 --depth 10 --fps 50 --frames-csv frames.csv
```

Planes must follow each other as Y, U, V without gaps (`yuv420p`, `yuv422p10le` and so on). Convert NV12 or P010 with
FFmpeg first. The Python package and the C library accept them directly.

**Everything else** goes through FFmpeg:

```sh
ffmpeg -i video.mp4 -f yuv4mpegpipe -strict -1 - | garudascope --y4m --input - --frames-csv frames.csv
```

`-strict -1` is needed for more than 8 bit and does no harm otherwise. Useful additions, all before `-f`:

| FFmpeg option | Effect |
| --- | --- |
| `-ss 60 -t 10` (before `-i`) | Only 10 seconds from 1:00 on |
| `-vf scale=1280:-2` | Analyse at the resolution you will encode |
| `-vf yadif` | Deinterlace first. Interlaced pictures give wrong scores |
| `-pix_fmt yuv420p` | Convert RGB or unusual formats |
| `-v error` | Hide FFmpeg's messages |

## Analysis

| Option | Default | Meaning |
| --- | --- | --- |
| `--block <8\|16\|32\|64>` | 32 | Block size in luma samples |
| `--quant-step <q>` | 10 | Quantiser step the estimate refers to, 0.5 to 255 |
| `--coring <t>` | 0 | Ignore coefficients below t |
| `--full-res` | off | Analyse every sample instead of the picture at half resolution |
| `--luma-only` | off | Skip the chroma planes |
| `--qp <1..51>` | off | Also estimate [bitrate and PSNR](output.md#estimates-for-an-encode) of an encode with this QP. Takes about six times as long |
| `--siti` | off | Also compute SI and TI (ITU-T P.910) |
| `--transfer <sdr\|pq\|hlg>` | sdr | HDR transfer function; `pq` and `hlg` add luminance metrics, see [hdr.md](hdr.md) |
| `--chroma-position <topleft\|left>` | topleft | Where the chroma samples of 4:2:0 sit. Only the HDR luminance depends on it |
| `--threads <n>` | all processors | Worker threads. Files are read by 1 to 4 further threads |
| `--device <cpu\|opencl\|cuda\|auto>` | cpu | Where to analyse. [OpenCL](opencl.md) works with most graphics cards, but the CPU is [usually faster](opencl.md#when-it-helps); `cuda` needs a [build with CUDA](cuda.md) |
| `--gpu <n>` | 0 | Which device of that kind, see `--list-devices` |
| `--simd <auto\|baseline\|avx2\|avx512>` | auto | Force a code path. `baseline` is SSE2 or NEON |

`--threads`, `--device`, `--gpu` and `--simd` change only the speed, never the results.

**Block size.** 32 is fine for decisions per frame, shot or segment. Use 16 for maps and adaptive quantisation. 64 matches the largest blocks of HEVC and
suits 4K, or maps with one value per such block. Smaller blocks follow details and motion more closely, so `temporal` comes out lower. For ranking
videos, 32 and 64 were [equally good](comparison.md#agreement-with-real-encodes) and 8 was slightly worse.

**Quantiser step.** It decides which details count. A coarse step ignores faint texture that your encoder would throw away
as well. In H.264 and HEVC the step is about `2^((QP - 4) / 6)`:

| QP | 22 | 24 | 27 | 32 | 37 |
| --- | --- | --- | --- | --- | --- |
| `--quant-step` | 8 | 10 | 14 | 25 | 45 |

**Coring.** Film grain is detail to the analysis. If your encoder removes grain, or synthesises it as AV1 can, start with
`--coring 4`.

**Full resolution.** Half resolution is about three times as fast, and grain and noise disturb it less. Use `--full-res` for
small videos, or when the finest detail matters.

## Output

| Option | File |
| --- | --- |
| `--frames-csv <file>` | Scores of every frame |
| `--segments-csv <file>` | Mean scores of every segment |
| `--segment-length <seconds>` | Length of those segments, default 1 |
| `--shots-csv <file>` | Mean scores of every shot |
| `--siti-csv <file>` | SI and TI of every frame. Turns on `--siti` |
| `--luminance-csv <file>` | HDR luminance of every frame. Needs `--transfer` |
| `--report <file>` | Web page with chart, heatmap and shot table |
| `--yuview <file>` | Block scores for the YUView player |
| `--quiet` | Print errors only |
| `--benchmark <n>` | Load the frames into memory, then analyse them n times. For measuring speed; writes no files |
| `--list-devices` | Show the processor and the GPUs that can be used |
| `--help`, `--version` | Show the options; show version, processor and code path |

You can combine all of them in one run; the analysis is done only once. Existing files are overwritten.
[output.md](output.md) explains the files with examples.

**Measuring speed.** A fast processor analyses video faster than a disk or even the file cache delivers it: 4K with 10 bit has 25 MB per frame. To
measure the analysis itself, load some frames first:

```sh
garudascope --input video.y4m --count 60 --benchmark 10
```

The frames may take up to 4 GB of memory.

Results go to files, progress and the summary to standard error. That makes the tool safe in scripts:

```sh
garudascope --input video.y4m --quiet --frames-csv frames.csv || echo "analysis failed"
```

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | Success |
| 1 | The input could not be read, an output not written, or the device not used |
| 2 | Wrong options |
| 130 | Interrupted with Ctrl+C. The frames until then are in the files |

## See also

[recipes.md](recipes.md) for complete commands, [troubleshooting.md](troubleshooting.md) for error messages.
