# Output files

Every file is optional. Frame numbers start at 0 with the first analysed frame, after `--start`.

| Option | Content |
| --- | --- |
| [`--frames-csv`](#scores) | One row per frame |
| [`--segments-csv`](#scores) | One row per segment of `--segment-length` seconds, with the mean of its frames |
| [`--shots-csv`](#scores) | One row per shot, with the mean of its frames |
| [`--siti-csv`](#si-and-ti) | SI and TI per frame |
| [`--luminance-csv`](#hdr-luminance) | HDR luminance per frame; needs `--transfer pq` or `hlg` |
| [`--report`](#report) | Interactive web page: chart, block heatmap, shot table |
| [`--yuview`](#yuview) | Block scores for the [YUView](https://github.com/IENT/YUView) player |

The CSV files use commas, a decimal point and one header line. In an Excel with another decimal sign, import them with
Data > From Text/CSV instead of a double click.

## Scores

The frame file, with the chroma columns left out here:

```text
frame,spatial,temporal,level,motion,novelty,tone_change
0,0,0,16,0,1,0
1,0,0,16,0,0,0
```

Segment and shot files start with their number, `first_frame` and `frames` (the length), then have the same columns:

```text
shot,first_frame,frames,spatial,temporal,level,motion,novelty,tone_change
1,285,93,0.295835,0.0439853,120.678,0.441816,0.0210612,0.013013
```

| Column | Meaning | How to read it |
| --- | --- | --- |
| `spatial` | Spatial complexity, estimated bits per luma sample with chroma | 0 for a flat picture, around 0.3 for detailed video, above 0.5 for dense texture |
| `temporal` | The same after motion compensation | Near 0 for still pictures, close to `spatial` when prediction fails, as in the first frame |
| `level` | Mean luma value, 8-bit scale | 16 is black and 235 white in limited range |
| `motion` | Mean motion vector length in luma samples | Per frame, so 5 at 25 fps is 125 samples per second |
| `novelty` | Share of blocks that the previous frame cannot predict, 0 to 1 | Jumps at cuts. Always 1 in the first frame |
| `tone_change` | Change of the luma histogram since the previous frame, 0 to 1 | Jumps at cuts, fades and flashes |
| `spatial_u`, `spatial_v` | Spatial complexity of the chroma planes, per chroma sample | Usually far below `spatial` |
| `level_u`, `level_v` | Mean chroma values, 8-bit scale | 128 is neutral |

The chroma columns are missing with `--luma-only` and for monochrome video.

`temporal / spatial` tells how well prediction works: below 0.1 for fixed cameras and slow pans, above 0.5 for water, smoke, noise
and very fast motion. [method.md](method.md) has the definitions.

A segment starts with the first frame at or after `k * segment length`. With 23.976 fps and 1 second, segments therefore have 24 frames,
now and then 23.

## Estimates for an encode

With `--qp` the files above have two more columns. They come from a [model of an encoder](method.md#encoder-model) at that quantiser.

| Column | Meaning |
| --- | --- |
| `rate` | Estimated bits per luma sample, chroma included. Times width, height and frame rate it is a bitrate in bits per second |
| `psnr` | Estimated PSNR of luma in dB |

Use them to rank videos, or to see how bitrate and quality change with QP. For x264 and x265 with preset `medium` at constant QP, `rate` was
mostly 0.4 to 1.7 times the actual bits, and `psnr` about 1 dB off. Run the tool once for each QP. The default scores stay the
same and are much faster; choose them when you need speed and one number per frame, whatever the QP.

## SI and TI

| Column | Meaning |
| --- | --- |
| `SI` | Spatial information as in ITU-T P.910, 8-bit scale |
| `TI` | Temporal information, 8-bit scale. 0 in the first frame |

P.910 sums up a whole video as the *maximum* over time. Take the maximum of a column for that.

## HDR luminance

| Column | Meaning |
| --- | --- |
| `avg_nits`, `peak_nits` | Mean and highest luminance of the frame, in cd/m² |
| `dark_nits`, `bright_nits` | 1st and 99.9th percentile of luminance |
| `range_stops` | Dynamic range: log2 of bright over dark |
| `peak_rgb_nits`, `avg_rgb_nits` | Highest and mean value of the largest of red, green and blue. Their maxima over the video are MaxCLL and MaxFALL |

`bright_nits` is the better measure of highlights, because single noisy samples raise `peak_nits`. [hdr.md](hdr.md)
has examples, MaxCLL and MaxFALL, and the limits.

## Report

`--report report.html` writes one file that works offline in any browser: the scores over time, a block heatmap for the frame you
point at, and the shots. The maps are part of the file. Very long videos make it large, so analyse a part with `--count`,
or use the CSV files.

## YUView

The scores come as two statistics types, `spatial` and `temporal`, in thousandths of a bit per sample. Open the video in
YUView, then add the file to it as statistics and choose a type. The overlay then follows the playback.

```sh
garudascope --input video.y4m --block 16 --yuview blocks.csv
```

This file has two lines per block and frame. 1080p with 16x16 blocks makes about 16000 lines per frame.
