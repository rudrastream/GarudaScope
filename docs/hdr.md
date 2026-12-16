# HDR

GarudaScope analyses HDR video in PQ (HDR10) and HLG, with 10 or 12 bit. Besides the complexity scores it measures the luminance of every
frame in nits (cd/m²).

- [What you get](#what-you-get)
- [Measure luminance](#measure-luminance): [command line](#command-line), [Python](#python), [FFmpeg](#ffmpeg), [C](#c)
- [MaxCLL and MaxFALL](#maxcll-and-maxfall)
- [Read the values](#read-the-values)
- [Which formats work](#which-formats-work)
- [Accuracy and limits](#accuracy-and-limits)

## What you get

| Value | Meaning | Good for |
| --- | --- | --- |
| `avg_nits` | Mean luminance of the frame | Finding dark and bright scenes |
| `peak_nits` | Highest luminance of any sample | Finding extreme highlights; a single noisy sample can raise it |
| `bright_nits` | 99.9th percentile | How bright the highlights are; steadier than the peak |
| `dark_nits` | 1st percentile | How deep the blacks are |
| `range_stops` | log2 of `bright_nits` over `dark_nits` | Contrast within the frame; values below 0.005 nits count as 0.005 |
| `peak_rgb_nits` | Highest red, green or blue value of any sample | MaxCLL, see [below](#maxcll-and-maxfall) |
| `avg_rgb_nits` | Mean over the frame of the largest of red, green and blue | MaxFALL |

The first five are luminance, the brightness that the eye sees. The last two are light levels as HDR10 defines them. For white they are equal; for pure red
the light level is almost four times the luminance. Every sample of the full-size picture counts, also when the scores are computed at half resolution.

`spatial`, `temporal` and the shots need no HDR setting. They are computed on the code values, just as encoders work on them, and are the same with and
without `--transfer`.

## Measure luminance

The measurement depends on three properties of the video:

| Interface | Transfer function | Signal range | Chroma position |
| --- | --- | --- | --- |
| Command line | You state it with `--transfer` | `--range`, else from the Y4M header, else limited | `--chroma-position`, else top left |
| Python, files | Read from the file | Read from the file | Read from the file |
| Python, NumPy frames | `transfer="pq"` or `"hlg"` | `full_range=True`, else limited | `chroma_position="left"`, else top left |
| FFmpeg filter | Read from the video, or `transfer=pq` | Read from the video | Read from the video |
| C library | `config.transfer` | `config.range`, else limited | `config.chroma_position`, else top left |

This shows what the first frame of a file says about itself. `smpte2084` is PQ, `arib-std-b67` is HLG:

```sh
ffprobe -v error -select_streams v:0 -read_intervals "%+#1" -show_entries frame=color_transfer,color_range,chroma_location video.mkv
```

Ask for the frame, not the stream: broadcast HLG is often marked as `bt2020-10` in the header, so that old televisions accept it, and as HLG only beside the pictures.
Python and the filter take care of that.

If `chroma_location` is `left`, add `--chroma-position left` on the command line. This is the position of the chroma samples in 4:2:0. It matters at the edges of strong
colours: in one test clip with red lights, the wrong setting raised MaxCLL from 2015 to 3740 nits, while the averages changed by less than 1 %.

### Command line

```sh
ffmpeg -v error -i hdr10.mkv -f yuv4mpegpipe -strict -1 - | garudascope --y4m --input - --transfer pq --luminance-csv luminance.csv
ffmpeg -v error -i hlg.ts -f yuv4mpegpipe -strict -1 - | garudascope --y4m --input - --transfer hlg --luminance-csv luminance.csv
```

Raw 10-bit video with the full signal range:

```sh
garudascope --input hdr.yuv --size 3840x2160 --depth 10 --transfer pq --range full --luminance-csv luminance.csv
```

The file has one row per frame:

```text
frame,avg_nits,peak_nits,dark_nits,bright_nits,range_stops,peak_rgb_nits,avg_rgb_nits
60,88.6046,1210.54,0.313599,381.875,10.25,1567.41,136.028
```

The luminance is in this file only, not in the other CSV files or the web report.

### Python

Files need no options. This prints the average and the highlights of every shot:

```python
import garudascope

result = garudascope.analyze("hdr10.mkv")
for first, last in result.shots():
    avg = result.metrics["avg_nits"][first:last + 1].mean()
    highlights = result.metrics["bright_nits"][first:last + 1].max()
    print(f"frames {first}-{last}: average {avg:.0f} nits, highlights {highlights:.0f} nits")
```

```text
frames 0-49: average 8 nits, highlights 25 nits
frames 50-99: average 90 nits, highlights 461 nits
frames 100-149: average 235 nits, highlights 451 nits
```

`per_shot()` also has these columns, but as means over the shot. For highlights you normally want the maximum, as here.

### FFmpeg

With the [filter](ffmpeg.md), the values are metadata of every frame:

```sh
ffmpeg -i hdr10.mkv -vf garudascope,metadata=print:key=lavfi.garudascope.bright_nits:file=highlights.txt -f null -
```

### C

```c
gscope_config config;
gscope_config_init(&config);
config.width = 3840;
config.height = 2160;
config.bit_depth = 10;
config.transfer = GSCOPE_PQ;         /* or GSCOPE_HLG */
config.range = GSCOPE_RANGE_LIMITED; /* or GSCOPE_RANGE_FULL */
```

After `gscope_pull`, the values are in `gscope_metrics`. They are 0 for SDR. See [api.md](api.md) for a complete program.

## MaxCLL and MaxFALL

HDR10 video can carry two numbers that tell a display how bright the content gets. MaxCLL is the brightest value of any sample in the video, MaxFALL the highest mean of
any frame, both taken from the largest of red, green and blue (CTA-861.3). With `--transfer pq`, the command-line tool prints them at the end, and so does the FFmpeg
filter:

```text
Analysed 150 frames in 0.350773 s (427.627 fps, CPU, AVX-512): mean spatial 0.650744, mean temporal 0.334077, 3 shot(s)
MaxCLL 1791 nits, MaxFALL 235 nits
```

In Python:

```python
max_cll, max_fall = garudascope.analyze("hdr10.mkv").light_levels()
```

In C, take the maxima of `peak_rgb_nits` and `avg_rgb_nits` over all frames. x265 writes the numbers into the video:

```sh
ffmpeg -i hdr10.mkv -c:v libx265 -x265-params "hdr10=1:max-cll=1791,235" out.mkv
```

- Measure the **master**, the whole programme and without black bars. Bars lower MaxFALL.
- Do not measure a compressed copy. Compression errors can make single samples much brighter, and MaxCLL is the value of a single sample. A clip mastered
  for 1000 nits measured 2015 after strong compression, although only 0.05 % of its samples were above 1000. `bright_nits` hardly suffers.
- Some mastering tools leave out the very brightest samples. Their MaxCLL is then lower than the one here, which follows the definition.

## Read the values

- **The signal range matters.** If full range video is read as limited, or the other way round, all values are wrong. Blacks that never go
  near 0 nits, or highlights that are cut off, are typical signs.
- **Black bars count.** With letterboxing, `dark_nits` is that of the bars and `avg_nits` is lower than that of the picture. Crop first, for example
  with FFmpeg's `crop` filter.
- **HLG is relative.** Its luminance depends on the display. The values are those of a 1000-nit display, the reference of BT.2100, so a
  full signal always reads 1000 nits.
- **PQ is absolute.** The values are what the signal asks for, up to 10000 nits. A display may show less.
- **Compare scores only within one format.** The PQ, HLG and SDR versions of a scene have different code values, so their `spatial` and `temporal`
  differ too.

## Which formats work

| Format | Use | Note |
| --- | --- | --- |
| HDR10 | `pq` | |
| HDR10+ | `pq` | The dynamic metadata is not read |
| HLG | `hlg` | |
| Dolby Vision with an HDR10 or HLG base layer, like profiles 8.1 and 8.4 | `pq` or `hlg` | Measures the base layer; the dynamic metadata is not read |
| Dolby Vision profile 5, ICtCp | not supported | Other colour components, so all values would be wrong. Convert to HDR10 first |

Metadata in the video, such as existing MaxCLL values or the mastering display, is neither read nor written.

## Accuracy and limits

- **Made for BT.2020 colours.** Luminance and light levels are computed from the full colour signal, with the BT.2020 matrix for Y'CbCr with non-constant luminance.
  This is what HDR10 and HLG use. Video with another matrix, such as ICtCp, gives wrong values; the FFmpeg filter warns about it.
- **Chroma has fewer samples.** In 4:2:0 and 4:2:2, the missing chroma samples are interpolated. At sharp edges
  between strong colours the values can differ from those of the RGB master.
- **With `--luma-only`, colours are ignored.** Saturated colours then read much too dark (pure red with 263 nits as 2.3), and there are no light levels.
- **Checked against other implementations.** On random colours in PQ and HLG, with 10 and 12 bit and both signal ranges, all values agree with those of the Python
  library `colour-science` to within 0.05 %. The tests repeat such a check for every chroma format and every code path.
- **Checked with real files.** In an HLG test video with 19 grey patches from 1.1 to 1000 nits, every patch was measured to within 0.05 %.
- **The scores were compared with real encodes in SDR only.** How well they follow the bitrates of HDR encodes has not been measured yet.
- **It takes time.** On a server with two threads, the analysis in 1080p runs at about 1200 frames per second without luminance, 220 with PQ and 175 with HLG. It uses
  all processor threads, also when a GPU does the rest.

[method.md](method.md#hdr) has the formulas.
