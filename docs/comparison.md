# Comparison with ATHENA's VCA

The [Video Complexity Analyzer](https://github.com/cd-athena/VCA) (VCA) of the ATHENA laboratory is an open-source tool for the same task. This page
compares it with GarudaScope on JVET test sequences and other clips. Both ran unmodified, as separate programs. Two scripts
[repeat the measurements](#repeat-it).

**In short**

- `spatial` follows all-intra encodes and `temporal` the bitrate of random access encodes better than the features of VCA, EVCA and SI/TI. For the time of random
  access encodes, TI is often better.
- With default settings, GarudaScope is three to four times as fast as VCA. With its extra metrics switched off, VCA is 1.4 to 2.8 times as fast as
  GarudaScope.
- With four threads, GarudaScope returns the result of a single 1080p frame a little faster than VCA without its extra metrics. In 4K the two are equal.
- GarudaScope finds cuts without tuning. VCA finds them as well once its thresholds fit the content.
- GarudaScope measures the luminance of HDR video in nits, with MaxCLL and MaxFALL. VCA has no such function.

Contents: [Agreement with real encodes](#agreement-with-real-encodes), [Encoder model](#encoder-model), [Shot detection](#shot-detection), [HDR](#hdr), [Speed](#speed),
[How it was measured](#how-it-was-measured), [Limits](#limits), [Repeat it](#repeat-it)

## Agreement with real encodes

A good score puts videos in the same order as their encodes. Spatial scores are compared with **all-intra** encodes, temporal scores with
**random access** encodes, in both cases for bitrate (bits per pixel) and encoding time (processor time per pixel). The encoders are x264 and x265, preset `medium`, constant
QP 22, 27, 32 and 37. Random access has an intra picture about every second. Besides VCA, the tables contain [EVCA](https://github.com/cd-athena/EVCA) with its
own code, and SI/TI. All tools got the same 8-bit pictures.

The numbers are Spearman rank correlations, the mean over the four QP, for x264 / x265; 1 is a perfect order. **JVET** are 25 sequences from 416x240 to 4K.
GarudaScope's scores were improved while looking at them. **Other** are 24 clips up to 720p from 17 sources, which served only as a check. They had been compressed before.

| All-intra | JVET, bitrate | JVET, time | 1080p and 4K, bitrate | 1080p and 4K, time | Other, bitrate | Other, time |
| --- | --- | --- | --- | --- | --- | --- |
| GarudaScope `spatial` | **0.94 / 0.94** | **0.91 / 0.71** | **0.87 / 0.86** | **0.90 / 0.80** | **0.98 / 0.97** | **0.94 / 0.82** |
| VCA `E` | 0.88 / 0.90 | 0.84 / 0.60 | 0.77 / 0.77 | 0.79 / 0.67 | 0.90 / 0.91 | 0.88 / 0.72 |
| EVCA SC | 0.84 / 0.87 | 0.84 / 0.60 | 0.62 / 0.65 | 0.74 / 0.68 | 0.95 / **0.97** | **0.94** / 0.81 |
| SI | 0.60 / 0.63 | 0.55 / 0.31 | 0.73 / 0.73 | 0.75 / 0.64 | 0.84 / 0.89 | 0.84 / 0.72 |

| Random access | JVET, bitrate | JVET, time | 1080p and 4K, bitrate | 1080p and 4K, time | Other, bitrate | Other, time |
| --- | --- | --- | --- | --- | --- | --- |
| GarudaScope `temporal` | **0.91 / 0.89** | **0.81** / 0.64 | **0.82 / 0.82** | 0.69 / 0.55 | **0.95 / 0.96** | 0.79 / **0.79** |
| VCA `h` | 0.66 / 0.64 | 0.57 / 0.61 | 0.69 / 0.65 | 0.74 / 0.69 | 0.81 / 0.84 | 0.74 / 0.74 |
| EVCA TC | 0.79 / 0.79 | 0.72 / 0.52 | 0.40 / 0.41 | 0.40 / 0.23 | 0.91 / 0.91 | **0.84** / 0.78 |
| TI | 0.63 / 0.59 | 0.60 / **0.71** | 0.67 / 0.65 | **0.80 / 0.76** | 0.85 / 0.86 | 0.76 / 0.73 |

- **Random access time is the weak point.** TI is better for x265, and for 1080p and 4K with both encoders. EVCA is better for x264 on the other clips.
- For bitrate on all JVET sequences, the lead of `temporal` over every other feature is beyond chance (95 % intervals over contents). That of `spatial` is so over EVCA and SI;
  over VCA's `E` the interval just touches 0.
- 1080p and 4K are only 11 videos. There the lead of `temporal` over `h` and TI could be chance, although it stays when any one video is left out.

Why the scores work: `h` compares each block with the same place in the frame before, so a moving camera looks expensive to it, although encoders
predict such motion well. `temporal` searches for the motion first. Both scores also count chroma, which the others ignore, and `spatial`
sees the finest texture of the full-size picture.

## Encoder model

The [encoder model](method.md#encoder-model) (`--qp`) knows the quantiser, so it is not an equal competitor. Its `rate` reaches 0.97 / 0.97 for random access bitrate on
the JVET sequences, 0.91 / 0.91 for 1080p and 4K alone, and 0.97 / 0.98 on the other clips. It needs one run per QP.

You can repeat all of this with [`tools/compare_analysers.py`](../tools/compare_analysers.py), which downloads the other tools and needs only a folder with `.yuv` files.

## Shot detection

40 videos, each joined from four clips of different sequences: 120 cuts. A cut counts as found only at the exact frame.

| Tool | Found | False starts |
| --- | --- | --- |
| GarudaScope, default | 120 | 0 |
| VCA, default | 120 | 1294 |
| VCA, best of more than 20 settings | 120 | 0 |

The best setting was `--max-epsthresh 1000000000 --min-epsthresh 1.5 --max-sadthresh 200`. It was chosen on the same clips that it is judged on. VCA
expects shots of at least one second, which all shots here have. Fades and flashes were not compared.

## HDR

Both tools accept video with 10 and 12 bit. Only GarudaScope interprets it as HDR:

| | GarudaScope | VCA |
| --- | --- | --- |
| Transfer function | PQ and HLG | No setting |
| Signal range | Limited and full | No setting |
| Brightness | Average, peak, highlights and blacks in nits, and contrast in stops | `L`, a relative number |
| HDR10 metadata | Measures MaxCLL and MaxFALL | No |

[hdr.md](hdr.md) describes the values and their limits. This is a comparison of functions: all videos in the measurements on this page are SDR, so they do not
show how well the scores of either tool follow HDR encodes.

## Speed

Frames per second from start to exit of the program, reading uncompressed video included; median of three runs.

| Video | Threads | GarudaScope | VCA, default | VCA, only `E` and `h` |
| --- | --- | --- | --- | --- |
| 1920x1080 | 1 | 286 | 72 | 799 |
| 1920x1080 | 4 | 896 | 256 | 1706 |
| 3840x2160 | 1 | 86 | 20 | 190 |
| 3840x2160 | 4 | 225 | 69 | 325 |

By default VCA also computes entropy and edge density, which GarudaScope does not offer. The last column switches them off with
`--no-entropy --no-edgedensity`. GarudaScope in turn searches for motion, which VCA does not.

### Delay

Many frames at once are one thing, a single frame is another. A live encoder hands over a picture and needs its result before it can encode the next. These are
the milliseconds from the push of a picture to its result, with the frames in memory and nothing else in the queue; median:

| Video | Threads | GarudaScope | VCA, default | VCA, only `E` and `h` |
| --- | --- | --- | --- | --- |
| 1920x1080, 8 bit | 1 | 3.4 | 13.0 | 1.3 |
| 1920x1080, 8 bit | 4 | 1.0 | 13.0 | 1.3 |
| 3840x2160, 10 bit | 1 | 12.6 | 74 | 5.2 |
| 3840x2160, 10 bit | 4 | 5.1 | 74 | 5.2 |

VCA gives every frame to one thread, so more threads do not shorten the delay. In GarudaScope, threads without a frame of their own help with the rows of
the frames in progress. With HDR luminance, the 4K delay falls from 33 to 10 ms.

## How it was measured

- **Versions:** a build of GarudaScope 1.0.0 before its release, and VCA v2.0+24 (commit `f2f470c`, February 2026). Both were built with GCC in
  release mode and used AVX2, VCA with its NASM assembly. FFmpeg 4.4.2 with x264 and x265.
- **Computer:** Intel Core Ultra 7 255HX, in a virtual Linux machine with four processors.
- **Agreement with encodes:** complete videos and settings as described there, on the same computer under Windows, with FFmpeg 9.0 and one run per encode. The last frame of
  our copy of BasketballDrive does not belong to the scene and was left out.
- **Shot test:** clips of 60 frames from JVET sequences, scaled to 854x480, without SlideEditing and SlideShow, which can have cuts of their own.
- **Speed:** BasketballDrive with 120 frames and Campfire with 30 frames, both as 8 bit.

## Limits

- 23 contents are few, and only 11 videos have 1080 lines or more. GarudaScope was improved while looking at them, which favours it there; the other clips
  are an independent check, but have no large pictures.
- The comparison was made by the makers of GarudaScope. Please repeat it on your own content.
- Only one preset per encoder was tested. Encoding times were measured once and contain some noise.

## Repeat it

For the agreement with encodes, see [above](#encoder-model). For shots and speed next to VCA you need Python 3.8, FFmpeg with libx264 and libx265, and both programs:

```sh
python3 tools/compare_vca.py --garudascope build/garudascope --vca path/to/vca --out results --height 480 *.yuv
```

Raw files must state their format in the name, like `Cactus_1920x1080_50.yuv`; name those with 10 bit in `--ten-bit`. Other video files work too.
`--help` lists the options. The results are in `results/report.md`, and the numbers of every clip in `results/clips.csv`.
