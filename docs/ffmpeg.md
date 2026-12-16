# FFmpeg filter

`garudascope` is a video filter. Pictures pass through unchanged; the scores go into the metadata of each frame, and
on request key frame marks and QP offsets go to the encoder. It is not part of FFmpeg itself, so you build
FFmpeg with it. Tested with FFmpeg 7.1, 8.1 and 9.1.

Without building FFmpeg you can still [pipe video into the `garudascope` tool](../README.md#use).

- [Build](#build)
- [Use](#use): [scores](#get-the-scores), [key frames](#key-frames-at-shots), [QP offsets](#qp-offsets), [HDR](#hdr)
- [Options](#options)
- [Metadata](#metadata)
- [How good are the QP offsets?](#how-good-are-the-qp-offsets)
- [Limits](#limits)
- [Licence](#licence)

## Build

1. Build and install the library. It must be the same kind of build as FFmpeg: the same compiler, system and
   architecture.

       cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$HOME/garudascope
       cmake --build build && cmake --install build

2. Add the filter to the FFmpeg source and build FFmpeg:

       git clone --depth 1 -b n9.1 https://github.com/FFmpeg/FFmpeg ffmpeg-source
       python3 ffmpeg/add_to_ffmpeg.py ffmpeg-source
       cd ffmpeg-source
       export PKG_CONFIG_PATH=$HOME/garudascope/lib/pkgconfig
       ./configure --pkg-config-flags=--static --enable-gpl --enable-version3 --enable-libgarudascope --enable-libx264
       make -j8

3. Check: `./ffmpeg -h filter=garudascope`

On Windows, use an [MSYS2](https://www.msys2.org) UCRT64 shell for both steps. A library from Visual Studio does not
link with an FFmpeg from GCC. Install the tools first:

    pacman -S git make diffutils python mingw-w64-ucrt-x86_64-{gcc,cmake,ninja,nasm,pkgconf,x264,x265}

## Use

### How it works

The filter sits in the chain like any other. It hands every picture to the analysis, waits for the result, and passes the same picture on with
the result attached:

    decoder -> scale -> garudascope -> encoder
                             |            ^
                             |            +-- key frame marks (keyframes=1), QP offsets (qp=...)
                             +-- scores as metadata, for the metadata filter, drawtext, ffprobe

**Where to put it:** after `scale`, `yadif` and other filters that change the picture, so that it sees what the encoder sees. That is essential for
`qp`, whose blocks must match the encoded picture.

At the end it prints a summary:

    [Parsed_garudascope_0 @ 0x7f1540001700] frames:720 shots:4 mean spatial:0.186799 mean temporal:0.035226

### Get the scores

Into a text file, with the encoder switched off:

    ffmpeg -i in.mp4 -vf garudascope,metadata=print:file=scores.txt -f null -

`scores.txt` then holds, for every frame:

    frame:99   pts:50688   pts_time:4.125
    lavfi.garudascope.spatial=0.0975222
    lavfi.garudascope.temporal=0.0307777
    ...

As CSV or JSON, through ffprobe:

    ffprobe -v error -f lavfi -i "movie=in.mp4,garudascope" -show_entries frame=pts_time:frame_tags=lavfi.garudascope.spatial,lavfi.garudascope.temporal -of csv=p=0
    ffprobe -v error -f lavfi -i "movie=in.mp4,garudascope" -show_entries frame=pts_time:frame_tags -of json

Inside `movie=`, escape colons and backslashes of Windows paths, or change to the folder of the video first.

While encoding at the same time:

    ffmpeg -i in.mp4 -vf garudascope,metadata=print:file=scores.txt -c:v libx264 -crf 23 -c:a copy out.mp4

### Key frames at shots

`keyframes=1` marks the first frame of each shot, `-force_key_frames source` makes the encoder follow the marks, and `-sc_threshold 0`
(x265: `scenecut=0`) turns off the encoder's own search:

    ffmpeg -i in.mp4 -vf garudascope=keyframes=1 -force_key_frames source -c:v libx264 -crf 23 -sc_threshold 0 out.mp4
    ffmpeg -i in.mp4 -vf garudascope=keyframes=1 -force_key_frames source -c:v libx265 -crf 26 -x265-params scenecut=0 out.mp4

In shots longer than the encoder's key frame interval (`-g`, 250 frames by default in x264) it still adds key frames.

### QP offsets

`qp` replaces the encoder's adaptive quantisation: detailed blocks, where errors are hard to see, get a higher QP, smooth blocks a lower one.

    ffmpeg -i in.mp4 -vf garudascope=qp=1.5 -c:v libx264 -x264-params aq-strength=0.01 out.mp4
    ffmpeg -i in.mp4 -vf garudascope=qp=1.5 -c:v libx265 -x265-params aq-strength=0.01 out.mp4

Both encoders ignore offsets when their own adaptive quantisation is off, hence 0.01 and not 0.

Everything together, with scaling:

    ffmpeg -i in.mp4 -vf "scale=1280:-2,garudascope=keyframes=1:qp=1.5" -force_key_frames source -c:v libx264 -crf 23 -sc_threshold 0 -x264-params aq-strength=0.01 -c:a copy out.mp4

### HDR

The filter reads PQ and HLG from the video and then adds luminance:

    ffmpeg -i hdr10.mkv -vf garudascope,metadata=print:key=lavfi.garudascope.peak_nits:file=peak.txt -f null -

If the file does not name its transfer function, use `garudascope=transfer=pq`. [hdr.md](hdr.md) explains the values and their limits. For PQ video, the filter also prints [MaxCLL and MaxFALL](hdr.md#maxcll-and-maxfall) at the end.

### More examples

[recipes.md](recipes.md#ffmpeg-filter) has an HLS ladder with aligned shots, thumbnails of every shot, and scores drawn into the picture.

## Options

Options follow the name of the filter, separated by colons: `garudascope=block=16:siti=1:keyframes=1`. `ffmpeg -h filter=garudascope` lists
them too.

| Option | Default | Meaning |
| --- | --- | --- |
| `block` | 32, or 16 with `qp` | Block size: 8, 16, 32 or 64. Scores of different block sizes are not comparable |
| `quant_step` | 10 | Quantiser step the estimate refers to |
| `coring` | 0 | Ignore coefficients below this value, for example 4 for film grain |
| `full_res` | 0 | Analyse at full instead of half resolution |
| `luma_only` | 0 | Skip the chroma planes |
| `siti` | 0 | Also compute SI and TI |
| `encode_qp` | 0 | 1 to 51 also estimates [bitrate and PSNR](output.md#estimates-for-an-encode) at this QP |
| `transfer` | `auto` | `sdr`, `pq` or `hlg`; `auto` reads it from the video. PQ and HLG add luminance |
| `keyframes` | 0 | Mark the first frame of each shot as a key frame, and no other |
| `qp` | 0 | Strength of the QP offsets; 1 to 1.5 is a starting point |
| `device`, `gpu` | `cpu`, 0 | `opencl`, `cuda` or `auto`, and the number of the device, see [opencl.md](opencl.md) |
| `workers` | 0 | Analysis threads; 0 follows FFmpeg's `-filter_threads` |

## Metadata

The keys are `lavfi.garudascope.` plus the column names in [output.md](output.md): `spatial`, `temporal`, `level`,
`motion`, `novelty`, `tone_change`, `shot_start` (1 or 0), and `spatial_u`, `spatial_v`, `level_u`, `level_v`. `SI` and
`TI` come with `siti=1`, `rate` and `psnr` with `encode_qp`; `avg_nits`, `peak_nits`, `dark_nits`, `bright_nits`, `range_stops`, `peak_rgb_nits` and `avg_rgb_nits` with PQ and HLG.

## How good are the QP offsets?

They travel as FFmpeg's region-of-interest side data, for blocks of 16x16. FFmpeg's libx264, libx265, VAAPI, Quick
Sync and libvpx encoders read that data, with different limits; only libx264 and libx265 are tested here. Hardware encoders
accept only a few regions, so they are not a good match.

Bitrate at the same SSIM, against no adaptive quantisation, on five short 640x360 clips with preset `fast`:

| Encoder | `garudascope=qp=1.5` | The encoder's own method |
| --- | --- | --- |
| libx264 | -4 to -23 % | -2 to -27 % |
| libx265 | +1 to -16 % | -3 to -14 % |

That is a small test and only one metric. The offsets also lower the file size at the same CRF, so compare at equal
size or quality and not at equal CRF.

If something does not work, see [troubleshooting.md](troubleshooting.md#ffmpeg-filter).

## Limits

- The filter holds back as many frames as it has analysis threads.
- Planar, NV12-like and gray formats with 8, 10 or 12 bit. FFmpeg converts others, which can cost time.
- Frames must be in system memory: put `hwdownload,format=nv12` before the filter for frames on a GPU.

## Licence

`vf_garudascope.c` is under the LGPL 2.1 or later, like most of FFmpeg. The library is not: with it under the GPLv3, the whole FFmpeg
build falls under the GPLv3, and FFmpeg's configure asks for `--enable-gpl --enable-version3`. Holders of a commercial
licence can write to <vijayakumar@rudrastream.com> about other builds.
