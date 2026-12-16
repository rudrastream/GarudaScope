# Method

How the numbers are computed, for readers who want to check, compare or cite them. [output.md](output.md) explains how to read them.

- [Analysis plane](#analysis-plane)
- [Spatial complexity](#spatial-complexity)
- [Temporal complexity](#temporal-complexity)
- [Encoder model](#encoder-model)
- [Shots](#shots)
- [HDR](#hdr)
- [SI and TI](#si-and-ti)
- [CPU and GPU](#cpu-and-gpu)
- [Validation status](#validation-status)

## Analysis plane

Each plane is converted to a 10-bit scale and, by default, averaged 2x2 to half resolution.
`--full-res` keeps the original resolution. Blocks are 8, 16, 32 or 64 luma samples wide. Partial
blocks at the right and bottom edges are completed by repeating the last sample, so the whole
picture counts.

## Spatial complexity

Each block goes through an orthonormal two-dimensional DCT. A coefficient `c` (8-bit scale),
coded with quantiser step `q`, is charged the rate of a Gaussian source at high resolution:

    bits(c) = 1/2 * log2(1 + (max(|c| - coring, 0) / q)^2)

The block score is the sum over all coefficients except DC, divided by the number of samples. These scores of luma
fill the block maps. `spatial_u` and `spatial_v` are the means of the same for chroma.

The frame score `spatial` looks closer. Intra pictures spend many bits on the finest texture, which halving the picture hides.
So `spatial` is measured on the full-size picture, with DCTs of 16x16 for luma and 8x8 for subsampled chroma. Chroma is added in bits per
luma sample. Every fourth block is measured, in a fixed pattern over the picture. With `--full-res`
all blocks count, in the size set by `--block`.

This is an estimate for ranking content, not a bitrate prediction. Set `--quant-step` near the
step size you encode with. Scores for different steps or block sizes are not comparable.

The DCT uses recursive halving (B. G. Lee, IEEE Trans. ASSP, 1984), in 32-bit floating point and
without normalisation; the scale is part of the quantiser step. The rates of four coefficients are
added by multiplying their arguments before one logarithm, which is approximated to 0.001 bit.

## Temporal complexity

Each block is predicted from the previous frame with a motion search (up to 16 analysis samples
in each direction, which is 32 luma samples at half resolution). The first pass searches every block on its own, in steps of 8, 4, 2 and 1. The
second tries the vectors its four neighbours found, and refines a better one by one sample. The residual,
DC included, is scored as above.

For the `temporal` score, the vectors are then refined to half an analysis sample with the six-tap filter of H.264. A block counts with
the lower of its residual and its own detail, as an encoder would choose. The block map shows this for luma. The frame score is the mean
over the blocks plus the same for both chroma planes, which are predicted with the vectors of luma, in bits per luma sample.
It is measured on the analysis plane, because at full size noise hides how well prediction works.

`temporal / spatial` is low when prediction works well. It is a guide and not an exact share, as the two are measured at different sizes.
The first frame has no prediction, so its `temporal` is the detail of the analysis plane.

`motion` is the mean vector length.

## Encoder model

One score per frame cannot be right for every quantiser. At a low QP fine texture decides the bitrate, at a high QP an encoder drops it and large
changes decide. With `--qp`, GarudaScope therefore also runs a small model of a block-based encoder at that QP. It works on the full-size picture.

For every block of 32x32 luma samples it compares three ways of coding and keeps the one with the lowest cost `error + lambda * bits`:

- **skip**: prediction with the vector of the left or upper block or zero, nothing coded; 1 bit
- **inter**: prediction with the vector of the search above, refined to half a sample with the six-tap filter of H.264; the vector
  is charged as an exponential Golomb code of the difference from its neighbour
- **intra**: the block without its DC

Texture and residual go through DCTs of 8x8 or 16x16, whichever is cheaper, and are quantised with `step = 2^((QP - 4) / 6)`. Levels are rounded up
from 2/3 of a step for intra and 5/6 for inter blocks, as encoders do, so that faint noise costs nothing. A level `n` takes `4 + 1.5 * log2(n)` bits. `lambda` is
the usual `0.85 * 2^((QP - 12) / 3)`. Chroma is coded in the same way with 8x8 transforms.

`rate` is the sum of the bits divided by the luma samples. `psnr` follows from the luma error; skipped blocks count at least the error of
coding them as intra blocks, because still areas keep the error of the picture that they were first coded in.

The constants are typical values for encoders. None was fitted to the measurements in [comparison.md](comparison.md#encoder-model). The model knows one reference
picture, the one before, and no B-frames, deblocking or rate control.

## Shots

A shot starts when the picture changes suddenly *and* its structure changes with it.

**Sudden change.** `novelty` is the share of blocks that motion compensation cannot predict or whose level jumps. `tone_change` is
half the L1 distance between 64-bin luma histograms. One of them must rise by more than 0.35 above its mean over the last 12 frames.

**Changed structure.** Fades, flashes, flicker and automatic exposure also change the picture suddenly, but not what it shows. Two
measures on a thumbnail of about 80x45 cells tell them apart:

- `changed`: the share of 4x4-cell patches whose pattern no longer matches the frame before (normalised correlation below 0.7). It does
  not depend on brightness and contrast.
- `layout`: the correlation of the whole thumbnails.

There is no new shot when `changed` is below 0.2, or when `layout` is above 0.7 while the mean brightness jumps by more than 20 of 255
levels. A cut between two views from the same camera position keeps much of the layout but changes patches, so it is found.

**Noise.** When prediction always fails, nothing can rise. There a shot starts when `novelty` is above 0.65, `layout` below 0.3 and `changed`
above 0.7.

**Black.** Frames without a picture belong to the shot before. The first picture after them starts a new shot. At the very beginning of
a video it does so only when it appears suddenly, so a slow fade from black adds no start.

Two starts are at least 4 frames apart. The decision uses only frames already seen, so it works live.

**How well it works.** On two sets of test clips made from real footage, with other random combinations than those used for tuning:

| Content | Clips | Result |
| --- | --- | --- |
| Cuts | 144 | 144 found |
| Cuts in strong noise | 48 | 46 found |
| Cuts in very dark pictures | 48 | 46 found |
| Fades through black | 72 | 72 found, no extra starts |
| Fades to black | 96 | No false starts |
| Fades from black | 96 | No false starts in slow ones. In 15 of the 48 short ones, up to 12 frames, the picture starts a shot |
| Flashes | 48 | 3 false starts |
| Dissolves | 72 | 16 found |

Known limits: most dissolves are missed. Very strong flashes and glitch effects can be reported as shots.

## HDR

PQ and HLG code values are roughly uniform to the eye, and encoders work on them directly, so both
scores are computed on code values. Light is measured separately, for every sample of the full-size picture:

1. Chroma is interpolated linearly to the size of luma. Its samples sit on the even columns. With 4:2:0 they sit on the even rows (`topleft`) or
   half-way between two rows (`left`).
2. The BT.2020 matrix for non-constant luminance gives R', G' and B', which are limited to 0 to 1.
3. The PQ EOTF (SMPTE ST 2084) turns them into nits. For HLG, the inverse OETF gives scene light, and the OOTF for a 1000-nit display (ITU-R BT.2100) multiplies
   all three by the scene luminance to the power of 0.2.
4. The luminance is 0.2627 R + 0.6780 G + 0.0593 B, the light level max(R, G, B).

Reported are mean and peak of both, and the 1st and 99.9th percentile of luminance (`dark_nits`, `bright_nits`) from a histogram with 1024 bins per doubling.
`range_stops = log2(bright / dark)` has a floor of 0.005 nits. [hdr.md](hdr.md#accuracy-and-limits) lists the limits.

Signal range is limited unless the Y4M header or `--range` says otherwise.

## SI and TI

Standard deviation of the Sobel magnitude over interior samples, and of the frame difference, as in
ITU-T P.910, divided by `2^(bit depth - 8)` so that all depths share the 8-bit scale.

## CPU and GPU

The same arithmetic runs on both, in the same order and without fused multiply-add, so the results are
bit-identical. That also holds between AVX-512, AVX2, SSE2, NEON and plain C++. Fused multiply-add would be a
little faster, but its rounding differs, so it is not used. [cuda.md](cuda.md) lists what runs on the GPU;
OpenCL divides the work in the same way.

## Validation status

- The computation is tested against double-precision references.
- On 25 JVET sequences, `spatial` has a rank correlation of 0.94 with the bitrate of all-intra encodes by x264 and x265, and `temporal`
  one of 0.90 with random access encodes. See [comparison.md](comparison.md).
- Shot detection found all 120 cuts between JVET clips without false starts, and was tested on fades and flashes, see [above](#shots).

Real content is more varied than that. Check your own before relying on thresholds.
