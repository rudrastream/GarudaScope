# GarudaScope - video encoding complexity analysis
# Copyright (C) 2026 RudraStream
# Contact: Vijayakumar Balakrishnan <vijayakumar@rudrastream.com>
# SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-RudraStream-Commercial
"""Set GARUDASCOPE_TOOL to the command-line tool to compare with its output as well."""

import csv
import os
import shutil
import subprocess
import threading

import garudascope
import numpy as np
import pytest
from garudascope import Analyzer, analyze, stream
from garudascope._video import open_video

W, H, FRAMES, CUT = 98, 66, 24, 10


def clip(chroma="420", depth=8):
    """A moving texture with a cut."""
    rows, columns = np.mgrid[0:H, 0:W]
    chroma_rows = (H + 1) // 2 if chroma == "420" else H
    chroma_columns = W if chroma == "444" else (W + 1) // 2
    frames = []
    for f in range(FRAMES):
        speed, bias = (0.21, 120) if f < CUT else (0.55, 60)
        luma = bias + 50 * np.sin((columns + 2 * f) * speed) * np.cos(rows * 0.17)
        planes = [luma, luma[:chroma_rows, :chroma_columns] * 0.5 + 60, luma[:chroma_rows, :chroma_columns] * 0.3 + 90]
        planes = [
            (np.round(p).astype(np.uint16) << (depth - 8)).astype(np.uint8 if depth == 8 else np.uint16) for p in planes
        ]
        frames.append(planes[: 1 if chroma == "400" else 3])
    return frames


def write_y4m(path, frames, colour, extra=""):
    with open(path, "wb") as f:
        f.write(f"YUV4MPEG2 W{W} H{H} F25:1 Ip A1:1 C{colour}{extra}\n".encode())
        for planes in frames:
            f.write(b"FRAME\n" + b"".join(p.tobytes() for p in planes))


def same(a, b):
    assert a.metrics.keys() == b.metrics.keys()
    for name in a.metrics:
        np.testing.assert_array_equal(a.metrics[name], b.metrics[name], name)
    np.testing.assert_array_equal(a.shot_starts, b.shot_starts)


def test_result():
    result = analyze(clip())
    assert len(result) == FRAMES and result.spatial.shape == (FRAMES,)
    assert result.spatial.min() > 0 and result.temporal[5] < result.spatial[5]
    assert result.shots() == [(0, CUT - 1), (CUT, FRAMES - 1)]
    shots = result.per_shot()
    assert list(shots["frames"]) == [CUT, FRAMES - CUT]
    assert shots["spatial"][1] == pytest.approx(result.spatial[CUT:].mean())
    segments = result.per_segment(0.4, fps=25)
    assert list(segments["first_frame"]) == [0, 10, 20] and list(segments["frames"]) == [10, 10, 4]
    assert "24 frames 98x66, 2 shots" in repr(result)
    with pytest.raises(AttributeError, match="switched on"):
        _ = result.SI
    with pytest.raises(ValueError, match="frame rate"):
        result.per_segment(1)


@pytest.mark.parametrize(
    "colour, chroma, depth",
    [
        ("420jpeg", "420", 8),
        ("422", "422", 8),
        ("444", "444", 8),
        ("mono", "400", 8),
        ("420p10", "420", 10),
        ("444p12", "444", 12),
        ("mono10", "400", 10),
    ],
)
def test_file_equals_arrays(tmp_path, colour, chroma, depth):
    frames = clip(chroma, depth)
    write_y4m(tmp_path / "a.y4m", frames, colour)
    from_file = analyze(tmp_path / "a.y4m", siti=True)
    assert from_file.fps == 25
    same(from_file, analyze(frames, siti=True, **({} if depth == 8 else {"bit_depth": depth})))


def test_array_layouts():
    frames = clip()
    want = analyze(frames)
    same(want, analyze([(y, np.stack([u, v], -1)) for y, u, v in frames]))
    same(want, analyze([(y, np.stack([u, v], -1).reshape(len(u), -1)) for y, u, v in frames]))
    i420 = [np.concatenate([p.ravel() for p in planes]).reshape(H * 3 // 2, W) for planes in frames]
    same(want, analyze(garudascope.split_i420(i) for i in i420))
    same(want, analyze([[np.asfortranarray(p) for p in planes] for planes in frames]))
    padded = [[np.pad(p, ((0, 0), (0, 9)))[:, :-9] for p in planes] for planes in frames]
    same(want, analyze(padded))
    flipped = [[np.ascontiguousarray(p[::-1])[::-1] for p in planes] for planes in frames]
    same(want, analyze(flipped))
    luma = analyze(np.stack([y for y, _, _ in frames]))
    np.testing.assert_array_equal(luma.level, want.level)
    assert (luma.spatial < want.spatial).all() and (luma.temporal <= want.temporal).all()  # the scores include chroma
    assert "spatial_u" not in luma.metrics


def test_p010():
    frames = clip(depth=10)
    p010 = [(y << 6, np.stack([u, v], -1) << 6) for y, u, v in frames]
    same(analyze(frames, bit_depth=10), analyze(p010, bit_depth=10, high_bits=True))


def test_maps_and_stream():
    frames = clip()
    result = analyze(frames, maps=True, block=16)
    assert {n: (m.dtype.name, m.shape) for n, m in result.maps.items()} == {
        "spatial": ("float32", (FRAMES, 5, 7)),
        "temporal": ("float32", (FRAMES, 5, 7)),
        "mv_x": ("int16", (FRAMES, 5, 7)),
        "mv_y": ("int16", (FRAMES, 5, 7)),
    }
    # The map has only the luma of the analysed picture, so it follows the score without being equal to it.
    assert np.corrcoef(result.maps["spatial"].mean((1, 2)), result.spatial)[0, 1] > 0.9
    seen = list(stream(iter(frames), maps="spatial", block=16))
    assert [f.index for f in seen] == list(range(FRAMES)) and [f.index for f in seen if f.shot_start] == [0, CUT]
    assert all(
        np.array_equal(f.maps["spatial"], m) and list(f.maps) == ["spatial"]
        for f, m in zip(seen, result.maps["spatial"])
    )
    assert seen[3].spatial == result.spatial[3]


def test_results_do_not_depend_on_threads():
    want = analyze(clip(), siti=True, qp=27)
    same(want, analyze(clip(), siti=True, qp=27, threads=1))
    same(want, analyze(clip(), siti=True, qp=27, threads=5, simd="baseline", device="auto"))
    assert want.rate[1:CUT].max() < want.rate[0]
    coarse = analyze(clip(), qp=37)
    assert (coarse.rate < want.rate).all() and (coarse.psnr < want.psnr).all()


def test_devices():
    names = [d[:2] for d in garudascope.devices()]
    assert names[0] == ("cpu", 0)
    want = analyze(clip(), siti=True)
    for device, gpu in names[1:]:
        same(want, analyze(clip(), siti=True, device=device, gpu=gpu))
    with pytest.raises(garudascope.GarudaScopeError, match="not available"):
        analyze(clip(), device="opencl", gpu=99)


def test_hdr():
    result = analyze(clip(depth=10), bit_depth=10, transfer="pq")
    assert (result.peak_nits >= result.avg_nits).all() and result.avg_nits.min() > 0
    assert (result.peak_rgb_nits >= result.peak_nits * 0.999).all()
    assert result.light_levels() == (result.peak_rgb_nits.max(), result.avg_rgb_nits.max())


def test_push_and_pull_from_two_threads():
    frames = clip()
    want = analyze(frames)
    with Analyzer(W, H, threads=2) as analyzer:
        assert analyzer.backend.startswith("CPU") and analyzer.pull() is None
        pusher = threading.Thread(target=lambda: [analyzer.push(f) for f in frames])
        pusher.start()
        got = []
        while len(got) < FRAMES:
            frame = analyzer.pull()
            if frame:
                got.append(frame.spatial)
        pusher.join()
    assert got == list(want.spatial)


def test_qp_offsets():
    with Analyzer(W, H, block=16) as analyzer:
        block_map = np.full(analyzer.map_shape, 0.49)
        block_map[0, 0] = 1.99
        offsets = analyzer.qp_offsets(block_map, 16, 1.0)
        assert offsets.shape == (5, 7) and abs(offsets.mean()) < 1e-5
        assert offsets[0, 0] - offsets[1, 1] == pytest.approx(2)
        with pytest.raises(ValueError, match="shape"):
            analyzer.qp_offsets(block_map[:2])


def test_errors(tmp_path):
    for options, text in (
        ({"block": 12}, "block"),
        ({"chroma": "411"}, "chroma"),
        ({"maps": ["nope"]}, "maps"),
        ({"bit_depth": 9}, "bit_depth"),
        ({"threads": -1}, "threads"),
    ):
        with pytest.raises(ValueError, match=text):
            Analyzer(W, H, **options)
    with pytest.raises(ValueError, match="16 to 16384"):
        Analyzer(8, 8)
    with pytest.raises(TypeError):
        analyze(clip(), no_such_option=1)
    with pytest.raises(ValueError, match="no frames"):
        analyze([])
    with pytest.raises(ValueError, match="single frame"):
        analyze(np.zeros((H, W), np.uint8))
    with pytest.raises(ValueError, match="BGR"):
        analyze(np.zeros((2, H, W, 3), np.uint8))
    with pytest.raises(ValueError, match="bit_depth"):
        analyze(np.zeros((2, H, W), np.uint16))
    with Analyzer(W, H) as analyzer:
        with pytest.raises(ValueError, match="3 planes"):
            analyzer.push(np.zeros((H, W), np.uint8))
        with pytest.raises(TypeError, match="uint8"):
            analyzer.push([np.zeros((H, W))] * 3)
        with pytest.raises(ValueError, match="shape"):
            analyzer.push([np.zeros((H, W), np.uint8)] * 3)
    with pytest.raises(ValueError, match="closed"):
        analyzer.pull()
    with pytest.raises(FileNotFoundError):
        analyze(tmp_path / "none.mp4")
    (tmp_path / "bad.y4m").write_bytes(b"YUV4MPEG2 Wx H64\n")
    with pytest.raises(ValueError, match="YUV4MPEG2"):
        analyze(tmp_path / "bad.y4m")


def test_incomplete_last_frame(tmp_path):
    write_y4m(tmp_path / "a.y4m", clip(), "420")
    data = (tmp_path / "a.y4m").read_bytes()
    (tmp_path / "a.y4m").write_bytes(data[:-5])
    assert len(analyze(tmp_path / "a.y4m")) == FRAMES - 1


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_ffmpeg(tmp_path):
    frames = clip()
    write_y4m(tmp_path / "a.y4m", frames, "420")
    name = tmp_path / "-odd: name.mkv" if os.name != "nt" else tmp_path / "-odd name.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-i", tmp_path / "a.y4m", "-c:v", "ffv1", f"file:{name}"], check=True)
    result = analyze(name)
    assert result.fps == 25
    same(result, analyze(frames))
    for _ in stream(name):
        break  # leaving early must stop ffmpeg and not raise
    write_y4m(tmp_path / "p.y4m", clip(depth=10), "420p10")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            tmp_path / "p.y4m",
            "-c:v",
            "ffv1",
            "-color_trc",
            "smpte2084",
            tmp_path / "p.mkv",
        ],
        check=True,
    )
    assert "avg_nits" in analyze(tmp_path / "p.mkv").metrics
    encoders = subprocess.run(["ffmpeg", "-v", "error", "-encoders"], capture_output=True, text=True).stdout
    if "libx265" in encoders:
        # Broadcast HLG: marked as bt2020-10 in the header and as HLG (18) in a message beside the pictures
        for position in (0, 2):
            hlg = tmp_path / f"h{position}.mkv"
            params = f"log-level=error:transfer=bt2020-10:atc-sei=18:chromaloc={position}"
            command = ["ffmpeg", "-v", "error", "-i", tmp_path / "p.y4m", "-c:v", "libx265", "-x265-params", params, hlg]
            subprocess.run(command, check=True)
            with open_video(hlg) as (form, pictures):
                assert (form.transfer, form.chroma_position) == ("hlg", "topleft" if position else "left")
                assert len(list(pictures)) == FRAMES
    (tmp_path / "text.mp4").write_text("no video")
    with pytest.raises(ValueError, match="ffmpeg cannot read"):
        analyze(tmp_path / "text.mp4")


@pytest.mark.skipif("GARUDASCOPE_TOOL" not in os.environ, reason="needs the command-line tool")
def test_equals_command_line_tool(tmp_path):
    write_y4m(tmp_path / "a.y4m", clip(), "420")
    subprocess.run(
        [os.environ["GARUDASCOPE_TOOL"], "--quiet", "--input", tmp_path / "a.y4m", "--frames-csv", tmp_path / "a.csv"],
        check=True,
    )
    result = analyze(tmp_path / "a.y4m")
    with open(tmp_path / "a.csv", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            assert all(
                float(v) == pytest.approx(result.metrics[n][i], rel=1e-5, abs=1e-9)
                for n, v in row.items()
                if n != "frame"
            )
