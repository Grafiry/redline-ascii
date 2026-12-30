# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""One-command video export and a self-contained mode comparison."""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def demo_frames(columns):
    """Compare the four representations on a single, stationary RGB image."""
    import cv2 as cv
    import numpy as np

    from redline import Renderer

    frame = cv.cvtColor(
        cv.imread(str(ROOT / "examples" / "bridge.png")), cv.COLOR_BGR2RGB
    )
    stills = [
        Renderer(columns, mode).raster(frame)
        for mode in ("mono", "gray", "color", "neural")
    ]
    width = stills[0].shape[1]
    for i, target in enumerate(stills):
        if i:
            for x in np.linspace(0, width, 14, dtype=int):
                composite = stills[i - 1].copy()
                composite[:, :x] = target[:, :x]
                composite[:, x : x + 2] = (182, 248, 255)
                yield composite
        for _ in range(30 if i < 3 else 48):
            yield target


def video_frames(cap, args):
    import cv2 as cv

    from redline import Renderer

    renderer = Renderer(args.columns, args.mode, args.weights)
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
        yield renderer.raster(rgb, detail=not args.flat, glow=not args.no_glow)


def encode(frames, fps, total, args, dest):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        from imageio_ffmpeg import get_ffmpeg_exe

        ffmpeg = get_ffmpeg_exe()
    first = next(frames, None)
    if first is None:
        raise ValueError("没有读到视频帧")
    h, w = first.shape[:2]
    cmd = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
    ]
    if args.input and not args.mute:
        cmd += [
            "-i",
            str(args.input.resolve()),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-af",
            "apad",
            "-shortest",
        ]
    cmd += [
        "-map_metadata",
        "-1",
        "-map_chapters",
        "-1",
        "-c:v",
        "libx264",
        "-threads",
        str(args.threads),
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    print(f"{w} × {h} · {fps:.3f} fps", flush=True)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        with proc.stdin as pipe:
            pipe.write(first.tobytes())
            n = 1
            for n, rgb in enumerate(frames, 2):
                if rgb.shape != first.shape:
                    raise ValueError("视频分辨率在中途发生变化")
                pipe.write(rgb.tobytes())
                if n % 30 == 0:
                    print(f"\r渲染中 {n} / {total or '?'}", end="", flush=True)
        if proc.wait():
            raise RuntimeError("FFmpeg 编码失败")
    print(f"\r完成 {n} 帧                ")


def main():
    parser = argparse.ArgumentParser(
        description="将视频转成 ASCII MP4。不传输入文件时渲染 6 秒示例。"
    )
    parser.add_argument("input", nargs="?", type=Path, help="输入视频")
    parser.add_argument("-o", "--output", type=Path, help="输出 MP4")
    parser.add_argument("-c", "--columns", type=int, default=112)
    parser.add_argument(
        "--mode", choices=["neural", "gray", "color", "mono", "wire"], default="neural"
    )
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--flat", action="store_true")
    parser.add_argument("--no-glow", action="store_true")
    parser.add_argument("--mute", action="store_true", help="不保留音轨")
    args = parser.parse_args()
    if args.input and not args.input.is_file():
        parser.error("找不到输入视频")
    if args.columns < 1 or args.threads < 1:
        parser.error("列数和线程数必须为正数")
    name = args.input.stem + "-ascii" if args.input else "demo"
    output = args.output or ROOT / "runs" / (name + ".mp4")
    if output.suffix.lower() != ".mp4":
        parser.error("输出文件扩展名必须是 .mp4")
    if output.exists():
        if args.output:
            parser.error("输出路径已存在，请换一个文件名")
        i = 2
        while output.exists():
            output = output.with_name(f"{name}-{i}.mp4")
            i += 1
    import cv2 as cv
    import torch

    torch.set_num_threads(args.threads)
    cv.setNumThreads(1)
    cap = None
    try:
        if args.input:
            cap = cv.VideoCapture(str(args.input))
            fps = cap.get(cv.CAP_PROP_FPS)
            if not cap.isOpened() or not 0 < fps < 1000:
                raise ValueError("无法打开视频或读取帧率")
            frames = video_frames(cap, args)
            total = max(0, int(cap.get(cv.CAP_PROP_FRAME_COUNT)))
        else:
            frames, fps, total = demo_frames(args.columns), 30, 180
        output.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            dest = Path(tmp) / "film.mp4"
            encode(frames, fps, total, args, dest)
            if output.exists():
                raise FileExistsError(output)
            dest.rename(output)
        print(output.resolve())
    except (ValueError, RuntimeError, OSError, cv.error) as exc:
        parser.error(str(exc))
    finally:
        if cap is not None:
            cap.release()


if __name__ == "__main__":
    main()
