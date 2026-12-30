# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""Image, video and ANSI command line interface."""

import argparse
import sys
from pathlib import Path

import cv2 as cv
import torch

from . import MODES, Renderer, text


def render_video(args, engine):
    cap = cv.VideoCapture(str(args.input))
    writer = None
    count = 0
    try:
        rate = cap.get(cv.CAP_PROP_FPS)
        if not cap.isOpened() or not 0 < rate < 1000:
            raise ValueError("cannot open video or determine FPS")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = engine.raster(
                cv.cvtColor(frame, cv.COLOR_BGR2RGB), not args.flat, not args.no_glow
            )
            if writer is None:
                writer = cv.VideoWriter(
                    str(args.output),
                    cv.VideoWriter_fourcc(*"mp4v"),
                    rate,
                    (rgb.shape[1], rgb.shape[0]),
                )
                if not writer.isOpened():
                    raise ValueError("MP4 writer unavailable")
            writer.write(cv.cvtColor(rgb, cv.COLOR_RGB2BGR))
            count += 1
        if count == 0:
            raise ValueError("empty or undecodable video")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    print(f"{count} frames, {rate:.3f} fps, no audio", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(
        description="Render images as ASCII or convert video to silent MP4."
    )
    parser.add_argument("input", type=Path)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="PNG/JPEG, TXT, ANSI or MP4. Omit for terminal output.",
    )
    parser.add_argument("-c", "--columns", type=int, default=120)
    parser.add_argument("--mode", choices=MODES, default="neural")
    parser.add_argument(
        "--weights", type=Path, help="Optional checkpoint or directory of array shards"
    )
    parser.add_argument(
        "--flat",
        action="store_true",
        help="Do not refine edges in neural raster output",
    )
    parser.add_argument("--no-glow", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    a = parser.parse_args()
    if not a.input.is_file():
        parser.error("missing input file")
    if a.output and a.output.resolve() == a.input.resolve():
        parser.error("choose a different output path")
    if a.threads < 1 or a.columns < 1:
        parser.error("columns and threads must be positive")
    torch.set_num_threads(a.threads)
    cv.setNumThreads(1)
    ext = (
        a.output.suffix.lower()
        if a.output
        else (".ansi" if sys.stdout.isatty() else ".txt")
    )
    if ext not in (".txt", ".ansi", ".jpg", ".jpeg", ".png", ".mp4"):
        parser.error("unsupported output extension")
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        engine = Renderer(a.columns, a.mode, a.weights)
        if ext == ".mp4":
            render_video(a, engine)
            return
        frame = cv.imread(str(a.input))
        if frame is None:
            raise ValueError("cannot decode image; use .mp4 output for video input")
        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        if ext in (".txt", ".ansi"):
            string = text(engine.cells(rgb), ext == ".ansi")
            if a.output:
                a.output.write_text(string, encoding="ascii")
            else:
                sys.stdout.write(string)
        else:
            array = engine.raster(rgb, not a.flat, not a.no_glow)
            if not cv.imwrite(str(a.output), cv.cvtColor(array, cv.COLOR_RGB2BGR)):
                raise ValueError("cannot write image")
    except (ValueError, OSError, cv.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
