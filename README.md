# REDLINE ASCII

[简体中文](readme_CN.md) · [Quick start](#quick-start) · [Python API](#python-api) · [Training](#training) · [License](#license)

Turn images and videos into printable ASCII, truecolor terminal output, or high-resolution character art. REDLINE ASCII is the frame-by-frame renderer behind *REDLINE: Dawn*. The trained U-Net ships with the repository and runs on CPU.

![An orange sports car crossing a bridge, rendered in 112 columns of ASCII](examples/render.png)

[View the source image](examples/bridge.png). Zoom in on the spokes, reflections, and bridge cables to see the individual characters.

## Quick start

Use Python 3.10 or later and Bash. From a terminal, run

```bash
git clone https://github.com/Grafiry/redline-ascii.git
cd redline-ascii
bash run.sh
```

The demo renders a six-second comparison of monochrome, grayscale, color, and neural modes using the same bridge image. Open `runs/demo.mp4` to watch it. The script checks your environment and installs missing dependencies in a local `.venv` if needed. The first installation requires internet access.

### Render a video

```bash
bash run.sh input.mp4
bash run.sh "my clip.mp4" -c 160 -o result.mp4
bash run.sh input.mp4 --mode color --mute
```

The script writes H.264 video at the source’s nominal frame rate and encodes the first audio track as AAC when available. Use `--mute` to skip audio. By default, files go to `runs/` and repeated runs get numbered filenames. Run `bash run.sh --help` for all options.

### Render an image

Install the CLI and Python library from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
redline examples/bridge.png -c 112 -o bridge.png
redline examples/bridge.png -c 80
```

Omit the output path for a truecolor terminal preview. Redirecting stdout produces plain text. Choose fewer columns for a faster render or a narrow terminal.

| Output | Example |
|---|---|
| Plain text | `redline examples/bridge.png -c 100 -o car.txt` |
| Truecolor ANSI | `redline examples/bridge.png -o car.ansi` |
| Grayscale PNG | `redline examples/bridge.png --mode gray -o gray.png` |
| Single grid without glow | `redline examples/bridge.png --flat --no-glow -o flat.png` |
| Silent MP4 via OpenCV | `redline input.mp4 -c 120 -o ascii.mp4` |

## How it works

Each cell covers 12 × 24 pixels. At 224 columns, a 16:9 image yields a 224 × 63 grid. The neural renderer chooses among 95 printable ASCII characters and solves for foreground color independently on each frame. The model has 15,532,239 parameters.

Text and ANSI use one glyph per cell. Raster output can subdivide high-contrast cells into four 6 × 12 glyphs. The glow comes from the rendered strokes. Use `--flat` to turn off subdivision or `--no-glow` to remove the glow.

The classical modes are `mono`, `gray`, `color`, and `wire`. Wire mode estimates the direction of bright lines in the input, so it works best on existing line art.

## Python API

Pass an RGB image as a NumPy array with dtype `uint8`. Reuse the renderer when processing multiple frames.

```python
import cv2
from redline import Renderer, text

image = cv2.imread("examples/bridge.png")[:, :, ::-1]
renderer = Renderer(columns=112)
cells = renderer.cells(image)  # Each cell contains ASCII code, R, G, B.
print(text(cells, ansi=True), end="")
rgb = renderer.raster(image)
```

## Training

Place PNG or JPEG frames in `frames/`. The training entry point uses the two original loss functions with a folder-based sampler. It saves the last checkpoint from each stage.

```bash
python -m redline.train frames --stage native --steps 360 --output runs/native.pt
python -m redline.train frames --stage dawn --init runs/native.pt --steps 480 --output runs/dawn.pt
redline examples/bridge.png --weights runs/dawn.pt -o custom.png
python -m unittest discover -s tests -v
```

The [bundled weights](redline/weights) retain the original tensor precision. The film’s training frames and validation split are not included. Training on your own images will produce different weights. Only load custom checkpoints from trusted sources.

## License

Copyright (c) 2026 Grafiry. The code, examples and trained weights are source-available under [MIT + No Capture 1.1](LICENSE), [upstream](https://github.com/the-shop/mitnc/tree/v1.1). This license includes exclusions in Section 2. The glyph atlas is derived from DejaVu Sans Mono Bold and retains its [separate font license](redline/LICENSE_DEJAVU).
