# REDLINE ASCII 中文使用指南

[English](README.md) · [快速开始](#快速开始) · [训练](#训练)

**把图片和视频渲染成可以复制到终端的字符。** 这是《REDLINE · 破晓》使用的逐帧 ASCII 渲染器，包含导演版的 U-Net（15,532,239 个参数）、推理权重和传统字符模式。

![桥面上的跑车，使用神经 ASCII 在 112 列下渲染](examples/render.png)

[输入图像](examples/bridge.png) · 上图使用仓库里的权重和字模生成。放大可见车轮、车身反光和桥索由独立字符组成。

## 一键渲染视频

需要 Python 3.10+ 和 Bash。克隆仓库后在根目录执行下列任一命令。脚本会优先使用已有环境，依赖不齐时自动创建或复用项目内的 `.venv`，首次安装需要联网。神经渲染权重已经包含在仓库中。

```bash
# 用示例图生成 6 秒的模式切换演示
bash run.sh

# 把自己的视频逐帧转换为神经 ASCII，保留第一条音轨
bash run.sh input.mp4

# 指定输出文件和列数
bash run.sh "my clip.mp4" -c 160 -o result.mp4
```

默认输出到 `runs/`，遇到同名文件自动编号。加 `--mute` 可以静音，`--mode color` 可以使用更快的传统彩色模式。运行 `bash run.sh --help` 查看全部选项。示例展示黑白、灰度、彩色和神经渲染四种模式，使用同一张桥面图片。

脚本用 FFmpeg 输出 H.264 视频，有音轨时转为 AAC。没有系统 FFmpeg 时会尝试安装 `imageio-ffmpeg`。视频按标称帧率输出，可变帧率素材建议先转为固定帧率。脚本按每帧实际内容重新选字，长视频建议先用较少的列数试跑。

## 快速开始

需要 Python 3.10+。默认使用 CPU，无需另行下载模型。命令在仓库根目录运行。

```bash
git clone https://github.com/Grafiry/redline-ascii.git
cd redline-ascii
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m redline examples/bridge.png -c 112 -o bridge.png
python -m redline examples/bridge.png -c 80
```

在支持 24 位颜色的终端中，不指定输出路径会直接显示彩色字符，重定向到文件时默认输出纯文本。建议终端宽度大于列数。也可以将 `python -m redline` 简写为 `redline`。

| 想得到什么 | 命令 |
|---|---|
| 纯 ASCII 文本 | `redline examples/bridge.png -c 100 -o car.txt` |
| 24 位彩色终端文件 | `redline examples/bridge.png -o car.ansi` |
| 灰度渲染 | `redline examples/bridge.png --mode gray -o gray.png` |
| 单层字格，无辉光 | `redline examples/bridge.png --flat --no-glow -o flat.png` |
| 视频 | `redline input.mp4 -c 120 -o ascii.mp4` |

基础命令 `redline` 按输入标称帧率逐帧编码为无声 MP4，依赖 OpenCV 的视频编解码支持。较小的列数运行更快。`wire` 用于已有线条的输入，估算亮像素的主方向。它不能从一张照片恢复三维网格。

## 如何选列数

`-c` 指定每行的字符数。先用 80 列看构图，再加到 112 或 224 列检查细节。列数翻倍时，行数也大约翻倍，模型要处理的字格数量约为原来的四倍。

| 输入比例 | 列数 | 字格布局 | 输出像素 |
|---|---:|---|---|
| 16:9 | 80 | 80 × 22 | 960 × 528 |
| 16:9 | 112 | 112 × 32 | 1344 × 768 |
| 16:9 | 224 | 224 × 63 | 2688 × 1512 |

行数会取整，输出画幅可能与原图略有差异。若终端发生自动换行，先减小列数。

## 工作方式

1. 将输入按比例缩放到 12 × 24 像素的字格。以 224 列处理 16:9 图片时得到 224 × 63 格。
2. `neural` 从 95 个可打印 ASCII 字符中逐格选字，独立计算前景颜色。每一帧只使用当前图像。`mono`、`gray`、`color`、`wire` 直接使用传统算法。
3. 文本和 ANSI 每格输出一个字符。光栅输出会在对比度高的位置混合四个 6 × 12 的细分字符。辉光由字符发光量计算，没有原图垫底。
4. 本项目将影片的细分层与显示代码移植为 NumPy，保留单帧选字和颜色求解。影片专用的时间轴、扫描线、字幕、三维场景和声音不在渲染器中。不同数值后端的舍入及显示效果可能有细微差异。

## Python 调用

输入为 RGB 顺序的 `uint8` 数组。批量处理时可以在循环外创建一次 `Renderer`，每帧复用。

```python
import cv2
from redline import Renderer, text

image = cv2.imread("examples/bridge.png")[:, :, ::-1]  # BGR -> RGB
renderer = Renderer(columns=112)
cells = renderer.cells(image)  # uint8 [rows, columns, 4], ASCII + R + G + B
print(text(cells, ansi=True), end="")
rgb = renderer.raster(image)
```

## 训练

将自行准备的 PNG 或 JPEG 帧放在 `frames/` 中。训练入口使用原工程两阶段的损失函数，改成从普通图片目录采样，保存每阶段最后一步的权重。

```bash
python -m redline.train frames --stage native --steps 360 --output runs/native.pt
python -m redline.train frames --stage dawn --init runs/native.pt --steps 480 --output runs/dawn.pt
redline examples/bridge.png --weights runs/dawn.pt -o custom.png
python -m unittest discover -s tests -v
```

第一阶段交替训练纯白、灰度和 RGB。第二阶段加入亮度预算、局部字形匹配和空间一致性。没有相邻帧损失。训练数据和原片的验证集选点未随仓库分发，示例训练不会精确复现附带模型。发布权重分层存放在 [redline/weights](redline/weights)，保留原始张量精度。只加载可信来源的自定义权重。

## 许可证

版权所有 © 2026 Grafiry。代码、示例和训练权重按 [MIT + No Capture 1.1](LICENSE) 提供，适用第 2 节的排除条款。详见[许可证原文与说明](https://github.com/the-shop/mitnc/tree/v1.1)。

字模来自 DejaVu Sans Mono Bold，遵循[独立的字体许可](redline/LICENSE_DEJAVU)。
