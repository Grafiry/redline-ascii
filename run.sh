#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
py="${PYTHON:-python3}"
if ! "$py" -c 'import sys; sys.exit(sys.version_info < (3,10))'; then
    echo '请先安装 Python 3.10 或更新版本，或用 PYTHON 指定解释器。' >&2
    exit 1
fi
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    exec "$py" "$root/render_video.py" --help
fi
envdir="$root/.venv"
if [[ -x "$envdir/bin/python" ]]; then py="$envdir/bin/python"; fi
if ! "$py" -c 'import torch, cv2, numpy; assert tuple(map(int,torch.__version__.split(".")[:2])) >= (2,6)' 2>/dev/null ||
    ! "$py" -c 'import shutil; shutil.which("ffmpeg") or __import__("imageio_ffmpeg").get_ffmpeg_exe()' 2>/dev/null; then
    if [[ ! -x "$envdir/bin/python" ]]; then "$py" -m venv "$envdir"; fi
    py="$envdir/bin/python"
    deps=("numpy>=1.24" "opencv-python-headless>=4.8" "torch>=2.6")
    if ! command -v ffmpeg >/dev/null; then deps+=("imageio-ffmpeg>=0.5"); fi
    echo '正在为 REDLINE 准备本地渲染环境…' >&2
    "$py" -m pip install "${deps[@]}"
fi
exec "$py" "$root/render_video.py" "$@"
