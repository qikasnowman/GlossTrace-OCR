#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo "  注溯 GlossTrace-OCR · macOS / Linux 一键环境安装脚本"
echo "============================================================"

if [ ! -d ".venv" ]; then
  echo "[1/3] 正在创建 Python 虚拟环境 .venv ..."
  python3 -m venv .venv
fi

echo "[2/3] 正在根据本机平台安装 PyTorch 与核心依赖..."
.venv/bin/python -m pip install --upgrade pip

OS_NAME="$(uname -s)"
if [ "$OS_NAME" = "Linux" ] && command -v nvidia-smi >/dev/null 2>&1; then
  echo "  -> 检测到 Linux + NVIDIA GPU，安装 CUDA 12.8 版 PyTorch（兼容 RTX 20/30/40/50 及 A100/H100）..."
  .venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
else
  echo "  -> 检测到 ${OS_NAME}（macOS Apple Silicon MPS 或 CPU 环境），安装官方 PyTorch..."
  .venv/bin/python -m pip install torch torchvision
fi

.venv/bin/python -m pip install -r requirements.txt

echo "[3/3] 安装完成！正在运行跨平台环境自检："
.venv/bin/python cli.py --doctor
