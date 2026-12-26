#!/usr/bin/env bash
set -euo pipefail

echo "============================================================"
echo "  注溯 GlossTrace-OCR · macOS / Linux 一键环境安装脚本"
echo "============================================================"

python_is_supported() {
  "$1" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1
}

if [ -x ".venv/bin/python" ]; then
  if ! python_is_supported ".venv/bin/python"; then
    echo "[错误] 现有 .venv 的 Python 版本低于 3.10，请移走/删除旧 .venv 后重试。" >&2
    exit 1
  fi
  echo "[1/3] 检测到可用 Python 虚拟环境 .venv，复用..."
else
  if [ -e ".venv" ]; then
    echo "[错误] 现有 .venv 缺少可用的 bin/python，请移走/删除后重试。" >&2
    exit 1
  fi

  PYTHON_BIN="${PYTHON_BIN:-}"
  if [ -n "$PYTHON_BIN" ]; then
    if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
      echo "[错误] PYTHON_BIN 指定的 Python 不存在或不可执行：$PYTHON_BIN" >&2
      exit 1
    fi
    if ! python_is_supported "$PYTHON_BIN"; then
      echo "[错误] PYTHON_BIN 指定的 Python 版本低于 3.10：$PYTHON_BIN" >&2
      exit 1
    fi
  else
    for candidate in python3.13 python3.12 python3.11 python3.10 python3; do
      if command -v "$candidate" >/dev/null 2>&1 && python_is_supported "$candidate"; then
        PYTHON_BIN="$candidate"
        break
      fi
    done
  fi

  if [ -z "$PYTHON_BIN" ]; then
    echo "[错误] 未找到 Python >= 3.10。macOS 自带的 Python 3.9.6 不受支持。" >&2
    echo "       请使用 Homebrew 安装 Python 3.12：brew install python@3.12" >&2
    echo "       或安装 uv（brew install uv）后执行：uv python install 3.12" >&2
    echo "       也可通过 PYTHON_BIN=/path/to/python3.12 指定解释器。" >&2
    exit 1
  fi

  echo "[1/3] 正在使用 $PYTHON_BIN 创建 Python 虚拟环境 .venv ..."
  "$PYTHON_BIN" -m venv .venv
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
