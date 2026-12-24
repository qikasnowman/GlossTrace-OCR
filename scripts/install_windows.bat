@echo off
chcp 65001 >nul
echo ============================================================
echo   注溯 GlossTrace-OCR · Windows 一键环境安装脚本
echo ============================================================
echo.
if not exist ".venv\Scripts\python.exe" (
  echo [1/3] 正在创建 Python 虚拟环境 .venv ...
  python -m venv .venv
)
echo [2/3] 正在安装 CUDA 12.8 版 PyTorch（兼容 RTX 20/30/40/50 全系；无 N 卡可改用普通 pip install torch）...
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
echo [3/3] 正在安装 GlossTrace-OCR 核心依赖（含国内魔搭下载源与 PDF 支持）...
.venv\Scripts\python.exe -m pip install -r requirements.txt
echo.
echo 安装完成！正在运行环境自检：
.venv\Scripts\python.exe cli.py --doctor
pause
