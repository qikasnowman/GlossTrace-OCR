# 注溯 GlossTrace-OCR（0.96B 消费级端侧古籍竖排 OCR）

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-green.svg)]()

**注溯（GlossTrace-OCR）** 是一款面向古籍整理、文献校勘与数字人文研究的**轻量化、纯单模型端侧古籍竖排 OCR 引擎**（参数量 `0.96B`，BF16 权重 `1.81 GB`）：

- **消费级硬件友好**：本地加载仅需 **`1.70 GB` 显存**，整页推理峰值 **`~2.04 GB` VRAM**，4GB/6GB/8GB 笔记本显卡即可流畅运行。
- **跨平台开箱即用**：自动适配 **Windows / Linux（NVIDIA CUDA BF16 / 老卡 FP16 自动回退）**、**macOS Apple Silicon（M1–M4 MPS 加速）** 与 **纯 CPU**；原生 PyTorch + HuggingFace `transformers` 格式，**无需安装飞桨（PaddlePaddle）**。
- **古籍实战鲁棒**：自动处理手机竖拍 EXIF 旋转、16 位博物馆 TIFF、CMYK/透明 PNG、暗角透印与超大密排页 3 条防截断兜底；完整保留生僻 CJK Ext-A/B 异体字与 `○` 版式符号。
- **支持单图 / 整文件夹 / 大体积古籍 PDF**：一行命令批量识别，单次前向自带逐字置信度与 Top-3 备选字。

> **预告**：配套的可视化「古籍乌丝栏与三层版面精校工作台」将于下一版本（`v1.1`）开源合入本仓库。

---

## 快速开始（3 步出字）

### 1. 克隆并安装依赖

- **Windows（推荐 CUDA 显卡，RTX 50 系需 `cu128+`）**：直接双击运行 `scripts/install_windows.bat`，或手动执行：
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  pip install -r requirements.txt
  ```
- **macOS（M1/M2/M3/M4 自动启用 MPS 加速） / Linux**：
  ```bash
  bash scripts/install_mac_linux.sh
  ```

### 2. 一键环境自检

```bash
python cli.py --doctor
```

### 3. 运行识别（首次运行自动从魔搭 / HuggingFace 拉取模型）

```bash
# 识别单张古籍书影
python cli.py page.jpg

# 识别整个文件夹并导出 TXT
python cli.py ./book_scans/ --out result.txt

# 识别大型多页古籍 PDF（指定 1-10 页）
python cli.py ancient_book.pdf --pages 1-10 --out book.txt

# 输出简体阅览版 + 逐字置信度 JSON
python cli.py page.jpg --simplified --format json --out page.json

# 指定本地已下载的模型目录（完全离线运行）
python cli.py page.jpg --model ./models/GlossTrace-V4.1-Champion-0.9B
```

---

## Python 原生调用（无需自定义包装器）

模型完全兼容标准 HuggingFace `transformers`（`trust_remote_code=False`），完整示例见 [examples/transformers_quickstart.py](examples/transformers_quickstart.py)：

```python
from glosstrace_ocr import GlossTraceOCR

ocr = GlossTraceOCR(device="auto")  # 自动选择 CUDA -> Apple MPS -> CPU
res = ocr.recognize("page.jpg")
print(res["text"])
print(res["stats"])
```

---

## 模型下载与国内加速

- **国内推荐（ModelScope 魔搭）**：已安装 `modelscope` 时默认自动走魔搭镜像，也可显式指定 `--hub modelscope`。
- **国际 / 镜像站（HuggingFace）**：支持 `--hub huggingface`，国内可配 `HF_ENDPOINT=https://hf-mirror.com`。
- **模型卡与评测细节**：见 [MODEL_CARD.md](MODEL_CARD.md)。

---

## 致谢与协议

- 本模型基于开源的 **PaddleOCR-VL**（Apache-2.0）进行古籍竖排专项微调与权重融合。
- 本仓库代码与模型权重均采用 **Apache License 2.0** 协议开源。
