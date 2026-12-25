---
license: apache-2.0
language:
- zh
pipeline_tag: image-to-text
tags:
- ocr
- ancient-chinese
- vertical-text
- classical-chinese
- transformers
---

# GlossTrace-V4.1-Champion-0.9B

**注溯（GlossTrace-V4.1-Champion-0.9B）** 是基于 `PaddleOCR-VL`（Apache-2.0）微调并融合的 **0.96B 单模型古籍竖排 OCR 权重**，面向消费级 4GB–8GB 显存显卡与 Apple Silicon 端侧部署。

## 核心特点

- **参数与体积**：`0.96B` 参数，Standalone BF16 `model.safetensors` 仅 **`1.81 GB`**。
- **极低显存占用**：本地冷启动加载 **`1.70 GB` VRAM**，整页 1M 像素推理峰值 **`~2.04 GB` VRAM**。
- **零自定义代码**：纯原生 HuggingFace `transformers` (`AutoModelForImageTextToText`)，`trust_remote_code=False`，无需安装 PaddlePaddle。
- **跨体裁覆盖**：适配明清刻本、佛经大藏经、医书、诗文注本、书画题跋及手机随手拍暗角/透印退化书影，完整保留 Unicode CJK Ext-A/B 生僻异体字与 `○` 句读符号。

## 使用示例

```python
import torch
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor

from modelscope import snapshot_download
model_id = snapshot_download("snowfallingQWQ/GlossTrace-V4.1-Champion-0.9B")
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device != "cpu" else torch.float32)

processor = AutoProcessor.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype).to(device).eval()

im = ImageOps.exif_transpose(Image.open("page.jpg")).convert("RGB")
msgs = [{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": "OCR:"}]}]
inputs = processor.apply_chat_template(
    msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
    processor_kwargs={"images_kwargs": {"size": {"shortest_edge": 112896, "longest_edge": 1003520}}},
).to(device)

with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=2048, do_sample=False, use_cache=True)
print(processor.decode(out[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True).replace("\\n", "").strip())
```

## 许可与致谢

- 底座模型致谢：`PaddleOCR-VL`（Apache-2.0）。
- 本权重遵循 **Apache License 2.0** 协议开源。
