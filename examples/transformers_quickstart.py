#!/usr/bin/env python3
"""Minimal 15-line pure HuggingFace transformers quickstart (zero custom wrapper required).
Works on Windows/Linux NVIDIA GPU (BF16/FP16), macOS Apple Silicon (MPS), and CPU.
"""
import sys
import torch
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor

# Pass local model directory (downloaded automatically by cli.py into ~/.cache/glosstrace/GlossTrace-V4.1-Champion-0.9B)
import pathlib
DEFAULT_MODEL = str(pathlib.Path.home() / ".cache" / "glosstrace" / "GlossTrace-V4.1-Champion-0.9B")
MODEL_ID = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_MODEL
IMAGE_PATH = sys.argv[1] if len(sys.argv) > 1 else "sample.jpg"

if torch.cuda.is_available():
    device = "cuda"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    device, dtype = "mps", torch.float16
else:
    device, dtype = "cpu", torch.float32

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=dtype).to(device).eval()

image = ImageOps.exif_transpose(Image.open(IMAGE_PATH)).convert("RGB")
messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": "OCR:"}]}]
inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    processor_kwargs={"images_kwargs": {"size": {"shortest_edge": 112896, "longest_edge": 1003520}}},
).to(device)

with torch.inference_mode():
    output_ids = model.generate(**inputs, max_new_tokens=2048, do_sample=False, use_cache=True)

text = processor.decode(output_ids[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
print(text.replace("\\n", "").strip())
