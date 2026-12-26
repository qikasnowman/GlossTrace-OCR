#!/usr/bin/env python3
"""Optional high-throughput offline batch OCR for GlossTrace-V4.1-Champion-0.9B using vLLM.

Note:
  - Official vLLM primarily supports Linux + NVIDIA CUDA GPUs.
  - Windows / macOS / low-VRAM users should use the default `cli.py` (native `transformers`).
  - Uses the EXACT same model weights with zero modifications.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp"}


def main() -> int:
    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        print(
            "[GlossTrace-vLLM] 未检测到 vllm。\n"
            "官方 vLLM 主要支持 Linux + NVIDIA CUDA 环境，请在该环境下按需安装：\n"
            "    pip install -r requirements-vllm.txt\n"
            "Windows / macOS / 普通笔记本用户请继续使用默认 `python cli.py <图片>`（原生 transformers）。",
            file=sys.stderr,
        )
        return 1

    from PIL import Image

    ap = argparse.ArgumentParser(description="GlossTrace-OCR vLLM offline batch inference (Linux + CUDA)")
    ap.add_argument("input_dir", type=pathlib.Path, help="包含古籍书影图片的目录")
    ap.add_argument("--model", required=True, help="本地 GlossTrace-V4.1-Champion-0.9B 模型目录")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("vllm_batch.jsonl"), help="输出 JSONL 路径")
    ap.add_argument("--prompt", default="OCR:", help="推理提示词（默认 OCR:）")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--max-num-batched-tokens", type=int, default=32768)
    ap.add_argument("--max-tokens", type=int, default=2048)
    args = ap.parse_args()

    imgs = sorted(p for p in args.input_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not imgs:
        print(f"[GlossTrace-vLLM] 在 {args.input_dir} 下未找到图片文件。", file=sys.stderr)
        return 1

    t_load = time.perf_counter()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        enable_prefix_caching=False,
    )
    print(f"[GlossTrace-vLLM] 模型加载完成（{time.perf_counter() - t_load:.2f}s），共 {len(imgs)} 张图片。", flush=True)

    prompts = []
    for p in imgs:
        im = Image.open(p).convert("RGB")
        prompts.append({"prompt": args.prompt, "multi_modal_data": {"image": im}})

    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, params)
    dt = time.perf_counter() - t0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as wf:
        for p, out in zip(imgs, outputs):
            txt = out.outputs[0].text.replace("\\n", "").strip()
            rec = {"image": str(p), "text": txt, "finish_reason": out.outputs[0].finish_reason}
            wf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"[GlossTrace-vLLM] 完成 {len(imgs)} 页，总耗时 {dt:.2f}s（{len(imgs)/max(1e-6,dt):.2f} 页/秒）-> {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
