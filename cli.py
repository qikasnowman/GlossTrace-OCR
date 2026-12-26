#!/usr/bin/env python3
"""GlossTrace-OCR Command Line Interface.

Examples:
  python cli.py --doctor
  python cli.py page.jpg
  python cli.py ./book_scans/ --out book.txt
  python cli.py ancient_book.pdf --pages 1-10 --out book.txt
  python cli.py page.jpg --device mps --simplified --format json
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import List, Tuple

from glosstrace_ocr.engine import GlossTraceOCR, run_environment_doctor

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _parse_page_range(spec: str, total: int) -> List[int]:
    """Parse 1-based page specs like '1-5', '1,3,7-9', or 'all' into sorted 0-based indices."""
    if not spec or spec.strip().lower() == "all":
        return list(range(total))
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a_s, b_s = part.split("-", 1)
            a = max(1, int(a_s))
            b = min(total, int(b_s))
            for p in range(a, b + 1):
                out.add(p - 1)
        else:
            p = int(part)
            if 1 <= p <= total:
                out.add(p - 1)
    return sorted(out)


class _NoPagesSelected(ValueError):
    """The requested page range contains no pages in this PDF."""


def _iter_pdf_pages(pdf_path: pathlib.Path, pages_spec: str, dpi: int = 180) -> List[Tuple[str, object]]:
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise RuntimeError(
            "识别 PDF 需要安装可选依赖 pypdfium2（Apache-2.0）：`pip install pypdfium2`"
        ) from exc

    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        total = len(doc)
        indices = _parse_page_range(pages_spec, total)
        if not indices:
            raise _NoPagesSelected(f"--pages {pages_spec!r} 未选中任何页面（共 {total} 页）")
        rendered = []
        for idx in indices:
            page = doc[idx]
            try:
                pw, ph = page.get_size()
                scale = min(dpi / 72.0, 2200.0 / max(1.0, float(max(pw, ph))))
                bmp = page.render(scale=max(1.0, scale))
                try:
                    im = bmp.to_pil().convert("RGB")
                finally:
                    bmp.close()
            finally:
                page.close()
            rendered.append((f"{pdf_path.name}#p{idx + 1}", im))
        return rendered
    finally:
        doc.close()


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="glosstrace-ocr",
        description="注溯 GlossTrace-OCR · 消费级端侧竖排古籍识别命令行工具（Win/Mac/Linux）",
    )
    parser.add_argument("input", nargs="?", help="单张书影路径、图片文件夹路径，或古籍 PDF 路径")
    parser.add_argument("--doctor", action="store_true", help="运行跨平台环境与硬件加速自检")
    parser.add_argument("--model", default=None, help="本地模型目录或 HuggingFace/ModelScope 仓库 ID")
    parser.add_argument("--hub", default="auto", choices=["auto", "github", "modelscope", "huggingface"], help="模型自动下载源（auto：已装 modelscope 时优先魔搭国内满速，否则自动回退 GitHub Release v1.0.0）")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"], help="推理设备（默认自动适配）")
    parser.add_argument("--pages", default="all", help="PDF 页码范围（1-based，例如 1-10 或 1,3,5）")
    parser.add_argument("--simplified", action="store_true", help="输出 OpenCC 简体阅览文本")
    parser.add_argument("--format", dest="fmt", default="txt", choices=["txt", "json"], help="输出格式（txt 或 json）")
    parser.add_argument("--no-char-details", action="store_true", help="跳过逐字置信度与 Top-3 备选（批量跑更快）")
    parser.add_argument("--out", "-o", default=None, help="输出文件路径（省略则打印到终端）")
    args = parser.parse_args(argv)

    if args.doctor:
        info = run_environment_doctor(args.model)
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0

    if not args.input:
        parser.print_help()
        return 1

    inp = pathlib.Path(args.input)
    if not inp.exists():
        print(f"[错误] 找不到输入路径：{inp}", file=sys.stderr)
        return 2

    tasks: List[Tuple[str, object]] = []
    if inp.is_dir():
        files = sorted(p for p in inp.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
        if not files:
            print(f"[错误] 目录中未找到支持的图片文件：{inp}", file=sys.stderr)
            return 2
        tasks = [(p.name, p) for p in files]
    elif inp.suffix.lower() == ".pdf":
        try:
            tasks = _iter_pdf_pages(inp, args.pages)
        except _NoPagesSelected as exc:
            print(f"[错误] {exc}", file=sys.stderr)
            return 2
    else:
        tasks = [(inp.name, inp)]

    engine = GlossTraceOCR(model_path_or_id=args.model, device=args.device, hub=args.hub)
    print(f"[GlossTrace] 设备：{engine.device_label}，正在加载模型...", file=sys.stderr, flush=True)
    engine.ensure_loaded()
    print(f"[GlossTrace] 模型就绪（{engine.load_sec}s，加载显存 {engine.load_vram_gb} GB）", file=sys.stderr, flush=True)

    results = []
    for idx, (label, item) in enumerate(tasks, 1):
        res = engine.recognize(
            item,
            simplified=args.simplified,
            return_char_details=not args.no_char_details,
        )
        res["source"] = label
        results.append(res)
        st = res["stats"]
        print(
            f"[{idx}/{len(tasks)}] {label} -> {st['char_count']} 字 ({st['elapsed_sec']}s, VRAM {st['peak_vram_gb']} GB)",
            file=sys.stderr,
            flush=True,
        )

    if args.fmt == "json":
        output_str = json.dumps(results[0] if len(results) == 1 else results, ensure_ascii=False, indent=2)
    else:
        if len(results) == 1:
            output_str = results[0]["text"]
        else:
            output_str = "\n\n".join(f"=== {r['source']} ===\n{r['text']}" for r in results)

    if args.out:
        out_p = pathlib.Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(output_str, encoding="utf-8")
        print(f"[GlossTrace] 已写入：{out_p}", file=sys.stderr)
    else:
        print(output_str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
