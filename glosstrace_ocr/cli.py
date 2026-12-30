#!/usr/bin/env python3
"""GlossTrace-OCR Command Line Interface.

Examples:
  python cli.py --doctor
  python cli.py page.jpg
  python cli.py ./book_scans/ --out book.txt
  python cli.py ./book_scans/ --format jsonl --out book.jsonl --resume
  python cli.py ancient_book.pdf --pages 1-10 --out book.txt
  python cli.py page.jpg --device mps --simplified --format json --bbox
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from contextlib import nullcontext
from typing import List, Tuple

from glosstrace_ocr.jsonl_io import (
    JsonlPageWriter,
    build_page_record,
    file_sha256,
    normalize_grounding_lora_fingerprint,
    normalize_model_fingerprint,
    page_status,
    pil_image_sha256,
    prepare_resume_jsonl,
)

GlossTraceOCR = None
run_environment_doctor = None

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _resolve_engine_cls():
    if GlossTraceOCR is not None:
        return GlossTraceOCR
    from glosstrace_ocr.engine import GlossTraceOCR as engine_cls
    return engine_cls


def _resolve_doctor_fn():
    if run_environment_doctor is not None:
        return run_environment_doctor
    from glosstrace_ocr.engine import run_environment_doctor as doctor_fn
    return doctor_fn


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
    parser.add_argument("--format", dest="fmt", default="txt", choices=["txt", "json", "jsonl"], help="输出格式（txt、json 或 jsonl）")
    parser.add_argument("--resume", action="store_true", help="跳过 JSONL 中已完成的页面（需配合 --format jsonl 与 --out）")
    parser.add_argument("--no-char-details", action="store_true", help="跳过逐字置信度与 Top-3 备选（批量跑更快）")
    parser.add_argument("--bbox", action="store_true", help="启用 v2.0 原生行坐标 1:1 绑定输出（可选 Grounding LoRA，建议配合 --format json 或 jsonl；不开启时与 V4.1 纯文本 0 漂移）")
    parser.add_argument("--grounding-lora", default=None, help="自定义 v2.0 Grounding LoRA 权重目录路径（省略时自动查找本地或缓存）")
    parser.add_argument("--out", "-o", default=None, help="输出文件路径（省略则打印到终端）")
    args = parser.parse_args(argv)

    if args.resume and (args.fmt != "jsonl" or not args.out):
        print("[错误] --resume 需要同时指定 --format jsonl 和 --out", file=sys.stderr)
        return 2

    if args.doctor:
        doctor = _resolve_doctor_fn()
        info = doctor(args.model)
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

    engine_cls = _resolve_engine_cls()
    engine = engine_cls(model_path_or_id=args.model, device=args.device, hub=args.hub)
    engine_model = getattr(engine, "resolved_source", None) or getattr(engine, "model_spec", None)
    model = normalize_model_fingerprint(
        engine_model if engine_model is not None else args.model,
        hub=args.hub,
        resolved_source=getattr(engine, "resolved_source", None),
    )
    params = {
        "simplified": args.simplified,
        "return_char_details": not args.no_char_details,
        "bbox": args.bbox,
    }
    if args.bbox:
        params["grounding_lora"] = normalize_grounding_lora_fingerprint(args.grounding_lora)
    backend = "transformers"
    if args.resume:
        try:
            completed = prepare_resume_jsonl(args.out, backend, model, params)
        except ValueError as exc:
            print(f"[错误] {exc}", file=sys.stderr)
            return 2
    else:
        completed = set()

    streaming = args.fmt == "jsonl"
    results = []
    loaded = False
    errors = skipped = 0
    with (
        JsonlPageWriter(args.out or sys.stdout, append=args.resume)
        if streaming
        else nullcontext()
    ) as writer:
        for idx, (label, item) in enumerate(tasks, 1):
            prefix = f"[{idx}/{len(tasks)}] {label}"
            digest = error = None
            if streaming:
                try:
                    if isinstance(item, pathlib.Path):
                        digest = file_sha256(item)
                    else:
                        digest = pil_image_sha256(item)
                except Exception as exc:  # noqa: BLE001 - isolate page failures
                    error = f"{type(exc).__name__}: {exc}"
                if (label, digest) in completed:
                    skipped += 1
                    continue

            if not error and not loaded:
                print(f"[GlossTrace] 设备：{engine.device_label}，正在加载模型...", file=sys.stderr, flush=True)
                engine.ensure_loaded()
                print(f"[GlossTrace] 模型就绪（{engine.load_sec}s，加载显存 {engine.load_vram_gb} GB）", file=sys.stderr, flush=True)
                if args.bbox:
                    lora_dir = engine.ensure_grounding_loaded(args.grounding_lora)
                    lora_name = getattr(lora_dir, "name", str(lora_dir or "default"))
                    print(f"[GlossTrace] 已挂载 v2.0 原生行坐标 LoRA：{lora_name}（单次前向 1:1 绑定）", file=sys.stderr, flush=True)
                loaded = True

            if not error:
                try:
                    if args.bbox:
                        res = engine.recognize_with_bbox(
                            item,
                            grounding_lora=args.grounding_lora,
                            simplified=args.simplified,
                            return_char_details=not args.no_char_details,
                        )
                    else:
                        res = engine.recognize(
                            item,
                            simplified=args.simplified,
                            return_char_details=not args.no_char_details,
                        )
                except Exception as exc:  # noqa: BLE001 - isolate page failures
                    error = f"{type(exc).__name__}: {exc}"

            if writer:
                fields = {"source": label, "sha256": digest, "backend": backend, "model": model, "params": params}
            if error:
                errors += 1
                print(f"{prefix} [ERROR] {error}", file=sys.stderr, flush=True)
                if writer:
                    writer.write_record(build_page_record(**fields, error=error))
                continue

            st = res["stats"]
            if writer:
                chars = res.get("chars")
                if chars is not None:
                    chars = [dict(c, char=c.get("char", c.get("ch", ""))) for c in chars]
                writer.write_record(
                    build_page_record(
                        **fields,
                        text=res["text"],
                        diplomatic_text=res.get("diplomatic_text"),
                        simplified_text=res.get("simplified_text"),
                        native_lines=res.get("native_lines"),
                        chars=chars,
                        stats=st,
                        lines=res.get("lines"),
                    )
                )
            else:
                res["source"] = label
                results.append(res)
            status = page_status(st, None)
            marker = "" if status == "ok" else f" [{status.upper()}]"
            print(
                f"{prefix} -> {st.get('char_count', len(res['text']))} 字 "
                f"({st.get('elapsed_sec', '-')}s, VRAM {st.get('peak_vram_gb', '-')} GB){marker}",
                file=sys.stderr,
                flush=True,
            )

    if streaming:
        print(f"[GlossTrace] 共 {len(tasks)} 页，跳过 {skipped} 页，失败 {errors} 页", file=sys.stderr)
        return int(errors > 0)
    if not results:
        return 1

    if args.fmt == "json":
        output_str = json.dumps(results[0] if len(tasks) == 1 else results, ensure_ascii=False, indent=2)
    else:
        if len(tasks) == 1:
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
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
