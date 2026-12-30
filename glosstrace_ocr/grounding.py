#!/usr/bin/env python3
"""Native <|LOC_k|> 1:1 Grounding LoRA support for GlossTrace-OCR v2.0.

Replaces external YOLO line detectors with native 4-token discrete coordinates
(`<|LOC_x1|><|LOC_y1|><|LOC_x2|><|LOC_y2|>text`) emitted in a single VLM forward pass:
  - 1:1 native line-box <-> text binding (zero post-hoc alignment drift on searchable PDFs)
  - Zero external detection frameworks (no YOLO / OpenCV / mmcv / PaddlePaddle)
  - Optional ~141 MB LoRA adapter: pure `OCR:` mode uses untouched GlossTrace-V4.1 weights (0.00% drift)
"""
from __future__ import annotations

import os
import pathlib
import re
import shutil
import sys
import time
import urllib.request
import zipfile
from typing import Any, Dict, List, Optional, Union

DEFAULT_CACHE_DIR = pathlib.Path.home() / ".cache" / "glosstrace"
DEFAULT_GROUNDING_CACHE_DIR = DEFAULT_CACHE_DIR / "grounding_lora_v2"
DEFAULT_GROUNDING_MODELSCOPE_ID = os.environ.get(
    "GLOSSTRACE_GROUNDING_MODELSCOPE_ID",
    "snowfallingQWQ/GlossTrace-V4.1-Champion-0.9B",
)
DEFAULT_GROUNDING_MODELSCOPE_SUBDIR = "grounding_lora_v2"
DEFAULT_GROUNDING_RELEASE_URL = os.environ.get(
    "GLOSSTRACE_GROUNDING_RELEASE_URL",
    "https://github.com/qikasnowman/GlossTrace-OCR/releases/download/v2.0.0/glosstrace_v2_grounding_lora.zip",
)

LOC_LINE_RE = re.compile(
    r"<\|LOC_(\d+)\|><\|LOC_(\d+)\|><\|LOC_(\d+)\|><\|LOC_(\d+)\|>([^\n]*)"
)


def parse_loc_lines(raw_text: str, width: int, height: int) -> List[Dict[str, Any]]:
    """Parse native `<|LOC_x1|><|LOC_y1|><|LOC_x2|><|LOC_y2|>text` lines into pixel & normalized boxes."""
    if not raw_text or width <= 0 or height <= 0:
        return []
    lines: List[Dict[str, Any]] = []
    for match in LOC_LINE_RE.finditer(raw_text):
        lx1 = max(0, min(1000, int(match.group(1))))
        ly1 = max(0, min(1000, int(match.group(2))))
        lx2 = max(0, min(1000, int(match.group(3))))
        ly2 = max(0, min(1000, int(match.group(4))))
        if lx2 <= lx1 or ly2 <= ly1:
            continue
        text = match.group(5).replace("\\n", "").replace("\r", "").strip()
        if not text:
            continue
        x1 = round(lx1 / 1000.0 * width, 1)
        y1 = round(ly1 / 1000.0 * height, 1)
        x2 = round(lx2 / 1000.0 * width, 1)
        y2 = round(ly2 / 1000.0 * height, 1)
        lines.append({
            "index": len(lines),
            "bbox": [x1, y1, x2, y2],
            "bbox_norm": [
                round(lx1 / 1000.0, 4),
                round(ly1 / 1000.0, 4),
                round(lx2 / 1000.0, 4),
                round(ly2 / 1000.0, 4),
            ],
            "loc": [lx1, ly1, lx2, ly2],
            "text": text,
        })
    return lines


def _is_valid_lora_dir(path: pathlib.Path) -> bool:
    return (
        path.is_dir()
        and (path / "adapter_config.json").is_file()
        and (
            (path / "adapter_model.safetensors").is_file()
            or (path / "adapter_model.bin").is_file()
        )
    )


def _download_with_progress_and_resume(url: str, dst: pathlib.Path, retries: int = 3) -> None:
    """Stream-download a file with HTTP Range resume, retries, and real-time MB/% progress."""
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            existing = dst.stat().st_size if dst.is_file() else 0
            headers = {"User-Agent": "GlossTrace-OCR/2.0"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                if status == 206 and existing > 0:
                    mode = "ab"
                    downloaded = existing
                    content_range = resp.headers.get("Content-Range", "")
                    total = int(content_range.rsplit("/", 1)[-1]) if "/" in content_range and content_range.rsplit("/", 1)[-1].isdigit() else 0
                else:
                    mode = "wb"
                    downloaded = 0
                    clen = resp.headers.get("Content-Length")
                    total = int(clen) if clen and clen.isdigit() else 0

                last_print = 0.0
                with open(dst, mode) as wf:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        wf.write(chunk)
                        downloaded += len(chunk)
                        now = time.time()
                        if now - last_print >= 0.8 or (total > 0 and downloaded >= total):
                            if total > 0:
                                pct = downloaded * 100.0 / total
                                print(
                                    f"\r[GlossTrace] 下载 Grounding LoRA: {downloaded / 1048576:.1f} / {total / 1048576:.1f} MB ({pct:.1f}%)",
                                    end="",
                                    flush=True,
                                )
                            else:
                                print(
                                    f"\r[GlossTrace] 下载 Grounding LoRA: {downloaded / 1048576:.1f} MB",
                                    end="",
                                    flush=True,
                                )
                            last_print = now
                print("", flush=True)
            return
        except Exception as exc:
            last_err = exc
            print("", flush=True)
            if attempt < retries:
                print(f"[GlossTrace] 下载中断（{exc}），2 秒后第 {attempt + 1}/{retries} 次断点续传...", file=sys.stderr, flush=True)
                time.sleep(2.0)
    raise RuntimeError(f"下载失败 ({url})：{last_err}")


def _download_grounding_lora(
    url: str = DEFAULT_GROUNDING_RELEASE_URL,
    cache_dir: pathlib.Path = DEFAULT_GROUNDING_CACHE_DIR,
    hub: str = "auto",
) -> pathlib.Path:
    if _is_valid_lora_dir(cache_dir):
        return cache_dir
    cache_dir.parent.mkdir(parents=True, exist_ok=True)

    # Prefer ModelScope CN mirror when installed and hub allows it
    hub_choice = (hub or os.environ.get("GLOSSTRACE_HUB", "auto")).strip().lower()
    if hub_choice in ("auto", "modelscope", "ms"):
        try:
            from modelscope import snapshot_download
            ms_id = DEFAULT_GROUNDING_MODELSCOPE_ID
            print(f"[GlossTrace] 尝试从魔搭国内高速源拉取 v2.0 Grounding LoRA ({ms_id}/{DEFAULT_GROUNDING_MODELSCOPE_SUBDIR})...", flush=True)
            ms_root = pathlib.Path(
                snapshot_download(ms_id, allow_patterns=[f"{DEFAULT_GROUNDING_MODELSCOPE_SUBDIR}/*"])
            )
            ms_lora = ms_root / DEFAULT_GROUNDING_MODELSCOPE_SUBDIR
            if _is_valid_lora_dir(ms_lora):
                print(f"[GlossTrace] 魔搭 v2.0 Grounding LoRA 已就绪：{ms_lora}", flush=True)
                return ms_lora.resolve()
        except ImportError:
            pass
        except Exception as exc:
            if hub_choice in ("modelscope", "ms"):
                print(f"[GlossTrace] 魔搭拉取 Grounding LoRA 未命中或异常（{exc}），回退至 GitHub Release v2.0.0 ...", file=sys.stderr, flush=True)

    zip_tmp = cache_dir.parent / "glosstrace_v2_grounding_lora.zip.part"
    print(f"[GlossTrace] 本地未找到 v2.0 Grounding LoRA，正在从官方 Release 自动下载（支持进度条与断点续传）...\n  {url}", flush=True)
    _download_with_progress_and_resume(url, zip_tmp, retries=3)
    try:
        extract_tmp = cache_dir.parent / "_grounding_extract_tmp"
        if extract_tmp.exists():
            shutil.rmtree(extract_tmp, ignore_errors=True)
        with zipfile.ZipFile(zip_tmp, "r") as zf:
            zf.extractall(extract_tmp)
        found = None
        if _is_valid_lora_dir(extract_tmp):
            found = extract_tmp
        else:
            for sub in extract_tmp.rglob("adapter_config.json"):
                if _is_valid_lora_dir(sub.parent):
                    found = sub.parent
                    break
        if found is None:
            raise RuntimeError("解压后的压缩包中缺少 adapter_config.json / adapter_model.safetensors")
        if cache_dir.exists():
            shutil.rmtree(cache_dir, ignore_errors=True)
        shutil.move(str(found), str(cache_dir))
        shutil.rmtree(extract_tmp, ignore_errors=True)
        print(f"[GlossTrace] v2.0 Grounding LoRA 已就绪：{cache_dir}", flush=True)
        zip_tmp.unlink(missing_ok=True)
        return cache_dir
    except Exception:
        zip_tmp.unlink(missing_ok=True)
        raise


def resolve_grounding_lora(
    lora_path: Optional[Union[str, pathlib.Path]] = None,
    allow_download: bool = True,
    hub: str = "auto",
) -> pathlib.Path:
    """Resolve local v2.0 Grounding LoRA directory or auto-download (ModelScope CN / GitHub Release v2.0.0)."""
    if lora_path:
        p = pathlib.Path(lora_path).expanduser().resolve()
        if _is_valid_lora_dir(p):
            return p
        raise FileNotFoundError(
            f"找不到有效的 Grounding LoRA 目录（需含 adapter_config.json 与 adapter_model.safetensors）：{p}"
        )

    pkg_root = pathlib.Path(__file__).resolve().parent.parent
    candidates: List[pathlib.Path] = []
    env_p = os.environ.get("GLOSSTRACE_GROUNDING_LORA", "").strip()
    if env_p:
        candidates.append(pathlib.Path(env_p).expanduser())
    candidates.extend([
        pkg_root / "weights" / "lora_v2_1mp_full",
        pkg_root / "models" / "grounding_lora_v2",
        DEFAULT_GROUNDING_CACHE_DIR,
    ])
    for cand in candidates:
        if _is_valid_lora_dir(cand):
            return cand.resolve()

    if allow_download and os.environ.get("GLOSSTRACE_OFFLINE", "").strip().lower() not in ("1", "true", "yes"):
        try:
            return _download_grounding_lora(hub=hub)
        except Exception as exc:
            raise FileNotFoundError(
                f"未找到本地 v2.0 Grounding LoRA，且自动下载失败（{exc}）。"
                "请手动从 Release v2.0.0 下载解压后通过 `--grounding-lora <dir>` 指定。"
            ) from exc

    raise FileNotFoundError(
        "未找到本地 v2.0 Grounding LoRA 权重。请联网自动下载，或通过 `--grounding-lora <dir>` 指定本地目录。"
    )
