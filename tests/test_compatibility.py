#!/usr/bin/env python3
"""Compatibility, Stability & Cross-Platform Adaptability Test Suite for GlossTrace-OCR."""
from __future__ import annotations

import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from glosstrace_ocr.engine import (
    GlossTraceOCR,
    _get_peak_vram_gb,
    detect_best_device,
    normalize_ancient_image,
    run_environment_doctor,
)


def test_device_adaptation_matrix():
    """Simulate RTX 50/40/30 (BF16), older RTX 2060/T4 (FP16), macOS Apple Silicon (MPS), and CPU."""
    # 1. Older CUDA GPU without BF16 support (RTX 2060 / GTX 1660 / T4)
    with mock.patch.object(torch.cuda, "is_available", return_value=True), \
         mock.patch.object(torch.cuda, "is_bf16_supported", return_value=False), \
         mock.patch.object(torch.cuda, "get_device_name", return_value="NVIDIA GeForce RTX 2060"):
        dev, dt, lbl = detect_best_device("auto")
        assert (dev, dt) == ("cuda", torch.float16), f"Expected CUDA FP16 fallback, got {(dev, dt)}"
        assert "FP16" in lbl

    # 2. Modern CUDA GPU with BF16 (RTX 30/40/50)
    with mock.patch.object(torch.cuda, "is_available", return_value=True), \
         mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True), \
         mock.patch.object(torch.cuda, "get_device_name", return_value="NVIDIA GeForce RTX 4060"):
        dev, dt, lbl = detect_best_device("auto")
        assert (dev, dt) == ("cuda", torch.bfloat16), f"Expected CUDA BF16, got {(dev, dt)}"
        assert "BF16" in lbl

    # 3. macOS Apple Silicon (M1-M4 MPS)
    fake_mps = mock.MagicMock()
    fake_mps.is_available.return_value = True
    with mock.patch.object(torch.cuda, "is_available", return_value=False), \
         mock.patch.object(torch.backends, "mps", fake_mps, create=True):
        dev, dt, lbl = detect_best_device("auto")
        assert (dev, dt) == ("mps", torch.float16), f"Expected MPS FP16, got {(dev, dt)}"
        assert "Apple Silicon" in lbl

    # 4. CPU-only machine
    fake_mps_off = mock.MagicMock()
    fake_mps_off.is_available.return_value = False
    with mock.patch.object(torch.cuda, "is_available", return_value=False), \
         mock.patch.object(torch.backends, "mps", fake_mps_off, create=True):
        dev, dt, lbl = detect_best_device("auto")
        assert (dev, dt) == ("cpu", torch.float32), f"Expected CPU FP32, got {(dev, dt)}"
    print("[PASS] Device & precision adaptation matrix (BF16 / old-CUDA FP16 / Mac MPS / CPU)")


def test_ancient_image_format_torture():
    """Verify EXIF portrait, 16-bit TIFF, CMYK, RGBA, 1-bit B/W, grayscale L, and corrupt bytes."""
    base = Image.new("RGB", (120, 80), (220, 210, 190))

    # EXIF orientation=6 (90 deg CW portrait) -> size must transpose (120, 80) -> (80, 120)
    exif = Image.Exif()
    exif[274] = 6
    buf = io.BytesIO()
    base.save(buf, format="JPEG", exif=exif.tobytes())
    im_exif = normalize_ancient_image(buf.getvalue())
    assert im_exif.size == (80, 120) and im_exif.mode == "RGB", f"EXIF failed: {im_exif.size}"

    # 16-bit grayscale TIFF (museum scanner) -> must NOT clip to solid white!
    arr16 = np.linspace(0, 65535, 64 * 64, dtype=np.uint16).reshape(64, 64)
    im16 = Image.fromarray(arr16)
    buf16 = io.BytesIO()
    im16.save(buf16, format="TIFF")
    im16_rgb = normalize_ancient_image(buf16.getvalue())
    arr_out = np.asarray(im16_rgb)
    assert im16_rgb.mode == "RGB" and int(arr_out.min()) < 10 and int(arr_out.max()) > 245, "16-bit TIFF clipped!"

    # RGBA transparent PNG -> composited onto white, not black
    im_rgba = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    im_rgba_rgb = normalize_ancient_image(im_rgba)
    assert im_rgba_rgb.getpixel((0, 0)) == (255, 255, 255), "RGBA alpha composited wrong!"

    # CMYK, L, 1-bit
    for mode in ("CMYK", "L", "1"):
        conv = normalize_ancient_image(base.convert(mode))
        assert conv.mode == "RGB"

    # Corrupt bytes -> clean Chinese ValueError
    try:
        normalize_ancient_image(b"not an image at all")
        raise AssertionError("Corrupt bytes should raise ValueError")
    except ValueError as e:
        assert "无法解析" in str(e)
    print("[PASS] Ancient-book image torture (EXIF / 16-bit TIFF / RGBA / CMYK / 1-bit / corrupt)")


class TestMPSMemoryStats(unittest.TestCase):
    """Offline MPS memory-stat tests: no real model, GPU, or network access."""

    def _recognize_peak_vram(self, fake_mps):
        ocr = GlossTraceOCR(device="cpu")
        ocr.device_str = "mps"
        ocr.model = mock.Mock()
        inference = {
            "text": "寒",
            "chars": [{"ch": "寒", "conf": 0.9, "alts": []}],
            "eos": True,
            "native_lines": [],
        }
        with mock.patch.object(torch, "mps", fake_mps, create=True), \
             mock.patch.object(ocr, "_infer_one", return_value=inference):
            return ocr.recognize(Image.new("RGB", (8, 8)))["stats"]["peak_vram_gb"]

    def test_mps_prefers_driver_allocated_memory(self):
        fake_mps = mock.Mock()
        fake_mps.driver_allocated_memory.return_value = 2 * 1024**3
        fake_mps.current_allocated_memory.return_value = 1024**3
        self.assertEqual(self._recognize_peak_vram(fake_mps), 2.0)
        fake_mps.current_allocated_memory.assert_not_called()

    def test_mps_falls_back_when_driver_api_missing(self):
        fake_mps = mock.Mock(spec=["current_allocated_memory"])
        fake_mps.current_allocated_memory.return_value = 1536 * 1024**2
        self.assertEqual(self._recognize_peak_vram(fake_mps), 1.5)

    def test_mps_falls_back_when_driver_api_raises(self):
        fake_mps = mock.Mock()
        fake_mps.driver_allocated_memory.side_effect = RuntimeError("old PyTorch")
        fake_mps.current_allocated_memory.return_value = 1536 * 1024**2
        self.assertEqual(self._recognize_peak_vram(fake_mps), 1.5)

    def test_mps_handles_missing_memory_api(self):
        self.assertEqual(self._recognize_peak_vram(mock.Mock(spec=[])), 0.0)

    def test_mps_handles_broken_memory_api(self):
        fake_mps = mock.Mock()
        fake_mps.driver_allocated_memory.side_effect = RuntimeError("unsupported")
        fake_mps.current_allocated_memory.side_effect = RuntimeError("unsupported")
        self.assertEqual(self._recognize_peak_vram(fake_mps), 0.0)

    def test_cpu_and_cuda_paths_unchanged(self):
        fake_mps = mock.Mock()
        with mock.patch.object(torch, "mps", fake_mps, create=True), \
             mock.patch.object(torch.cuda, "max_memory_allocated", return_value=3 * 1024**3) as cuda_memory:
            self.assertEqual(_get_peak_vram_gb("cpu"), 0.0)
            cuda_memory.assert_not_called()
            self.assertEqual(_get_peak_vram_gb("cuda"), 3.0)
            cuda_memory.assert_called_once_with()
        fake_mps.driver_allocated_memory.assert_not_called()
        fake_mps.current_allocated_memory.assert_not_called()


def test_real_inference_and_cli():
    """Run real local GPU inference + CLI --doctor + CLI single image + CLI PDF."""
    doc = run_environment_doctor()
    if not doc["model_found_locally"]:
        raise unittest.SkipTest(
            "Local model weights not downloaded yet; skipping real-model E2E check "
            "(run `python cli.py page.jpg` first or set GLOSSTRACE_MODEL_DIR)."
        )
    print(f"[PASS] Doctor check: {doc['os']} | {doc['device_label']} | model_local=True")

    # Optional real-image / real-PDF E2E checks via env vars (keeps repo 100% machine-independent)
    sample_env = os.environ.get("GLOSSTRACE_TEST_IMAGE")
    if sample_env and pathlib.Path(sample_env).is_file():
        sample_img = pathlib.Path(sample_env)
        # Test Python API on GPU
        ocr = GlossTraceOCR(device="auto")
        res = ocr.recognize(sample_img, simplified=True)
        assert res["stats"]["char_count"] >= 100 and res["stats"]["eos"] is True
        assert res["stats"]["peak_vram_gb"] <= 2.6
        print(
            f"[PASS] Python API real GPU OCR: {res['stats']['char_count']} chars | "
            f"{res['stats']['elapsed_sec']}s | VRAM {res['stats']['peak_vram_gb']} GB | {res['stats']['device']}"
        )

        # Test CLI single image JSON output
        with tempfile.TemporaryDirectory() as td:
            out_json = pathlib.Path(td) / "out.json"
            subprocess.run(
                [sys.executable, str(ROOT / "cli.py"), str(sample_img), "--format", "json", "--out", str(out_json)],
                capture_output=True, text=True, encoding="utf-8", check=True,
            )
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            assert parsed["stats"]["char_count"] == res["stats"]["char_count"]
            print(f"[PASS] CLI single-image JSON export ({parsed['stats']['char_count']} chars)")

    pdf_env = os.environ.get("GLOSSTRACE_TEST_PDF")
    if pdf_env and pathlib.Path(pdf_env).is_file():
        pdf_path = pathlib.Path(pdf_env)
        with tempfile.TemporaryDirectory() as td:
            out_txt = pathlib.Path(td) / "book_2p.txt"
            subprocess.run(
                [sys.executable, str(ROOT / "cli.py"), str(pdf_path), "--pages", "1-2", "--no-char-details", "--out", str(out_txt)],
                capture_output=True, text=True, encoding="utf-8", check=True,
            )
            txt = out_txt.read_text(encoding="utf-8")
            assert f"=== {pdf_path.name}#p1 ===" in txt and f"=== {pdf_path.name}#p2 ===" in txt
            print(f"[PASS] CLI multi-page PDF batch (--pages 1-2, {len(txt)} chars exported)")


def load_tests(loader, tests, pattern):
    """Keep unittest discovery offline; real-model E2E remains explicit in __main__."""
    suite = unittest.TestSuite()
    for test in (test_device_adaptation_matrix, test_ancient_image_format_torture):
        suite.addTest(unittest.FunctionTestCase(test))
    suite.addTests(loader.loadTestsFromTestCase(TestMPSMemoryStats))
    return suite


if __name__ == "__main__":
    test_device_adaptation_matrix()
    test_ancient_image_format_torture()
    test_real_inference_and_cli()
    print("\nALL COMPATIBILITY & STABILITY TESTS PASSED!")
