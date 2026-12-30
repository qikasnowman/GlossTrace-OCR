from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples import vllm_batch
from examples.vllm_batch import load_and_normalize_page, run_vllm_batch
from glosstrace_ocr import cli
from glosstrace_ocr.image_io import normalize_ancient_image
from glosstrace_ocr.jsonl_io import (
    build_page_record,
    normalize_grounding_lora_fingerprint,
    normalize_model_fingerprint,
    pil_image_sha256,
    prepare_resume_jsonl,
)


class Reader:
    device_label = "cpu"
    device_str = "cpu"
    load_sec = load_vram_gb = 0

    def __init__(self, model_path_or_id: str | None, device: str, hub: str):
        self.model_spec = model_path_or_id
        self.resolved_source = None
        self.hub = hub
        self.calls = []
        self.grounding_calls = []
        self.loaded = False
        self.grounding_loaded = False
        self.grounding_lora_used = None
        self.degraded = False
        self.bbox_fail_names: set[str] = set()

    def ensure_loaded(self) -> None:
        self.loaded = True

    def ensure_grounding_loaded(self, grounding_lora: str | None = None) -> Path:
        self.grounding_loaded = True
        self.grounding_lora_used = grounding_lora
        return Path(grounding_lora) if grounding_lora else Path("lora_v2_1mp_full")

    def recognize(
        self, path: Path, simplified: bool, return_char_details: bool
    ) -> dict:
        self.calls.append(path.name)
        value = normalize_ancient_image(path).getpixel((0, 0))[0]
        diplomatic = f"頁{value}"
        text = diplomatic.replace("頁", "页") if simplified else diplomatic
        result = {
            "text": text,
            "diplomatic_text": diplomatic,
            "stats": {
                "eos": not self.degraded or value != 1,
                "rescued_non_eos": self.degraded,
            },
        }
        if simplified:
            result["simplified_text"] = text
        if return_char_details:
            result["chars"] = [
                {"ch": c} for c in ("錯" if self.degraded else diplomatic)
            ]
        return result

    def recognize_with_bbox(
        self, path: Path, grounding_lora: str | None = None, simplified: bool = False, return_char_details: bool = True
    ) -> dict:
        self.grounding_calls.append(path.name)
        if path.name in self.bbox_fail_names:
            raise RuntimeError(f"bbox failed on {path.name}")
        value = normalize_ancient_image(path).getpixel((0, 0))[0]
        diplomatic = f"頁{value}"
        text = diplomatic.replace("頁", "页") if simplified else diplomatic
        lora_name = Path(grounding_lora).name if grounding_lora else "lora_v2_1mp_full"
        result = {
            "text": text,
            "diplomatic_text": diplomatic,
            "native_lines": [text],
            "lines": [
                {
                    "index": 0,
                    "bbox": [0, 0, 4, 6],
                    "bbox_norm": [0.0, 0.0, 1.0, 1.0],
                    "loc": [0, 0, 1000, 1000],
                    "text": text,
                }
            ],
            "stats": {
                "char_count": len(diplomatic),
                "line_count": 1,
                "eos": True,
                "rescued_non_eos": False,
                "grounding_lora": lora_name,
            },
        }
        if simplified:
            result["simplified_text"] = text
        return result


class TestBatch(TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "out" / "book.jsonl"
        self.paths = [self.root / name for name in ("1.png", "2.jpg", "3.png")]
        for path in self.paths:
            self.save(path)
        self.addCleanup(setattr, cli, "GlossTraceOCR", cli.GlossTraceOCR)
        cli.GlossTraceOCR = self.new_reader
        self.degraded = False
        self.bbox_fail_names: set[str] = set()

    def new_reader(self, **kwargs: str) -> Reader:
        self.reader = Reader(**kwargs)
        self.reader.degraded = self.degraded
        self.reader.bbox_fail_names = set(self.bbox_fail_names)
        return self.reader

    def save(self, path: Path) -> None:
        Image.new("RGB", (4, 6), (int(path.stem),) * 3).save(path)

    def read(self) -> list[dict]:
        return [json.loads(line) for line in self.out.read_bytes().splitlines()]

    def batch(self, *flags: str) -> int:
        return cli.main(
            [str(self.root), "--format", "jsonl", "--out", str(self.out), *flags]
        )

    def test_error_then_repair(self) -> None:
        self.paths[1].write_bytes(b"broken")
        self.assertEqual(self.batch(), 1)
        rows = self.read()
        self.assertEqual([r["status"] for r in rows], ["ok", "error", "ok"])
        self.assertTrue(rows[1]["error"].startswith("ValueError:"))
        self.assertTrue(rows[0]["chars_aligned"])
        self.save(self.paths[1])
        self.assertEqual(self.batch("--resume"), 0)
        self.assertEqual(self.reader.calls, ["2.jpg"])
        self.assertEqual(
            sorted(r["source"] for r in self.read()), ["1.png", "2.jpg", "3.png"]
        )
        self.assertTrue(all(r["status"] == "ok" for r in self.read()))

    def test_non_resume_overwrites_instead_of_appending(self) -> None:
        self.assertEqual(self.batch(), 0)
        self.assertEqual(len(self.read()), 3)
        self.assertEqual(self.batch(), 0)
        self.assertEqual(len(self.read()), 3)

        # Residual truncated half-line from a prior crash is cleanly overwritten
        self.out.write_bytes(self.out.read_bytes() + b'{"text":"\xe9')
        self.assertEqual(self.batch(), 0)
        rows = self.read()
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r["status"] == "ok" for r in rows))

        # Same overwrite guarantee for vLLM batch writer
        def generate(prompts: list) -> list:
            result = SimpleNamespace(text="甲", finish_reason="stop")
            return [SimpleNamespace(outputs=[result]) for _ in prompts]

        args = (self.paths, generate, self.out, "m", "OCR:", 100, 2)
        self.assertEqual(run_vllm_batch(*args, False, self.root), 0)
        self.assertEqual(len(self.read()), 3)
        self.out.write_bytes(self.out.read_bytes() + b'{"partial":')
        self.assertEqual(run_vllm_batch(*args, False, self.root), 0)
        self.assertEqual(len(self.read()), 3)

    def test_simplified_chars_aligned_and_dual_text(self) -> None:
        self.assertEqual(self.batch("--simplified"), 0)
        rows = self.read()
        self.assertEqual(len(rows), 3)
        for idx, row in enumerate(rows, 1):
            self.assertEqual(row["text"], f"页{idx}")
            self.assertEqual(row["diplomatic_text"], f"頁{idx}")
            self.assertEqual(row["simplified_text"], f"页{idx}")
            self.assertTrue(row["chars_aligned"])

        direct = build_page_record(
            source="1.png",
            sha256="abc",
            backend="transformers",
            model="m",
            params={"simplified": True},
            text="页1",
            diplomatic_text="頁1",
            simplified_text="页1",
            chars=[{"ch": "頁"}, {"ch": "1"}],
        )
        self.assertTrue(direct["chars_aligned"])
        self.assertEqual(direct["diplomatic_text"], "頁1")
        self.assertEqual(direct["simplified_text"], "页1")

    def test_model_fingerprint_normalization(self) -> None:
        model_dir = self.root / "local_model"
        model_dir.mkdir()
        orig_cwd = Path.cwd()
        try:
            os.chdir(self.root.parent)
            rel_model = os.path.relpath(model_dir, Path.cwd())
            abs_model = str(model_dir.resolve())
            self.assertEqual(
                normalize_model_fingerprint(rel_model),
                normalize_model_fingerprint(abs_model),
            )
            self.assertNotEqual(
                normalize_model_fingerprint(None, hub="modelscope"),
                normalize_model_fingerprint(None, hub="huggingface"),
            )
            with mock.patch.dict(os.environ, {"GLOSSTRACE_MODEL_ID": "org/model-a"}, clear=False):
                fp_a = normalize_model_fingerprint(None, hub="auto")
            with mock.patch.dict(os.environ, {"GLOSSTRACE_MODEL_ID": "org/model-b"}, clear=False):
                fp_b = normalize_model_fingerprint(None, hub="auto")
            self.assertNotEqual(fp_a, fp_b)

            with mock.patch.dict(os.environ, {"GLOSSTRACE_MODEL_DIR": abs_model}, clear=False):
                fp_env = normalize_model_fingerprint(None, hub="auto")
            self.assertEqual(fp_env, abs_model)

            # CLI resume matches across relative and absolute local model paths
            self.assertEqual(self.batch("--model", rel_model), 0)
            self.assertEqual(len(self.reader.calls), 3)
            self.assertEqual(self.batch("--resume", "--model", abs_model), 0)
            self.assertEqual(self.reader.calls, [])

            # vLLM resume matches across relative and absolute local model paths
            calls = 0

            def generate(prompts: list) -> list:
                nonlocal calls
                calls += len(prompts)
                result = SimpleNamespace(text="甲", finish_reason="stop")
                return [SimpleNamespace(outputs=[result]) for _ in prompts]

            vllm_out = self.root / "out" / "vllm.jsonl"
            self.assertEqual(
                run_vllm_batch(self.paths, generate, vllm_out, rel_model, "OCR:", 64, 2, False, self.root),
                0,
            )
            self.assertEqual(calls, 3)
            calls = 0
            self.assertEqual(
                run_vllm_batch(self.paths, generate, vllm_out, abs_model, "OCR:", 64, 2, True, self.root),
                0,
            )
            self.assertEqual(calls, 0)
        finally:
            os.chdir(orig_cwd)

    def test_interrupted_and_complete(self) -> None:
        first = self.paths[0]
        self.out.parent.mkdir()
        record = {
            "schema": "glosstrace.page/1",
            "source": first.name,
            "sha256": hashlib.sha256(first.read_bytes()).hexdigest(),
            "backend": "transformers",
            "model": normalize_model_fingerprint(None, hub="auto"),
            "params": {"simplified": False, "return_char_details": True, "bbox": False},
            "text": "頁1",
            "native_lines": [],
            "status": "ok",
            "error": None,
            "stats": {"eos": True, "rescued_non_eos": False},
        }
        self.out.write_bytes(json.dumps(record).encode() + b'\n{"text":"\xe9')
        self.assertEqual(self.batch("--resume"), 0)
        self.assertEqual(self.reader.calls, ["2.jpg", "3.png"])
        self.assertEqual([r["source"] for r in self.read()], [p.name for p in self.paths])
        before = self.out.read_bytes()
        self.assertEqual(self.batch("--resume"), 0)
        self.assertFalse(self.reader.loaded)
        self.assertEqual(self.reader.calls, [])
        self.assertEqual(self.out.read_bytes(), before)
        self.out.write_bytes(before.rstrip())
        self.save(self.root / "4.png")
        self.assertEqual(self.batch("--resume"), 0)
        self.assertEqual(len(self.read()), 4)

    def test_middle_corruption_and_non_dict_and_permissions(self) -> None:
        self.out.parent.mkdir()
        data = b"{}\n{\n{}\n"
        self.out.write_bytes(data)
        with self.assertRaisesRegex(ValueError, "第 2 行"):
            prepare_resume_jsonl(self.out, "transformers", "default:auto", {})
        self.assertEqual(self.out.read_bytes(), data)

        # CLI catches ValueError and exits with code 2
        err = io.StringIO()
        with redirect_stderr(err):
            code = self.batch("--resume")
        self.assertEqual(code, 2)
        self.assertIn("[错误]", err.getvalue())

        # Non-dict JSON in middle raises ValueError
        for bad_line in (b"null\n", b"123\n", b"[]\n"):
            self.out.write_bytes(b"{}\n" + bad_line + b"{}\n")
            with self.assertRaisesRegex(ValueError, "第 2 行"):
                prepare_resume_jsonl(self.out, "transformers", "default:auto", {})

        # Corrupt trailing line WITH newline raises ValueError (not silently dropped)
        for bad_tail in (b"{}\n{corrupt}\n", b"{}\nnull\n"):
            self.out.write_bytes(bad_tail)
            with self.assertRaisesRegex(ValueError, "第 2 行"):
                prepare_resume_jsonl(self.out, "transformers", "default:auto", {})

        # Non-dict truncated trailing line WITHOUT newline is discarded & permissions preserved
        self.out.write_bytes(b"{}\n123")
        os.chmod(self.out, 0o644)
        prepare_resume_jsonl(self.out, "transformers", "default:auto", {})
        self.assertEqual(self.out.read_bytes(), b"{}\n")
        if os.name != "nt":
            self.assertEqual(stat.S_IMODE(self.out.stat().st_mode), 0o644)

    def test_fingerprints(self) -> None:
        self.assertEqual(self.batch(), 0)
        for flags in (["--simplified"], ["--simplified", "--model", "another"]):
            self.assertEqual(self.batch("--resume", *flags), 0)
            self.assertEqual(len(self.reader.calls), 3)
        Image.new("RGB", (2, 2)).save(self.paths[0])
        self.assertEqual(self.batch("--resume", *flags), 0)
        self.assertEqual(self.reader.calls, ["1.png"])

    def test_pil_image_sha256_includes_mode_and_size(self) -> None:
        im_a = Image.new("RGB", (2, 4), (255, 255, 255))
        im_b = Image.new("RGB", (4, 2), (255, 255, 255))
        self.assertEqual(im_a.tobytes(), im_b.tobytes())
        self.assertNotEqual(pil_image_sha256(im_a), pil_image_sha256(im_b))

    def test_degraded_stdout(self) -> None:
        self.degraded = True
        err, out = io.StringIO(), io.StringIO()
        with redirect_stderr(err), redirect_stdout(out):
            self.assertEqual(cli.main([str(self.root), "--format", "jsonl"]), 0)
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([r["status"] for r in rows], ["truncated", "rescued", "rescued"])
        self.assertTrue(all(r["chars_aligned"] is False for r in rows))
        for marker in ("[TRUNCATED]", "[RESCUED]"):
            self.assertIn(marker, err.getvalue())

    def test_invalid_resume(self) -> None:
        for args in (["--format", "jsonl"], ["--out", str(self.out)]):
            self.assertEqual(cli.main([str(self.root), "--resume", *args]), 2)
        self.assertFalse(self.out.exists())

    def test_pixel_parity(self) -> None:
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (3, 5), "red").save(self.paths[1], exif=exif)
        tif = self.root / "scan.tiff"
        Image.fromarray(np.arange(16, dtype=np.uint16).reshape(4, 4) * 4000).save(tif)
        Image.new("RGBA", (3, 4), (10, 20, 30, 75)).save(self.paths[0])
        for path in (self.paths[1], tif, self.paths[0]):
            image, digest = load_and_normalize_page(path)
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(image.mode, "RGB")
            self.assertTrue(
                np.array_equal(
                    np.asarray(image), np.asarray(normalize_ancient_image(path))
                )
            )

    def test_windows(self) -> None:
        paths = self.paths + [self.root / "4.png", self.root / "5.png"]
        for p in paths[3:]:
            self.save(p)
        paths[1].write_bytes(b"broken")
        windows = []

        def generate(prompts: list) -> list:
            windows.append(
                [p["multi_modal_data"]["image"].getpixel((0, 0))[0] for p in prompts]
            )
            self.assertTrue(all(p["prompt"] == "OCR:" for p in prompts))
            result = SimpleNamespace(text="甲\n乙\\n丙", finish_reason="length")
            return [SimpleNamespace(outputs=[result]) for _ in prompts]

        args = (paths, generate, self.out, "m", "OCR:", 100, 2)
        self.assertEqual(run_vllm_batch(*args, False, self.root), 1)
        self.assertEqual(windows, [[1], [3, 4], [5]])
        self.assertEqual(len(self.read()), 5)
        for r in self.read():
            self.assertEqual(r["schema"], "glosstrace.page/1")
            self.assertEqual(r["backend"], "vllm")
            self.assertEqual(r["image"], str(self.root / r["source"]))
            self.assertEqual(r["params"], {"prompt": "OCR:", "max_tokens": 100})
            if r["source"] == "2.jpg":
                self.assertEqual(r["status"], "error")
                self.assertTrue(r["error"])
                continue
            self.assertEqual(r["text"], "甲乙丙")
            self.assertEqual(r["native_lines"], list("甲乙丙"))
            self.assertEqual(r["finish_reason"], "length")
            self.assertEqual(r["status"], "truncated")
        windows.clear()
        self.save(paths[1])
        self.assertEqual(run_vllm_batch(*args, True, self.root), 0)
        self.assertEqual(windows, [[2]])
        self.assertEqual(sorted(r["source"] for r in self.read()), [p.name for p in paths])

    def test_vllm_abort_empty_outputs_relative_root_and_precheck(self) -> None:
        # Test finish_reason='abort', finish_reason=None, and empty outputs list
        responses = [
            SimpleNamespace(outputs=[SimpleNamespace(text="甲", finish_reason="abort")]),
            SimpleNamespace(outputs=[]),
            SimpleNamespace(outputs=[SimpleNamespace(text="丙", finish_reason=None)]),
        ]

        def generate(prompts: list) -> list:
            self.assertEqual(len(prompts), 3)
            return responses

        orig_cwd = Path.cwd()
        try:
            os.chdir(self.root.parent)
            rel_root = Path(os.path.relpath(self.root, Path.cwd()))
            code = run_vllm_batch(
                self.paths, generate, self.out, "m", "OCR:", 100, 4, False, rel_root
            )
        finally:
            os.chdir(orig_cwd)
        self.assertEqual(code, 1)
        rows = self.read()
        self.assertEqual([r["status"] for r in rows], ["error", "error", "error"])
        self.assertEqual(rows[0]["finish_reason"], "abort")
        self.assertFalse(rows[0]["stats"]["eos"])
        self.assertIn("empty outputs", rows[1]["error"])
        self.assertIsNone(rows[2]["finish_reason"])
        self.assertFalse(rows[2]["stats"]["eos"])

        # Complete all 3 pages with finish_reason='stop'
        def generate_ok(prompts: list) -> list:
            return [
                SimpleNamespace(
                    outputs=[SimpleNamespace(text="甲", finish_reason="stop")]
                )
                for _ in prompts
            ]

        self.assertEqual(
            run_vllm_batch(
                self.paths, generate_ok, self.out, "m", "OCR:", 100, 4, False, self.root
            ),
            0,
        )
        rows = self.read()
        self.assertTrue(all(r["status"] == "ok" and r["stats"]["eos"] for r in rows))

        # main() --resume skips LLM load completely when all images are completed
        fake_vllm = SimpleNamespace(
            LLM=mock.MagicMock(side_effect=AssertionError("LLM should not be loaded")),
            SamplingParams=mock.MagicMock(),
        )
        with mock.patch.dict(sys.modules, {"vllm": fake_vllm}):
            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                rc = vllm_batch.main(
                    [
                        str(self.root),
                        "--model",
                        "m",
                        "--out",
                        str(self.out),
                        "--max-tokens",
                        "100",
                        "--resume",
                    ]
                )
        self.assertEqual(rc, 0)
        fake_vllm.LLM.assert_not_called()

        # main() --resume with middle corruption returns 2 before loading LLM
        self.out.write_bytes(b"{}\n{corrupt\n{}\n")
        with mock.patch.dict(sys.modules, {"vllm": fake_vllm}):
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                rc = vllm_batch.main(
                    [
                        str(self.root),
                        "--model",
                        "m",
                        "--out",
                        str(self.out),
                        "--max-tokens",
                        "100",
                        "--resume",
                    ]
                )
        self.assertEqual(rc, 2)
        self.assertIn("[错误]", err_buf.getvalue())
        fake_vllm.LLM.assert_not_called()

    def test_legacy_formats_and_multipage_single_success(self) -> None:
        for path, pages in ((self.paths[0], self.paths[:1]), (self.root, self.paths)):
            records = [
                {
                    "text": f"頁{p.stem}",
                    "diplomatic_text": f"頁{p.stem}",
                    "stats": {"eos": True, "rescued_non_eos": False},
                    "chars": [{"ch": c} for c in f"頁{p.stem}"],
                    "source": p.name,
                }
                for p in pages
            ]
            text = (
                "頁1"
                if len(pages) == 1
                else "=== 1.png ===\n頁1\n\n=== 2.jpg ===\n頁2\n\n=== 3.png ===\n頁3"
            )
            data = json.dumps(
                records[0] if len(pages) == 1 else records, ensure_ascii=False, indent=2
            )
            for fmt, expected in (("txt", text), ("json", data)):
                self.assertEqual(
                    cli.main([str(path), "--format", fmt, "--out", str(self.out)]), 0
                )
                self.assertEqual(self.out.read_text(encoding="utf-8"), expected)

        # 3-page directory with 2 broken and 1 good keeps array JSON and === source === header
        self.paths[0].write_bytes(b"broken")
        self.paths[1].write_bytes(b"broken")
        self.assertEqual(
            cli.main([str(self.root), "--format", "json", "--out", str(self.out)]), 1
        )
        parsed = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertIsInstance(parsed, list)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["source"], "3.png")

        self.assertEqual(
            cli.main([str(self.root), "--format", "txt", "--out", str(self.out)]), 1
        )
        self.assertEqual(self.out.read_text(encoding="utf-8"), "=== 3.png ===\n頁3")

    def test_bbox_grounding_passthrough_resume_cache_key_and_fault_isolation(self) -> None:
        # 1. Baseline run without --bbox omits lines field and never loads grounding LoRA
        self.assertEqual(self.batch(), 0)
        rows = self.read()
        self.assertEqual(len(rows), 3)
        self.assertTrue(all("lines" not in r for r in rows))
        self.assertTrue(all(r["params"]["bbox"] is False for r in rows))
        self.assertFalse(self.reader.grounding_loaded)

        # 2. --resume with --bbox detects param change (bbox False -> True), reruns and emits 1:1 lines
        self.assertEqual(self.batch("--resume", "--bbox"), 0)
        self.assertTrue(self.reader.grounding_loaded)
        self.assertEqual(len(self.reader.grounding_calls), 3)
        self.assertEqual(self.reader.calls, [])
        rows = self.read()
        bbox_rows = [r for r in rows if r["params"].get("bbox") is True]
        self.assertEqual(len(bbox_rows), 3)
        for row in bbox_rows:
            self.assertEqual(row["params"]["grounding_lora"], "default")
            self.assertEqual(len(row["lines"]), 1)
            self.assertEqual(row["lines"][0]["text"], row["text"])
            self.assertEqual(row["lines"][0]["bbox"], [0, 0, 4, 6])

        # 3. Repeating --resume --bbox skips all pages without loading model or LoRA
        self.assertEqual(self.batch("--resume", "--bbox"), 0)
        self.assertFalse(self.reader.loaded)
        self.assertFalse(self.reader.grounding_loaded)
        self.assertEqual(self.reader.grounding_calls, [])

        # 4. Switching --grounding-lora invalidates cache key; relative vs absolute path normalizes identically
        lora_dir = self.root / "custom_lora_v2"
        lora_dir.mkdir()
        (lora_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
        orig_cwd = Path.cwd()
        try:
            os.chdir(self.root.parent)
            rel_l = os.path.relpath(lora_dir, Path.cwd())
            abs_l = str(lora_dir.resolve())
            self.assertEqual(
                normalize_grounding_lora_fingerprint(rel_l),
                normalize_grounding_lora_fingerprint(abs_l),
            )
            self.assertEqual(self.batch("--resume", "--bbox", "--grounding-lora", rel_l), 0)
        finally:
            os.chdir(orig_cwd)
        self.assertEqual(len(self.reader.grounding_calls), 3)
        self.assertEqual(self.batch("--resume", "--bbox", "--grounding-lora", abs_l), 0)
        self.assertFalse(self.reader.loaded)
        self.assertFalse(self.reader.grounding_loaded)
        self.assertEqual(self.reader.grounding_calls, [])

        # 5. Per-page bbox failure is isolated and retried cleanly on --resume --bbox
        iso_out = self.root / "out" / "iso_bbox.jsonl"
        self.bbox_fail_names.add("2.jpg")
        self.assertEqual(
            cli.main([str(self.root), "--format", "jsonl", "--out", str(iso_out), "--bbox"]),
            1,
        )
        iso_rows = [json.loads(line) for line in iso_out.read_bytes().splitlines()]
        self.assertEqual([r["status"] for r in iso_rows], ["ok", "error", "ok"])
        self.assertIn("bbox failed on 2.jpg", iso_rows[1]["error"])
        self.assertNotIn("lines", iso_rows[1])
        self.assertEqual(len(iso_rows[0]["lines"]), 1)
        self.bbox_fail_names.clear()
        self.assertEqual(
            cli.main([str(self.root), "--format", "jsonl", "--out", str(iso_out), "--bbox", "--resume"]),
            0,
        )
        self.assertEqual(self.reader.grounding_calls, ["2.jpg"])
        final_rows = [json.loads(line) for line in iso_out.read_bytes().splitlines()]
        self.assertEqual(sorted(r["source"] for r in final_rows), ["1.png", "2.jpg", "3.png"])
        self.assertTrue(all(r["status"] == "ok" and len(r["lines"]) == 1 for r in final_rows))

        # 6. Legacy --format json --bbox attaches lines list verbatim
        json_out = self.root / "out" / "single.json"
        self.assertEqual(
            cli.main([str(self.paths[0]), "--format", "json", "--bbox", "--out", str(json_out)]),
            0,
        )
        parsed = json.loads(json_out.read_text(encoding="utf-8"))
        self.assertEqual(parsed["source"], "1.png")
        self.assertEqual(len(parsed["lines"]), 1)
        self.assertEqual(parsed["stats"]["grounding_lora"], "lora_v2_1mp_full")


if __name__ == "__main__":
    unittest.main()
