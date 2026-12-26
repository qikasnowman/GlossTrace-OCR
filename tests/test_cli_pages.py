"""Regression tests for empty PDF page selections in the CLI."""
import io
import sys
import tempfile
from contextlib import redirect_stderr
from pathlib import Path
from unittest import TestCase, mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cli


class TestPDFPages(TestCase):
    def test_empty_selection_leaves_output_untouched(self):
        pdfium = mock.MagicMock()
        pdfium.PdfDocument.return_value.__len__.return_value = 47

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.dict(sys.modules, {"pypdfium2": pdfium}),
            mock.patch.object(cli, "GlossTraceOCR") as engine,
        ):
            pdf = Path(tmp) / "book.pdf"
            pdf.touch()
            for fmt in ("txt", "json"):
                with self.subTest(fmt=fmt):
                    out = pdf.with_suffix("." + fmt)
                    out.write_bytes(b"prior output")
                    args = [str(pdf), "--pages", "48", "--format", fmt, "--out"]
                    err = io.StringIO()
                    with redirect_stderr(err):
                        status = cli.main([*args, str(out)])
                    self.assertEqual(out.read_bytes(), b"prior output")
                    self.assertEqual(status, 2)
                    self.assertIn("48", err.getvalue())
                    self.assertIn("47", err.getvalue())

                    missing = out.with_name("new." + fmt)
                    with redirect_stderr(io.StringIO()):
                        self.assertEqual(cli.main([*args, str(missing)]), 2)
                    self.assertFalse(missing.exists())
            engine.assert_not_called()

    def test_partial_ranges_and_empty_items_still_select_valid_pages(self):
        self.assertEqual(cli._parse_page_range("46-50", 47), [45, 46])
        self.assertEqual(cli._parse_page_range("1,,2", 47), [0, 1])
        self.assertEqual(cli._parse_page_range("0-2", 47), [0, 1])
