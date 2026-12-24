"""GlossTrace-OCR: Consumer-GPU & Cross-Platform Ancient Chinese Vertical OCR."""
from .engine import GlossTraceOCR, detect_best_device, run_environment_doctor

__all__ = ["GlossTraceOCR", "detect_best_device", "run_environment_doctor"]
__version__ = "1.0.0"
