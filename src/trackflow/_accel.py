"""Native Rust accelerator (`trackflow._native`) loader with pure-Python fallback.

The Rust extension is bundled by default into all three Trackflow wheel variants
(``trackflow-python``, ``trackflow-python-cuda``, and ``trackflow-python-tensorrt``).
Set ``TRACKFLOW_BACKEND=python`` to force the pure-Python reference implementation
for debugging or A/B benchmarking.
"""

from __future__ import annotations

import os
from types import ModuleType

_NATIVE_MODULE: ModuleType | None
try:
    from trackflow import _native as _NATIVE_MODULE
except ImportError:
    _NATIVE_MODULE = None


def use_native() -> bool:
    """Return ``True`` when the compiled Rust backend is loaded and not disabled via env."""
    if _NATIVE_MODULE is None:
        return False
    env = os.environ.get("TRACKFLOW_BACKEND", "").strip().lower()
    return env not in ("python", "py", "pure", "0", "false", "off")


def native_module() -> ModuleType | None:
    """Return the active ``trackflow._native`` module, or ``None`` when running pure Python."""
    return _NATIVE_MODULE if use_native() else None


def backend_name() -> str:
    """Return ``'rust'`` when native acceleration is active, else ``'python'``."""
    return "rust" if use_native() else "python"
