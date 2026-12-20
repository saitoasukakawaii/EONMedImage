"""Process-wide backend selection. Set before importing imaging modules."""
import os
from importlib import import_module

NATIVE_API_VERSION = 5


def _load(mode):
    if mode == "python":
        return None
    if mode not in ("cpp", "auto"):
        raise ValueError("EONMEDIMAGE_BACKEND must be python, cpp or auto")
    try:
        module = import_module("_eonmed_native")
    except ModuleNotFoundError as exc:
        if exc.name != "_eonmed_native":
            raise
        if mode == "auto":
            return None
        raise ImportError("C++ backend requested. Install the matching native package.") from exc
    if getattr(module, "api_version", None) != NATIVE_API_VERSION:
        raise ImportError(f"Incompatible EONMedImage native API. Rebuild ./native for API {NATIVE_API_VERSION}.")
    return module


native = _load(os.environ.get("EONMEDIMAGE_BACKEND", "python"))
name = "cpp" if native is not None else "python"
