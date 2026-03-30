# Copyright Sierra
"""Voice processing module for TAU2.

Keep this package import-light so text-only paths can import
``tau2.voice.utils.*`` without pulling in optional voice providers.
"""

import importlib

__all__ = ["synthesis", "transcription"]


def __getattr__(name: str):
    if name in __all__:
        module = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
