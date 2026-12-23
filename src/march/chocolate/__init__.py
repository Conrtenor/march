"""mArch Chocolate (version 1).

    from march.chocolate import load
    model = load()                                   # the 99,223-byte Python checkpoint
    proba = model.predict_proba(windows)             # windows: [n, 256] uint8 -> [n, 256]

Build the native kernel first with ``make`` (ARM64 with NEON, for example Apple Silicon).
"""
from importlib import resources

from march.chocolate.override import OverrideRecall as Chocolate

WIDTH = 256


def load(path=None):
    """A Chocolate model from a checkpoint file; by default the packaged Python checkpoint."""
    if path is None:
        raw = resources.files('march.chocolate').joinpath('model/chocolate.bin').read_bytes()
    else:
        from pathlib import Path
        raw = Path(path).read_bytes()
    return Chocolate.unpack(raw)


__all__ = ['Chocolate', 'load', 'WIDTH']
