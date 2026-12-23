"""Where training reads its selected settings and writes its stage checkpoints.

RESULTS holds the settings chosen by the original searches (offsets, budgets, gate and
rule choices). ARTIFACTS is a scratch directory set by march.chocolate.training.fit.
"""
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "settings"
ARTIFACTS = None


def output(name):
    path = ARTIFACTS / "results" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def read_result(name):
    local = ARTIFACTS / "results" / name
    return local if local.is_file() else RESULTS / name


def checkpoint(name):
    path = ARTIFACTS / "checkpoints" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
