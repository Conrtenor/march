"""Path to the compiled native kernel."""
from pathlib import Path


def kernel_path(name):
    return Path(__file__).resolve().parent / "_kernels" / name
