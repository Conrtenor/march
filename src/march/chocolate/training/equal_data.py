"""Benchmark layout shared by the training stages. The dataset itself is passed to fit()."""
import numpy as np

WIDTH = 256
PACK = 128
BUDGET = 400384


def split():
    raise TypeError('pass dataset=(train, blocks, manifest) to the training stage')


def inputs(data, size):
    return (np.lib.stride_tricks.sliding_window_view(data[:size + WIDTH - 1], WIDTH),
            data[WIDTH:WIDTH + size])
