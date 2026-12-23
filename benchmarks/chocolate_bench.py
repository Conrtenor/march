"""Measure Chocolate on the Python benchmark: test accuracy, bits per byte and CPU latency,
and with --fit, train it from scratch and check the result is the shipped checkpoint.

    make
    PYTHONPATH=src:. python -m benchmarks.chocolate_bench [--fit]
"""
import argparse
import hashlib
import json
import time
from importlib import resources

import numpy as np

from benchmarks.stdlib_split import WIDTH, score, split
from march.chocolate import Chocolate, load

RELEASE_SHA256 = '1f2a7ed23c0f1ae70e7ce72c2f308f54567993d13834f34cb06e37f6c75f5c54'


def windows(blocks):
    """Each block's 128 targets as [n, 256] windows and their true next bytes."""
    rows = np.lib.stride_tricks.sliding_window_view(blocks[:, :-1], WIDTH, axis=1).reshape(-1, WIDTH).copy()
    return rows, blocks[:, WIDTH:].reshape(-1)


def evaluate(model, blocks):
    rows, y = windows(blocks)
    p = np.concatenate([model.predict_proba(rows[i:i + 65536]) for i in range(0, len(rows), 65536)])
    return score(p, y)


def latency(model, blocks, runs=2000):
    """Median and 95th-percentile microseconds for the full distribution of 128 consecutive targets."""
    rows, _ = windows(blocks[:runs])
    times = []
    for i in range(runs):
        batch = rows[i * 128:(i + 1) * 128]
        t = time.perf_counter()
        model.predict_proba(batch)
        times.append(time.perf_counter() - t)
    times = np.array(times[100:]) * 1e6
    return dict(median_us=float(np.median(times)), p95_us=float(np.percentile(times, 95)))


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--fit', action='store_true', help='also train from scratch and compare with the release')
    args = a.parse_args()
    dataset = split()
    _, blocks, manifest = dataset
    raw = resources.files('march.chocolate').joinpath('model/chocolate.bin').read_bytes()
    res = dict(checkpoint=dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()))
    model = load()
    res['test'] = evaluate(model, blocks['test'])
    res['validation'] = evaluate(model, blocks['validation'])
    res['latency_per_128'] = latency(model, blocks['test'])
    if args.fit:
        from march.chocolate.training.fit import fit
        payload, report = fit(dataset)
        report['matches_release'] = report['sha256'] == RELEASE_SHA256
        res['fit'] = report
        assert Chocolate.unpack(payload).pack() == payload
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
