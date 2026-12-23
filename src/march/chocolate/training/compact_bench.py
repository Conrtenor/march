"""Pair the original CPU model with two compact models and quantized attention."""
from statistics import median
from time import perf_counter_ns

import numpy as np

from march.chocolate.training.equal_data import PACK, WIDTH


def summary(times):
    return dict(median_ms=median(times),p95_ms=float(np.percentile(times,95)))


def independent(models, blocks):
    """Measure the native models on shuffled window requests."""
    rows = np.lib.stride_tricks.sliding_window_view(blocks[:,:-1],WIDTH,axis=1).reshape(-1,WIDTH).copy()
    rng = np.random.default_rng(429)
    rng.shuffle(rows)
    times = {k:[] for k in models}
    names = tuple(models)
    for i,batch in enumerate(rows.reshape(-1,PACK,WIDTH)):
        for j in range(len(names)):
            k = names[(i+j)%len(names)]
            start = perf_counter_ns()
            models[k].predict_proba(batch)
            times[k].append((perf_counter_ns()-start)/1e6)
    return {k:summary(v) for k,v in times.items()}


