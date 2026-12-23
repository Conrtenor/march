"""Fit residual odds on the existing calibration tail. Reuse archived INT8 results."""
from statistics import median
from time import perf_counter_ns

import numpy as np

from march.chocolate.training.byte_workspace import scratch_array
from march.chocolate.training.equal_data import WIDTH


def batches(blocks):
    windows=np.lib.stride_tricks.sliding_window_view(blocks[:,:-1],WIDTH,axis=1)
    rows=scratch_array(windows.shape,windows.dtype)
    rows[:]=windows
    return rows


def timing(models, blocks):
    names = tuple(models)
    trials = {name:[] for name in names}
    rows = batches(blocks)
    for model in models.values():
        model.predict_proba(rows[0])
    for rep in range(7):
        times = {name:[] for name in names}
        for i,x in enumerate(rows):
            for j in range(len(names)):
                name = names[(i+j+rep)%len(names)]
                start = perf_counter_ns()
                models[name].predict_proba(x)
                times[name].append((perf_counter_ns()-start)/1e6)
        for name,values in times.items():
            trials[name].append([median(values),float(np.percentile(values,95))])
    return {name:dict(trials_ms=v,median_ms=median(t[0] for t in v),
                      p95_ms=median(t[1] for t in v)) for name,v in trials.items()}


