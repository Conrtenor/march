"""Fit Chocolate from scratch: five counted stages, then the two runtime options.

    from benchmarks.stdlib_split import split            # or your own data, same layout
    from march.chocolate.training.fit import fit
    payload, report = fit(split())                       # bytes of a Chocolate checkpoint

Each stage reads the settings chosen by the original searches (training/settings/) and the
checkpoint of the stage before it, from a scratch directory:

1. Adaptive recall: counted tables on the selected byte offsets, with a copy gate.
2. Structural discovery: relationship rules between bytes, found by search over counts.
3. Copy confidence: when to trust a copy from the context window.
4. Protected fallback: a better fallback that leaves correct copies alone.
5. Learned override: when to replace a first-ranked copy, plus arithmetic series rules.

The release then turns on ordered-record adaptation and line-prefix fallback, which change
only the checkpoint's 5-byte header.
"""
import contextlib
import hashlib
import io
import tempfile
from pathlib import Path
from time import perf_counter, process_time

from march.chocolate.training import (discover_fit, discovery_fallback, discovery_override,
                                      discovery_trust, paths, recover_search)
from march.chocolate.training.memory import rss_peak
from march.chocolate.override import OverrideRecall

STAGES = ('Adaptive recall', 'Structural discovery', 'Copy confidence', 'Protected fallback',
          'Learned override')


def _archived(name):
    import json
    return json.loads((paths.RESULTS / f'{name}.json').read_text())


def fit(dataset, *, workers=discover_fit.DEFAULT_WORKERS, workdir=None, verbose=False):
    """dataset: (train bytes, {'validation': blocks, 'test': blocks}, manifest), as made by
    benchmarks/stdlib_split.split(). Returns (checkpoint bytes, timing report)."""
    adaptive = _archived('recover_results')['selected']['adaptive']
    discovery = _archived('discovery_results')['selected']
    family = (tuple(adaptive['offsets']), tuple(adaptive['shares']), adaptive['table_budget'], adaptive['weight_step'])
    scratch = tempfile.TemporaryDirectory(prefix='chocolate-fit-') if workdir is None else None
    previous = paths.ARTIFACTS
    paths.ARTIFACTS = Path(workdir if workdir is not None else scratch.name)
    stages = []
    quiet = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
    try:
        def stage(name, train):
            cpu, wall = process_time(), perf_counter()
            train()
            stages.append(dict(stage=name, seconds=perf_counter() - wall, cpu_seconds=process_time() - cpu,
                               process_peak_rss_bytes=rss_peak()))
        started = perf_counter()
        quiet.__enter__()
        stage(STAGES[0], lambda: recover_search.run(dataset=dataset, families=(family,),
                                                    bonuses=(adaptive['accuracy_bonus'],)))
        stage(STAGES[1], lambda: discover_fit.run(dataset=dataset, profiles=(discovery['profile'],), workers=workers))
        stage(STAGES[2], lambda: discovery_trust.run(dataset=dataset, fit_only=True))
        stage(STAGES[3], lambda: discovery_fallback.run(broad=True, dataset=dataset, fit_only=True))
        stage(STAGES[4], lambda: discovery_override.run(dataset=dataset, fit_only=True))
        fit_s = perf_counter() - started
        quiet.__exit__(None, None, None)
        base = OverrideRecall.unpack(paths.checkpoint('discovered_override.bin').read_bytes())
        payload = OverrideRecall(base, base.series_rules, ordered_records=True, line_fallback=True).pack()
    finally:
        paths.ARTIFACTS = previous
        if scratch is not None:
            scratch.cleanup()
    return payload, dict(fit_s=fit_s, peak_fit_rss_bytes=rss_peak(), stages=stages,
                         bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
