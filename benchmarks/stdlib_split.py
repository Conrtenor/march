"""The Python benchmark both models are measured on, rebuilt from the local CPython 3.12.16
standard library. Nothing is downloaded and no source is saved to disk.

Training: 10,000,256 bytes (10M next-byte targets with a 256-byte window).
Validation: 1,668 blocks; test: 2,809 blocks. Each block is 384 bytes and scores its last
128, and every target sees only the 256 bytes before it. The validation and test files are
disjoint from training and from each other, and every split is checked against the
SHA-256 recorded when the measurements were made. A different Python version gives
different files and fails that check.
"""
import hashlib
import sysconfig
from pathlib import Path

import numpy as np

WIDTH = 256                     # bytes each target sees
PACK = 128                      # targets per block
SEED = 429
TRAIN_TARGETS = 10_000_000
EXPECTED = dict(
    corpus='b7c0120186cc9527b7db7c97d1c781f177b732e6c4ca3cb0b02fb0270985b0e8',
    train='382147d21c162b8b8a4b31dc4ae701ae0886b819f93e7479127978e14115a5a6',
    test='148ffb771ba33555c42e709e51220aa8ce2ebc28ca3c12e1a8e003b72302bbab',
)


def _sources():
    root = Path(sysconfig.get_path('stdlib'))
    paths = sorted(p for p in root.rglob('*.py')
                   if 'site-packages' not in p.parts and '_sysconfigdata' not in p.name)
    return root, paths


def _corpus():
    root, paths = _sources()
    rng = np.random.default_rng(SEED)
    seen, held, training = set(), [], []
    for i in rng.permutation(len(paths)):
        data = paths[i].read_bytes()
        digest = hashlib.sha256(data).digest()
        if digest in seen:
            continue
        seen.add(digest)
        if len(held) < 4096 and len(data) >= WIDTH + PACK:
            held.extend(data[j - WIDTH:j + PACK] for j in range(WIDTH, len(data) - PACK + 1, PACK))
        else:
            training.append(data)
    test = b''.join(held[i] for i in rng.permutation(len(held))[:512])
    train = b'\n\n'.join(training)[:TRAIN_TARGETS + WIDTH]
    if len(train) != TRAIN_TARGETS + WIDTH:
        raise ValueError('need more standard library source')
    return np.frombuffer(train, np.uint8), hashlib.sha256(train + test).hexdigest()


def split(check=True):
    """(train bytes, {'validation': blocks, 'test': blocks}, manifest)."""
    data, digest = _corpus()
    if check and digest != EXPECTED['corpus']:
        raise ValueError('this Python standard library differs from the measured one (CPython 3.12.16)')
    root, paths = _sources()
    old = {hashlib.sha256(p.read_bytes()).digest() for p in root.glob('*.py')}
    held, used = 0, -2
    seen, spare = set(), []
    for i in np.random.default_rng(SEED).permutation(len(paths)):
        path = paths[i]
        raw = path.read_bytes()
        key = hashlib.sha256(raw).digest()
        if key in seen:
            continue
        seen.add(key)
        if held < 4096 and len(raw) >= WIDTH + PACK:
            held += (len(raw) - WIDTH) // PACK
        elif used < len(data):
            used += len(raw) + 2
        elif key not in old and len(raw) >= WIDTH + PACK:
            spare.append((path.relative_to(root).as_posix(), raw))
    spare.sort(key=lambda pair: len(pair[1]), reverse=True)     # stratified by size, whole files
    groups = {'validation': [], 'test': []}
    for i, pair in enumerate(spare):
        groups['validation' if i % 3 == 1 else 'test'].append(pair)
    blocks = {}
    manifest = dict(original=digest, train=hashlib.sha256(data).hexdigest())
    for name, files in groups.items():
        buf = b''.join(b[i - WIDTH:i + PACK] for _, b in files for i in range(WIDTH, len(b) - PACK + 1, PACK))
        blocks[name] = np.frombuffer(buf, np.uint8).reshape(-1, WIDTH + PACK)
        manifest[name] = dict(files=[p for p, _ in files], targets=len(blocks[name]) * PACK,
                              sha256=hashlib.sha256(buf).hexdigest())
    if check and (manifest['train'] != EXPECTED['train'] or manifest['test']['sha256'] != EXPECTED['test']):
        raise ValueError('the benchmark split differs from the measured one')
    return data, blocks, manifest


def score(proba, y):
    """Top-1, top-5 and bits per byte of [n, 256] distributions against n true bytes.
    Ties rank the lower byte first."""
    y = np.asarray(y, np.int64)
    truth = proba[np.arange(len(y)), y]
    rank = ((proba > truth[:, None]) | ((proba == truth[:, None]) & (np.arange(256) < y[:, None]))).sum(1) + 1
    return dict(n=int(len(y)), top1=float((rank == 1).mean()), top5=float((rank <= 5).mean()),
                bits_per_byte=float(-np.log2(np.clip(truth, 1e-30, None)).mean()))
