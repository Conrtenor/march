"""Sparse context statistics and bounded-block next-byte training."""
from dataclasses import dataclass

import numpy as np


def byte_array(data):
    a = np.asarray(data)
    if a.dtype.kind not in 'biu' or (a.size and (a.min() < 0 or a.max() > 255)):
        raise ValueError('expected integer byte values')
    return a


def narrow(a):
    return a.astype(np.min_scalar_type(int(a.max())), copy=False)


@dataclass
class SparseLayer:
    index: int
    keys: np.ndarray
    offsets: np.ndarray
    symbols: np.ndarray
    counts: np.ndarray

    @property
    def nbytes(self):
        return sum(a.nbytes for a in (self.keys, self.offsets, self.symbols,
                                     self.counts))

    def lookup(self, keys):
        pos = np.searchsorted(self.keys, keys).clip(max=len(self.keys)-1)
        return np.where(self.keys[pos] == keys, pos+1, 0)


def merge(old, pairs, weights=None):
    """Merge sorted runs. Memory depends on block size and distinct transitions."""
    if weights is None:
        pairs.sort()
    else:
        sort = np.argsort(pairs,kind='stable')
        pairs, weights = pairs[sort], weights[sort]
    first = np.r_[0, np.flatnonzero(pairs[1:] != pairs[:-1])+1]
    keys = pairs[first]
    counts = (np.diff(np.r_[first,len(pairs)]) if weights is None
              else np.add.reduceat(weights,first,dtype=np.int64))
    if old is None:
        return keys, counts
    previous, freq = old
    # Both halves are sorted so a stable merge is sufficient.
    joined = np.concatenate((previous, keys))
    order = np.argsort(joined, kind='stable')
    joined = joined[order]
    first = np.r_[0, np.flatnonzero(joined[1:] != joined[:-1])+1]
    return joined[first], np.add.reduceat(np.concatenate((freq, counts))[order], first)


def pack(index, keys, offsets, symbols, counts):
    """Try narrower counters by splitting rare large counts into adjacent runs."""
    # Consecutive copies of a symbol carry little-endian digits of its count.
    # Counts therefore cost 1-8 bytes plus one symbol per digit.
    if counts.max() <= 255:
        return SparseLayer(index, narrow(keys), narrow(offsets), symbols, narrow(counts))
    lengths = np.ones(len(counts),dtype=np.int64)
    for shift in range(8,64,8):
        lengths += counts >= (1<<shift)
    pointers = np.r_[0, np.cumsum(np.add.reduceat(lengths,offsets[:-1]))]
    starts = lengths.cumsum()-lengths
    digits = np.empty(int(pointers[-1]),dtype=np.uint8)
    for digit in range(int(lengths.max())):
        mask = lengths > digit
        digits[starts[mask]+digit] = counts[mask] >> (8*digit)
    if digits.size*2 >= counts.size*(1+narrow(counts).itemsize):
        return SparseLayer(index, narrow(keys), narrow(offsets), symbols, narrow(counts))
    return SparseLayer(index, narrow(keys), narrow(pointers),
                       np.repeat(symbols,lengths), digits)


def train_layers(x, y, order, cap, block):
    layers = []
    for index in order:
        accum = None
        for start in range(0, len(x), block):
            rows = x[start:start+block]
            state = np.zeros(len(rows), dtype=np.int64)
            for layer in layers:
                # Retained child keys start at 256. A zero parent stays missing.
                state = layer.lookup(state*256 + rows[:,layer.index].astype(np.int64,copy=False))
            keys = state*256 + rows[:,index].astype(np.int64,copy=False)
            pairs = keys*256 + y[start:start+block].astype(np.int64,copy=False)
            if layers:
                pairs = pairs[state != 0]
            if len(pairs):
                accum = merge(accum, pairs)
        if accum is None:
            break
        pairs, counts = accum
        contexts = pairs >> 8
        first = np.r_[0, np.flatnonzero(contexts[1:] != contexts[:-1])+1]
        totals = np.add.reduceat(counts, first)
        keep = np.flatnonzero(totals >= 3)[:cap]
        if not len(keep):
            break
        lengths = np.diff(np.r_[first,len(pairs)])
        mask = np.zeros(len(first), dtype=bool)
        mask[keep] = True
        selected = np.repeat(mask, lengths)
        offsets = np.r_[0, np.cumsum(lengths[keep])]
        layers.append(pack(index, contexts[first[keep]], offsets,
                           pairs[selected].astype(np.uint8), counts[selected]))
    return layers


def probabilities(base, layers, x):
    """Reproduce dense float64 smoothing and the float32 rounding at each level."""
    out = np.tile(base.astype(np.float32), (len(x),1))
    state = np.zeros(len(x),dtype=np.int64)
    for depth,layer in enumerate(layers):
        keys = state*256+x[:,layer.index].astype(np.int64,copy=False)
        state = layer.lookup(keys)
        active = np.flatnonzero(state)
        if not len(active):
            break
        pos = state[active]-1
        starts = layer.offsets[pos].astype(np.int64)
        lengths = layer.offsets[pos+1]-starts
        rows = np.repeat(np.arange(len(pos)), lengths)
        indices = np.arange(len(rows)) + np.repeat(starts-np.cumsum(lengths)+lengths,lengths)
        symbols = layer.symbols[indices]
        hist = np.zeros((len(pos),256),dtype=np.int64)
        new = np.r_[True, (rows[1:] != rows[:-1]) | (symbols[1:] != symbols[:-1])]
        index = np.arange(len(rows))
        shifts = 8*(index-np.maximum.accumulate(np.where(new,index,0)))
        np.add.at(hist,(rows,symbols),layer.counts[indices].astype(np.int64)<<shifts)
        mass = (hist>0).sum(1,keepdims=True)
        prior = out[active] if depth else base
        out[active] = (hist+mass*prior)/(hist.sum(1,keepdims=True)+mass)
    return out
