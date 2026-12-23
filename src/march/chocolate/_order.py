"""Greedy conditional ordering of input columns (from the mArch hierarchy learner)."""
import numpy as np


def _counts(keys):
    # Dense counts for small grids, sparse observed keys for large vocabularies.
    if keys.max() < 8*len(keys):
        return np.bincount(keys)[keys]
    _, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return counts[inverse]


def _column_counts(remaining, state, y, k):
    for i, col in remaining.items():
        ids = state*(int(col.max())+1)+col
        yield i, _counts(ids*k+y), _counts(ids)


def _order(x, y, depth, ranking=None, *, column_counts=_column_counts):
    """Greedy conditional compression. Score each merge by leave-one-out log gain."""
    labels, y = np.unique(y, return_inverse=True)
    k = len(labels)
    prior = (_counts(y)-0.5)/(len(y)-1+k*0.5)
    state = np.zeros(len(y), dtype=np.int64)
    remaining = dict(enumerate(x.T))
    order = []
    for _ in range(min(depth, len(remaining))):
        winner = None
        best = 0.0
        for i, joint, total in column_counts(remaining, state, y, k):
            p = (joint-1 + 4*prior)/(total+3)
            gain = np.log(p/prior).sum()
            if not order and ranking is not None:
                ranking.append((gain, i))
            if gain > best:
                best, winner = gain, (i, p, np.array_equal(joint,total))
        if winner is None:
            break
        index, prior, pure = winner
        order.append(index)
        col = remaining.pop(index)
        if pure:
            break
        ids = state*(int(col.max())+1)+col
        state = np.unique(ids, return_inverse=True)[1]
    return order
