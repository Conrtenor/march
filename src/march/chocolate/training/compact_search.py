"""Select a smaller fast recall model using only the validation files."""

import numpy as np

from march.chocolate.training.equal_data import WIDTH
SHARES = (9, 21, 28, 24, 18)


STORAGE_LIMIT = 104_832
FAMILIES = {
    "published": ((1,2,3,5,9), SHARES),
    "local_first": ((1,2,3,5,9), (15,35,27,15,8)),
    "deep_first": ((1,2,3,5,9), (8,17,22,25,28)),
    "consecutive": ((1,2,3,4,5), (12,29,25,21,13)),
    "four_offsets": ((1,2,3,5), (15,34,29,22)),
    "three_offsets": ((1,2,3), (21,43,36)),
}
CONFIGS = [(family, budget, step)
           for family in FAMILIES
           for budget, step in ((180_000,1),(220_000,1),(220_000,2),(250_000,4))]


def evaluate(model, blocks, *, score_map=map, batch_blocks=1):
    def score(block):
        x = np.lib.stride_tricks.sliding_window_view(block[:-1],WIDTH)
        y = block[WIDTH:]
        p = model.predict_proba(x)
        hits = int((p.argmax(1)==y).sum())
        bits = float(np.log2(p[np.arange(len(y)),y].clip(1e-30)).sum(dtype=np.float64))
        return hits,bits

    def score_batch(start):
        group=blocks[start:start+batch_blocks]
        rows=np.lib.stride_tricks.sliding_window_view(group[:,:-1],WIDTH,axis=1).reshape(-1,WIDTH)
        y=group[:,WIDTH:]
        p=model.predict_proba(rows)
        hits=(p.argmax(1).reshape(y.shape)==y).sum(1)
        logp=np.log2(p[np.arange(y.size),y.ravel()].clip(1e-30))
        return zip(hits,logp.reshape(y.shape).sum(1,dtype=np.float64),strict=True)

    batches=(score_map(score,blocks) if batch_blocks==1 else
             (result for group in score_map(score_batch,range(0,len(blocks),batch_blocks)) for result in group))
    hits, bits = 0, 0.0
    for correct,log_likelihood in batches:
        hits += int(correct)
        bits -= float(log_likelihood)
    targets = blocks.shape[0]*(blocks.shape[1]-WIDTH)
    return dict(accuracy=hits/targets,bits=bits/targets)


