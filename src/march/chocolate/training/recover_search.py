"""Select accuracy-first compact models on validation under a strict disk cap."""
import hashlib
import json
import numpy as np
from time import perf_counter

from march.chocolate.training.compact_search import evaluate
from march.chocolate.training.equal_data import WIDTH, inputs, split
from march.chocolate.training.paths import RESULTS, checkpoint, output, read_result
from march.chocolate.adaptive import AdaptiveRecall
from march.chocolate.compact import pack_compact
from march.chocolate.recall import Recall, stream_copies


LIMIT = 100_000
BONUSES = (0,4,16)
FAMILIES = [
    ((1,2,3,4,5), (12,29,25,21,13), 220000, 1),
    ((1,2,3,4,5), (12,29,25,21,13), 250000, 4),
    ((1,2,3,4,5), (12,29,25,21,13), 273000, 4),
    ((1,2,3,4,5), (12,29,25,21,13), 293000, 6),
    ((1,2,3,4,5), (14,31,28,17,10), 256000, 4),
    ((1,2,3,4,5), (9,23,30,24,14), 260000, 4),
    ((1,2,3,4,5,6), (10,25,23,18,14,10), 234000, 2),
    ((1,2,3,4,5,6), (10,25,23,18,14,10), 263000, 4),
    ((1,2,3,4,5,6,7), (10,22,22,16,13,10,7), 264000, 4),
    ((1,2,3,4,5,6,7,8), (9,21,21,16,12,9,7,5), 263000, 4),
    ((1,2,3,4,5,7,9), (10,22,22,16,13,10,7), 265000, 4),
    ((1,2,3,5,9), (9,21,28,24,18), 258000, 4),
    ((1,2,3,4,6,9), (10,25,23,18,14,10), 260000, 4),
    ((1,2,3,4,5), (9,23,30,24,14), 265000, "companded"),
    ((1,2,3,4,5), (9,23,30,24,14), 290000, "companded"),
    ((1,2,3,4,5), (12,29,25,21,13), 280000, "companded"),
    ((1,2,3,4,5,6), (10,25,23,18,14,10), 280000, "companded"),
    ((1,2,3,4,5), (9,23,30,24,14), 273000, 5),
    ((1,2,3,4,5,6), (10,25,23,18,14,10), 270000, 5),
    ((1,2,3,4,5), (9,23,30,24,14), 255000, "hard2"),
    ((1,2,3,4,5), (9,23,30,24,14), 255000, "hard3"),
    ((1,2,3,4,5,6), (10,25,23,18,14,10), 255000, "hard2"),
    ((1,2,3,4,5), (12,29,25,21,13), 255000, "hard2"),
    ((1,2,3,4,5), (9,23,30,24,14), 250000, "hard4"),
    ((1,2,3,4,5), (9,23,30,24,14), 250000, "hard5"),
    ((1,2,3,4,5), (9,23,30,24,14), 250000, "hard6"),
]


def run(resume=False, *, dataset=None, families=FAMILIES, bonuses=BONUSES):
    data, blocks, manifest = split() if dataset is None else dataset
    assert manifest == json.loads((RESULTS/'equal_split.json').read_text())
    x,y = inputs(data,10_000_000)
    validation = blocks['validation']
    records = []
    best = {}
    if resume:
        prior = json.loads(read_result('recover_search.json').read_text())
        assert prior['train']==manifest['train'] and prior['validation']==manifest['validation']['sha256']
        records = prior['records']
        for mode,row in prior['selected'].items():
            payload = checkpoint(row['checkpoint']).read_bytes()
            assert hashlib.sha256(payload).hexdigest()==row['sha256']
            metric = row['validation']
            best[mode] = (metric['accuracy'],-metric['bits']),payload,row

    def assess(model, payload, row):
        row["bytes"] = len(payload)
        if len(payload)<LIMIT:
            metric = evaluate(model,validation)
            row["validation"] = metric
            score = metric['accuracy'],-metric['bits']
            kind = row["mode"]
            if kind not in best or score>best[kind][0]:
                best[kind] = score,payload,row
        records.append(row)
        print(row,flush=True)

    done = {(tuple(row['offsets']),tuple(row['shares']),row['table_budget'],row['weight_step'])
            for row in records}
    hard = None
    for offsets,shares,budget,step in families:
        if (offsets,shares,budget,step) in done:
            continue
        begin = perf_counter()
        recall = Recall(WIDTH,budget)
        codebook = (0,2,4,6,8,10,12,16,20,24,29,35,42,50,60,71,84,99,116,135,156,179,204,231,255)
        if isinstance(step,str) and step.startswith("hard"):
            if hard is None:
                stop=len(y)-500000
                hard=stream_copies(data[:stop+WIDTH-1],WIDTH)!=y[:stop]
            weight = 1+hard.astype(np.uint8)*(int(step[-1])-1)
            quantizer = dict(weight_step=4,example_weights=weight)
        else:
            quantizer = (dict(weight_codebook=codebook) if step=="companded" else dict(weight_step=step))
        recall.fit_stream(data[:len(y)-500000+WIDTH],[WIDTH-i for i in offsets],shares,**quantizer)
        adaptive = AdaptiveRecall(recall)
        evidence = adaptive.evidence(x[-500000:],y[-500000:])
        # The adaptive retrieval code splits each coarse group into 12 bins.
        # Both gates fit against the same unblended local forecast.
        recall.fit_copy_gate(evidence[0]//12,evidence[4],evidence[3])
        info = dict(offsets=offsets,shares=shares,table_budget=budget,weight_step=step,
                    fit_s=perf_counter()-begin)
        payload = pack_compact(recall)
        assess(recall,payload,dict(info,mode="exact"))
        if len(payload)>=LIMIT:
            continue
        for bonus in bonuses:
            adaptive.fit_gate(evidence,accuracy_bonus=bonus)
            assess(adaptive,adaptive.pack(),dict(info,mode="adaptive",accuracy_bonus=bonus,
                                                fit_s=perf_counter()-begin))
    selected = {}
    for mode,(_,payload,row) in best.items():
        name = f"recover_{mode}.bin"
        checkpoint(name).write_bytes(payload)
        selected[mode] = dict(row,checkpoint=name,sha256=hashlib.sha256(payload).hexdigest())
    result = dict(train=manifest['train'],validation=manifest['validation']['sha256'],
                  cap_exclusive=LIMIT,records=records,selected=selected)
    output('recover_search.json').write_text(json.dumps(result,indent=2)+'\n')
    print(selected,flush=True)
