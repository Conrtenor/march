"""Learn sparse alternative-byte promotions while preserving correct copies."""
import ctypes as ct
import hashlib
import json

import numpy as np

from march.chocolate.training.byte_workspace import sample_rows
from march.chocolate.training.discover_fit import describe, forecast_buffers, forecasts, top_positive
from march.chocolate.training.discovery_trust import baseline_accuracy, evaluate, measure, prepare
from march.chocolate.training.equal_data import WIDTH, inputs, split
from march.chocolate.training.paths import RESULTS, checkpoint, output
from march.chocolate.training.recover_bench import load
from march.chocolate.training.residual_bench import batches, timing
from march.chocolate.discovery import AGE, ALIGNED, FALLBACK, PROTECTED, LOCAL_WITNESS, LAG, PAIR, RUN, STATES, STEP, TRUST
from march.chocolate.discovery import DiscoveryRecall, Relation, pack_relations


PROMOTION_STEPS=np.array([1,2,3,4,6,8,10,12],np.int8)


def promotion_kernel(model):
    steps=PROMOTION_STEPS
    deltas=np.expm1(steps*STEP).astype('f')
    ptr,size=ct.c_void_p,ct.c_size_t
    fn=model.lib.discovery_promotion_events
    fn.argtypes=[ptr]*4+[size,ptr,size,ct.c_int,ptr,ptr,size]
    fn.restype=size
    return fn,deltas


def promotion_batch(fn,deltas,p,codes,targets,winners,protect,rows,events):
    while True:
        n=fn(p.ctypes.data,codes.ctypes.data,targets.ctypes.data,winners.ctypes.data,
             len(targets),deltas.ctypes.data,len(deltas),protect,
             rows.ctypes.data,events.ctypes.data,len(rows))
        if n<=len(rows):
            return n,rows,events
        rows=np.empty(n,np.uint32)
        events=np.empty(n,np.uint16)


def unpack_events(rows,events):
    return rows,(events>>1).astype(np.intp),1.-2.*(events&1)


def stream_promotion_events(model,x,y,protect):
    fn,deltas=promotion_kernel(model)
    size=4096
    probabilities,_=forecast_buffers(size)
    codes=np.empty((len(y),2),np.int32)
    rows=np.empty(size,np.uint32)
    events=np.empty(size,np.uint16)
    row_parts,event_parts=[],[]
    for start in range(0,len(y),size):
        targets=y[start:start+size]
        batch=slice(start,start+len(targets))
        batch_codes=codes[batch]
        p,_=forecasts(model,x[batch],buffers=(probabilities[:len(targets)],batch_codes))
        winners=p.argmax(1).astype(np.uint8)
        n,rows,events=promotion_batch(fn,deltas,p,batch_codes,targets,winners,protect,rows,events)
        row_parts.append(rows[:n]+start)
        event_parts.append(events[:n].copy())
    return codes,unpack_events(np.concatenate(row_parts),np.concatenate(event_parts))


def promotions(model,states,data,cost,protect, *, events=None):
    steps=PROMOTION_STEPS
    if events is None:
        p,codes,y,winners,_,_=data
        deltas=np.expm1(steps*STEP).astype('f')
        score=np.zeros((STATES*256,len(steps)))
        model.lib.discovery_promote(p.ctypes.data,states.ctypes.data,codes.ctypes.data,y.ctypes.data,
                                winners.ctypes.data,len(y),deltas.ctypes.data,len(deltas),
                                cost,int(protect),score.ctypes.data)
    else:
        assert cost==1.
        rows,indices,weights=events
        keys=states[rows].astype(np.intp)*(256*len(steps))+indices
        score=np.bincount(keys,weights,minlength=STATES*256*len(steps)).astype(np.float64,copy=False)
        score=score.reshape(-1,len(steps))
        score.cumsum(1,out=score)
    score-=1.5+.12*steps.astype(float)**2
    best=score.argmax(1)
    return steps[best],score[np.arange(len(best)),best]


def fit_fallback(previous,x,y,validation,*,broad=False,fit_only=False):
    v=batches(validation).reshape(-1,WIDTH)
    w=validation[:,WIDTH:].flatten()
    baseline=baseline_accuracy(previous,v,w)
    # Reuse contexts selected in either discovery experiment. Include copy evidence
    # and generic short-lag alternatives.
    specs=[(TRUST,mode,0) for mode in range(3)]
    specs += [(PAIR,k,0) for k in (2,3,5,6,9)]
    specs += [(LAG,k,0) for k in (1,2,3,5,6,9)]
    specs += [(RUN,0,8),(ALIGNED,10,0),(ALIGNED,32,0),(AGE,10,48),(AGE,32,16)]
    candidates=[]
    trials=0
    backbone=previous.model.pack(dense=True)
    print("Lossless packed baseline",len(pack_relations(previous.classes,previous.rules))+len(backbone),flush=True)
    for remove in ((),):
        base=DiscoveryRecall(previous.model,previous.classes,
                             [r for i,r in enumerate(previous.rules) if i not in remove])
        protect=2 if broad else 1
        train_codes,events=stream_promotion_events(base,x,y,protect)
        event_rows,indices,weights=events
        # The event kernel emits rows in order, including repeated rows.
        first=np.r_[True,event_rows[1:]!=event_rows[:-1]][:len(event_rows)]
        relevant=event_rows[first]
        local_rows=np.cumsum(first)-1
        train_rows=sample_rows(x,relevant)
        train_codes=train_codes[relevant]
        events=local_rows,indices,weights
        val=prepare(base,v,w)
        wrong=(val[1][:,1]>=0)&(val[1][:,1]!=w)
        if not wrong.any():
            continue
        wrong_rows=np.flatnonzero(wrong).astype(np.uint32)
        for op,arg,lim in specs:
            spec=(op|FALLBACK|(LOCAL_WITNESS if broad else PROTECTED),arg,lim)
            f=base.states(train_rows,spec,codes=train_codes)
            g=base.states(v,spec,codes=val[1])
            for cost in (1.,):
                weights,score=promotions(base,f,None,cost,protect,events=events)
                for cap in (48,96,160,240,384,640,960):
                    keep=top_positive(score,cap)
                    if not len(keep):
                        continue
                    grid=np.zeros_like(weights)
                    grid[keep]=weights[keep]
                    rule=Relation.from_grid(spec,grid.reshape(STATES,256))
                    wrong_acc,_=measure(base,rule,g,val,accuracy_only=True,rows=wrong_rows)
                    if wrong_acc<=baseline['wrong_copy']:
                        continue
                    if fit_only and candidates and wrong_acc<candidates[0][0][0]:
                        continue
                    # A protected promotion can neither displace a winning copy
                    # nor turn a losing copy into the winner.
                    right_acc=baseline['right_copy']
                    acc,bits=measure(base,rule,g,val)
                    if acc<baseline['all']:
                        continue
                    rank=wrong_acc,acc,-bits
                    if any(c[0]==rank for c in candidates):
                        continue
                    trials+=1
                    if len(candidates)>=8 and rank<=candidates[-1][0]:
                        continue
                    payload=pack_relations(base.classes,[*base.rules,rule])+backbone
                    if len(payload)>=100_000:
                        continue
                    rec=dict(removed=remove,rule=describe(spec),cost=cost,
                             entries=len(keep),bytes=len(payload),accuracy=float(acc),
                             wrong_accuracy=float(wrong_acc),right_accuracy=float(right_acc),
                             bits=float(bits))
                    candidates.append((rank,payload,rec))
                    candidates.sort(key=lambda c:c[0],reverse=True)
                    del candidates[8:]
                    print(rec,flush=True)
    return candidates,trials


def run(broad=False, *, dataset=None, fit_only=False):
    data,blocks,manifest=split() if dataset is None else dataset
    archive=json.loads((RESULTS/'discovery_trust.json').read_text())
    assert manifest['train']==archive['train'] and manifest['test']['sha256']==archive['test']
    previous=DiscoveryRecall.unpack(load('discovered_trust.bin',archive['selected']['sha256']))
    x,y=inputs(data,archive['trained_targets'])
    take=np.linspace(len(y)-500_000,len(y)-1,200_000,dtype=int)
    if broad:
        # In-sample for the frozen count tables. Hold-out validation still selects the rule.
        take=np.r_[np.linspace(0,len(y)-500_001,220_000,dtype=int),take]
    candidates,trials=fit_fallback(previous,sample_rows(x,take),y[take],blocks['validation'],broad=broad,fit_only=fit_only)
    if not candidates:
        print('No eligible validation candidate',flush=True)
        return
    _,payload,selected=candidates[0]
    variant='broad' if broad else 'guarded'
    if fit_only:
        checkpoint(f'discovered_fallback_{variant}.bin').write_bytes(payload)
        return
    models=dict(baseline=previous,fallback=DiscoveryRecall.unpack(payload))
    validation=evaluate(models,blocks['validation'])
    test=evaluate(models,blocks['test'])
    paired=timing(models,blocks['test'])
    assert test['baseline']['all']['correct']==archive['held_out']['trust']['all']['correct']
    assert test['baseline']['wrong_copy']['n']==archive['archived_transformer']['slices']['wrong_copy']['n']
    checkpoint(f'discovered_fallback_{variant}.bin').write_bytes(payload)
    result=dict(train=manifest['train'],test=manifest['test']['sha256'],
                trained_targets=archive['trained_targets'],
                selected=dict(selected,sha256=hashlib.sha256(payload).hexdigest()),
                shortlisted=[c[2] for c in candidates],passing_validation=trials,
                validation=validation,held_out=test,paired=paired,
                archived_transformer=archive['archived_transformer'])
    output(f'discovery_fallback_{variant}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(test,flush=True)
    print({k:v['median_ms'] for k,v in paired.items()},flush=True)
