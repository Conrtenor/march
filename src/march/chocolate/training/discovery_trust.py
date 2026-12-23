"""Train and benchmark a small copy-confidence correction."""
import hashlib
import json

import numpy as np

from march.chocolate.training.byte_workspace import sample_rows
from march.chocolate.training.discover_fit import (copy_assessment, copy_examples, copy_grid, copy_outcomes_for_weights,
                                     copy_relation, describe, forecast_buffers, forecasts,
                                     measured_update, proposal)
from march.chocolate.training.equal_data import WIDTH, inputs, split
from march.chocolate.training.paths import RESULTS, checkpoint, output
from march.chocolate.training.recover_bench import load, stats
from march.chocolate.training.discovery_bench import count
from march.chocolate.training.residual_bench import batches, timing
from march.chocolate.discovery import BY_CLASS, COPY, STATES, TRUST, DiscoveryRecall, pack_relations


def prepare(model,x,y, *, buffers=None):
    p,codes=forecasts(model,x,buffers=buffers)
    winner=p.argmax(1).astype(np.uint8)
    losses=np.empty(len(y),np.float32)
    runner=np.empty(len(y),np.uint8)
    model.lib.discovery_baseline(p.ctypes.data,y.ctypes.data,winner.ctypes.data,len(y),
                                 losses.ctypes.data,runner.ctypes.data)
    return p,codes,y,winner,losses,runner


def measure(model,rule,states,data, *, accuracy_only=False, packed=None, rows=None):
    p,codes,y,winner,losses,runner=data
    return measured_update(model,rule,states,p,codes,y,winner,None if accuracy_only else losses,runner,
                           packed=packed,rows=rows)


def evaluate(models,blocks):
    totals={name:np.zeros((3,4)) for name in models}
    for rows,y in zip(batches(blocks),blocks[:,WIDTH:],strict=True):
        codes=np.empty((len(y),2),np.int32)
        p=models['baseline'].predict_proba(rows,codes=codes)
        wrong=(codes[:,1]>=0)&(codes[:,1]!=y)
        right=codes[:,1]==y
        for name,model in models.items():
            outcomes=count(p if name=='baseline' else model.predict_proba(rows),y)
            totals[name] += [outcomes.sum(0),outcomes[wrong].sum(0),outcomes[right].sum(0)]
    return {k:dict(zip(('all','wrong_copy','right_copy'),map(stats,v),strict=True))
            for k,v in totals.items()}


def baseline_accuracy(model,windows,targets):
    """Count only the top-byte metrics used in candidate eligibility."""
    hits=np.zeros(3,np.int64)
    totals=np.zeros_like(hits)
    for start in range(0,len(targets),4096):
        rows=windows[start:start+4096]
        y=targets[start:start+4096]
        codes=np.empty((len(y),2),np.int32)
        correct=model.predict_proba(rows,codes=codes).argmax(1)==y
        right=codes[:,1]==y
        wrong=(codes[:,1]>=0)&~right
        hits+=(correct.sum(),(correct&wrong).sum(),(correct&right).sum())
        totals+=(len(y),wrong.sum(),right.sum())
    return dict(zip(('all','wrong_copy','right_copy'),hits/np.maximum(totals,1),strict=True))


def confidence_evidence(model,x,y):
    size=4096
    probabilities,codes=forecast_buffers(size)
    states=np.empty((3,len(y)),np.uint16)
    expected=np.zeros((3,STATES,256))
    evidence=[]
    for start in range(0,len(y),size):
        batch=slice(start,start+size)
        targets=y[batch]
        buffers=probabilities[:len(targets)],codes[:len(targets)]
        p,c=forecasts(model,x[batch],buffers=buffers)
        rows,*scores=copy_examples(p,c,targets)
        evidence.append((rows+start,*scores))
        for mode in range(3):
            groups=model.states(x[batch],(TRUST,mode,0),codes=c)
            states[mode,batch]=groups
            # Keep the native sum in original row order across batches.
            model.lib.discovery_sum(p.ctypes.data,groups.ctypes.data,len(targets),
                                    expected[mode].ctypes.data)
    gradients=[]
    for groups,prior in zip(states,expected,strict=True):
        actual=np.bincount(groups.astype(np.int32)*256+y,minlength=STATES*256).reshape(STATES,256)
        gradients.append((actual,prior,np.log((actual+9)/(prior+9))))
    return states,gradients,tuple(np.concatenate(parts) for parts in zip(*evidence,strict=True))


def fit_confidence(baseline,x,y,validation,*,fit_only=False):
    v=batches(validation).reshape(-1,WIDTH)
    w=validation[:,WIDTH:].flatten()
    minimum=baseline_accuracy(baseline,v,w)['all']-.00025
    backbone=baseline.model.pack()
    trials=[]
    best=None
    validation_buffers=forecast_buffers(len(v))
    for keep in dict.fromkeys(min(k,len(baseline.rules)) for k in (4,5,6)):
        base=DiscoveryRecall(baseline.model,baseline.classes,baseline.rules[:keep])
        train_states,gradients,evidence=confidence_evidence(base,x,y)
        values=prepare(base,v,w,buffers=validation_buffers)
        wrong=(values[1][:,1]>=0)&(values[1][:,1]!=w)
        if not wrong.any():
            continue
        outcomes=copy_outcomes_for_weights(evidence,(1.,1.15,1.3))
        wrong_rows=np.flatnonzero(wrong).astype(np.uint32)
        bad=(None, *(a[wrong] for a in values[1:]))
        packed=copy_assessment(*values[:4],values[-1])
        packed_wrong=tuple(a[wrong] for a in packed)
        for mode in range(3):
            train=train_states[mode]
            valid=base.states(v,(TRUST,mode,0),codes=values[1])
            wrong_states=valid[wrong]
            for flag in (0,COPY,COPY|BY_CLASS):
                spec=(TRUST|flag,mode,0)
                if flag:
                    options=[(strength,copy_grid(evidence,train,base.classes,spec,
                                                 penalty=1.,outcomes=outcomes[strength]))
                             for strength in outcomes]
                else:
                    grad=gradients[mode]
                    options=[(.8,None),(1.2,None)]

                def wrong_accuracy(rule):
                    if flag:
                        return measure(base,rule,wrong_states,bad,accuracy_only=True,packed=packed_wrong)[0]
                    return measure(base,rule,valid,values,accuracy_only=True,rows=wrong_rows)[0]

                for strength,table in options:
                    for cap in (32,64,128,224,360):
                        if table is None:
                            rule,_=proposal(spec,grad,cap,strength)
                        else:
                            weights,gains=table
                            rule,_=copy_relation(spec,weights,gains,cap)
                        if not len(rule.symbols):
                            continue
                        if fit_only:
                            wrong_acc=wrong_accuracy(rule)
                            if best is not None and wrong_acc<best[0][0]:
                                continue
                            acc,bits=measure(base,rule,valid,values,packed=packed)
                            if acc<minimum or (best is not None and (wrong_acc,acc,-bits)<=best[0]):
                                continue
                        prefix=pack_relations(base.classes,[*base.rules,rule])
                        size=len(prefix)+len(backbone)
                        if size>=100_000:
                            continue
                        if not fit_only:
                            acc,bits=measure(base,rule,valid,values,packed=packed)
                            wrong_acc=wrong_accuracy(rule)
                        row=dict(kept=keep,rule=describe(spec),strength=strength,cap=cap,
                                 entries=len(rule.symbols),bytes=size,accuracy=float(acc),
                                 bits=float(bits),wrong_accuracy=float(wrong_acc))
                        trials.append(row)
                        if acc>=minimum:
                            rank=(wrong_acc,acc,-bits)
                            if best is None or rank>best[0]:
                                best=(rank,prefix+backbone,row)
                                print(row,flush=True)
        outcomes.clear()
    return best,trials


def run(*, dataset=None, fit_only=False):
    data,blocks,manifest=split() if dataset is None else dataset
    archived=json.loads((RESULTS/'discovery_results.json').read_text())
    assert manifest['train']==archived['train'] and manifest['test']['sha256']==archived['test']
    baseline=DiscoveryRecall.unpack(load('discovered.bin',archived['selected']['sha256']))
    x,y=inputs(data,archived['trained_targets'])
    ids=np.linspace(len(y)-500_000,len(y)-1,210_000,dtype=int)
    best,trials=fit_confidence(baseline,sample_rows(x,ids),y[ids],blocks['validation'],fit_only=fit_only)
    if best is None:
        raise RuntimeError('No candidate preserved validation accuracy under the storage cap')
    _,payload,record=best
    if fit_only:
        checkpoint('discovered_trust.bin').write_bytes(payload)
        return
    model=DiscoveryRecall.unpack(payload)
    models=dict(baseline=baseline,trust=model)
    validation=evaluate(models,blocks['validation'])
    test=evaluate(models,blocks['test'])
    timings=timing(models,blocks['test'])
    assert test['baseline']['wrong_copy']['n']==archived['archived_transformer']['slices']['wrong_copy']['n']
    assert test['baseline']['all']['correct']==archived['discovery']['slices']['all']['correct']
    checkpoint('discovered_trust.bin').write_bytes(payload)
    result=dict(train=manifest['train'],test=manifest['test']['sha256'],
                trained_targets=len(inputs(data,archived['trained_targets'])[1]),
                selected=dict(record,sha256=hashlib.sha256(payload).hexdigest()),trials=trials,
                validation=validation,held_out=test,paired=timings,
                archived_transformer=archived['archived_transformer'])
    output('discovery_trust.json').write_text(json.dumps(result,indent=2)+'\n')
    print(test,flush=True)
    print({name:v['median_ms'] for name,v in timings.items()},flush=True)
