"""Induce rules from training residuals and select a checkpoint on validation."""
import ctypes as ct
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from itertools import chain

import numpy as np

from march.chocolate.training.byte_workspace import sample_rows, scratch_array
from march.chocolate.training.compact_search import evaluate
from march.chocolate.training.equal_data import split, inputs, WIDTH
from march.chocolate.training.paths import RESULTS, checkpoint, output
from march.chocolate.training.recover_bench import load
from march.chocolate.adaptive import AdaptiveRecall
from march.chocolate.discovery import (AGE, ALIGNED, ALIGNED_PAIR, BEFORE, BY_CLASS, CLASSES, COPY, LAG, NAMES,
                             PAIR, RUN, STATES, STEP, DiscoveryRecall, NativeRule, Relation, pack_relations)
from march.chocolate.recall import Recall, stream_copies

LIMIT = 100_000
DEFAULT_WORKERS = min(8,os.cpu_count() or 1)


def byte_classes(data):
    """Agglomerate bytes with similar left and right conditional distributions."""
    count = np.zeros(65536,np.int64)
    for start in range(0,len(data)-1,262144):
        end=min(start+262144,len(data)-1)
        pair = data[start:end].astype(np.int32)*256 + data[start+1:end+1]
        count += np.bincount(pair,minlength=65536)
    count=count.reshape(256,256)
    membership = np.flatnonzero(count.sum(0)+count.sum(1)>0)
    groups = [[int(b)] for b in membership]
    profiles = np.hstack((count[membership],count.T[membership])).astype(float)
    # Hellinger distance between the two directional distributions.
    size = profiles.sum(1)
    profiles = np.sqrt(profiles/size[:,None])
    sim = profiles@profiles.T
    distance = np.maximum(0,1-sim)*(size[:,None]*size/(size[:,None]+size))
    np.fill_diagonal(distance,np.inf)
    active = np.ones(len(groups),bool)
    for _ in range(len(groups)-CLASSES):
        i,j = np.unravel_index(distance.argmin(),distance.shape)
        # Average linkage, weighted by occurrence counts.
        values=(distance[i]*size[i]+distance[j]*size[j])/(size[i]+size[j])
        groups[i].extend(groups[j])
        size[i]+=size[j]
        active[j]=False
        distance[i]=distance[:,i]=values
        distance[j]=distance[:,j]=np.inf
        distance[i,i]=np.inf
    labels=np.zeros(256,dtype=np.uint8)
    for group, i in enumerate(np.flatnonzero(active)):
        labels[groups[i]]=group
    return labels


def forecast_buffers(size):
    return scratch_array((size,256),np.float32),np.empty((size,2),np.int32)


def forecasts(model,x, *, score_map=map, buffers=None):
    x=np.ascontiguousarray(x)
    p,codes=forecast_buffers(len(x)) if buffers is None else buffers

    def score(i):
        rows=slice(i,i+4096)
        model.predict_proba(x[rows],codes=codes[rows],out=p[rows])

    for _ in score_map(score,range(0,len(x),4096)):
        pass
    return p,codes


def gradient(model,p,y,states,copy,spec,regularizer):
    if spec[0]&COPY:
        idx=np.flatnonzero(copy[:,1]>=0)
        symbols=copy[idx,1]
        key=model.classes[symbols] if spec[0]&BY_CLASS else symbols
        ids=states[idx].astype(np.int32)*256+key
        actual=np.bincount(ids,weights=symbols==y[idx],minlength=STATES*256).reshape(STATES,-1)
        expected=np.bincount(ids,weights=p[idx,symbols],minlength=STATES*256).reshape(STATES,-1)
    else:
        expected=np.zeros((STATES,256))
        model.lib.discovery_sum(p.ctypes.data,states.ctypes.data,len(p),expected.ctypes.data)
        actual=np.bincount(states.astype(np.int32)*256+y,minlength=STATES*256).reshape(STATES,-1)
    return (actual,expected,np.log((actual+regularizer)/(expected+regularizer)))


def top_positive(values, cap):
    # Zero and negative gains cannot enter either correction table.
    eligible=np.flatnonzero(values>0)
    return eligible[np.argsort(-values[eligible],kind='stable')[:cap]]


def proposal(spec,grad,cap,strength,*,score_only=False):
    actual,expected,log_ratio=grad
    weights=np.rint(log_ratio*(strength/STEP)).clip(-12,12).astype(np.int8)
    active=np.flatnonzero(weights)
    steps=weights.flat[active]*STEP
    gain=actual.flat[active]*steps-expected.flat[active]*np.expm1(steps)
    indices=top_positive(gain,cap)
    score=gain[indices].sum()
    if score_only:
        return score
    keep=active[indices]
    grid=np.zeros_like(weights)
    grid.flat[keep]=weights.flat[keep]
    return Relation.from_grid(spec,grid),score


def copy_examples(p,codes,y):
    rows=np.flatnonzero(codes[:,1]>=0)
    symbols=codes[rows,1]
    q=p[rows,symbols]
    p[rows,symbols]=-1
    try:
        other=p.argmax(1)[rows]
    finally:
        p[rows,symbols]=q
    top=p[rows,other]
    target_is_copy=y[rows]==symbols
    wins=target_is_copy.astype(int)-(y[rows]==other)
    return rows,symbols,q,top,wins,target_is_copy,symbols<other


def copy_outcomes(data, wrong_weight=1., *, score_map=map):
    return copy_outcomes_for_weights(data,(wrong_weight,),score_map=score_map)[wrong_weight]


def copy_outcomes_for_weights(data, wrong_weights, *, score_map=map):
    _,_,q,top,wins,hit,tie=data
    base=(q>top)|((q==top)&tie)
    factors=np.array([0,-8,-6,-4,-3,-2,-1,1,2,3,4,6,8])
    weighted_wins=[wins*np.where(hit,1.,weight) for weight in wrong_weights]
    scores=[scratch_array((len(factors),len(q)),np.float64) for _ in wrong_weights]

    def outcome(index):
        value=factors[index]
        scale=np.exp(value*STEP)
        changed=q*scale
        switched=((changed>top)|((changed==top)&tie)).astype(int)-base
        loss=np.log1p(q*(scale-1))-hit*value*STEP
        loss_cost=.14*loss
        for table,weight in zip(scores,weighted_wins,strict=True):
            table[index]=switched*weight-loss_cost

    for _ in score_map(outcome,range(len(factors))):
        pass
    return {weight:(factors,table) for weight,table in zip(wrong_weights,scores,strict=True)}


def copy_grid(data,states,classes,spec, *, penalty=.4, wrong_weight=1., outcomes=None):
    rows,symbols=data[:2]
    key=classes[symbols] if spec[0]&BY_CLASS else symbols
    group=states[rows].astype(np.int32)*256+key
    counts=np.bincount(group,minlength=STATES*256)
    occupied=np.flatnonzero(counts)
    compact=np.empty(STATES*256,dtype=np.intp)
    compact[occupied]=np.arange(len(occupied))
    group=compact[group]
    factors,scores=copy_outcomes(data,wrong_weight) if outcomes is None else outcomes
    outcome=np.array([np.bincount(group,score,minlength=len(occupied))-penalty*(value*STEP)**2
                      for value,score in zip(factors,scores,strict=True)])
    best=outcome.argmax(0)
    weights=np.zeros(STATES*256,dtype=factors.dtype)
    gains=np.zeros(STATES*256)
    weights[occupied]=factors[best]
    gains[occupied]=outcome[best,np.arange(len(best))]
    return weights,gains


def copy_relation(spec, weights, gains, cap):
    keep=top_positive(gains,cap)
    grid=np.zeros_like(weights)
    grid[keep]=weights[keep]
    return Relation.from_grid(spec,grid.reshape(STATES,256)),gains[keep].sum()


def copy_assessment(p,codes,y,winners,runners):
    rows=np.arange(len(y))
    symbols=codes[:,1]
    alternatives=np.where(symbols==winners,runners,winners)
    scores=np.column_stack((p[rows,symbols],p[rows,alternatives],p[rows,y]))
    return scores,alternatives


def measured_update(model,rule,states,p,copy,y,winners,losses,runners, *, packed=None, rows=None):
    ends=np.r_[0,rule.lengths.cumsum()].astype(np.uint16)
    delta=np.expm1(rule.weights*STEP).astype('f')
    native=NativeRule(*rule.spec,ends.ctypes.data,rule.symbols.ctypes.data,delta.ctypes.data)
    totals=np.zeros(2)
    loss_buffer=None if losses is None else losses.ctypes.data
    if rows is not None:
        model.lib.discovery_assess_subset(
            p.ctypes.data,states.ctypes.data,copy.ctypes.data,y.ctypes.data,
            winners.ctypes.data,loss_buffer,len(rows),ct.byref(native),
            totals.ctypes.data,rows.ctypes.data)
        return totals/len(rows)
    if packed is not None and rule.spec[0]&COPY:
        p,runners=packed
        assess=model.lib.discovery_assess_copy
    else:
        assess=model.lib.discovery_assess
    assess(p.ctypes.data,states.ctypes.data,copy.ctypes.data,model.classes.ctypes.data,y.ctypes.data,
           winners.ctypes.data,loss_buffer,runners.ctypes.data,len(y),ct.byref(native),totals.ctypes.data)
    return totals/len(y)


def describe(spec):
    op,arg,limit=spec
    return dict(operation=NAMES[op&7],argument=arg,limit=limit,
                copy_only=bool(op&COPY),copy_class=bool(op&BY_CLASS))


def ordered_scores(function, candidates, *, executor, workers):
    # Batch executor submissions and retain the input order for stable ties.
    size=max(1,(len(candidates)+4*workers-1)//(4*workers))
    chunks=[candidates[i:i+size] for i in range(0,len(candidates),size)]

    def score_chunk(chunk):
        return [function(candidate) for candidate in chunk]

    return chain.from_iterable(executor.map(score_chunk,chunks))


@contextmanager
def scoring_map(workers):
    if type(workers) is not int or workers<1:
        raise ValueError('structural search needs a positive number of workers')
    if workers==1:
        yield map
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            yield partial(ordered_scores,executor=executor,workers=workers)


def _discover(adaptive,classes,x,y,v,w,score_map, *, depth=6,accuracy_reward=1.,aligned_pairs=False,hashed_pairs=False):
    model=DiscoveryRecall(adaptive,classes,())
    sample=np.linspace(0,len(x)-1,min(32000,len(x)),dtype=int)
    u,t=x[sample],y[sample]
    p,c=forecasts(model,u,score_map=score_map)
    freq=np.bincount(u[:,-1],minlength=256)
    specs=[(LAG,lag,0) for lag in range(1,x.shape[1]+1)]
    specs.extend((op,int(anchor),span) for anchor in np.flatnonzero(freq>=22)
                 for op,span in ((AGE,16),(AGE,48),(ALIGNED,0)))
    specs.extend((PAIR,lag,0) for lag in range(2,25) if lag<=x.shape[1])
    if hashed_pairs:
        specs.extend((PAIR,lag,1) for lag in range(2,min(16,x.shape[1])+1))
    specs.extend(((RUN,0,8),(BEFORE,0,0)))
    if aligned_pairs:
        specs.extend((ALIGNED_PAIR,int(anchor),0) for anchor in np.flatnonzero(freq>=22))
    specs += [(op|flag,arg,lim) for op,arg,lim in specs if op!=LAG or arg<=16
              for flag in (COPY,COPY|BY_CLASS)]

    def state_spec(spec):
        return spec[0]&7,spec[1],spec[2]

    groups={}
    for spec in specs:
        groups.setdefault(state_spec(spec),[]).append(spec)

    def screen(key):
        states=model.states(u,key)
        return [(spec,float(proposal(spec,gradient(model,p,t,states,c,spec,4),160,1,score_only=True)))
                for spec in groups[key]]

    scores=dict(chain.from_iterable(score_map(screen,list(groups))))
    screened={spec:scores[spec] for spec in specs}
    pool=[]
    # Give each operator a chance to contribute, including lower-cost fixed lags.
    for op in sorted({r[0] for r in specs}):
        for s in sorted((s for s in specs if s[0]==op),key=screened.get,reverse=True)[:6]:
            pool.append(s)
    # Use complete validation packs, spread across all validation files.
    xp=np.ascontiguousarray(x)
    vp=np.ascontiguousarray(v)
    w=np.ascontiguousarray(w)

    def relation_states(spec):
        return model.states(xp,spec),model.states(vp,spec)

    keys=list(dict.fromkeys(map(state_spec,pool)))
    states=dict(zip(keys,score_map(relation_states,keys),strict=True))
    # The indexed model removes the legacy float gate before serialization.
    backbone=model.model.pack()
    training_buffers=forecast_buffers(len(xp))
    validation_buffers=forecast_buffers(len(vp))
    rules=[]
    records=[]
    for stage in range(depth):
        p,c=forecasts(model,xp,score_map=score_map,buffers=training_buffers)
        q,k=forecasts(model,vp,score_map=score_map,buffers=validation_buffers)
        winners=np.empty(len(w),np.uint8)
        losses=np.empty(len(w),np.float32)
        runners=np.empty(len(w),np.uint8)

        def baseline(start):
            rows=slice(start,start+4096)
            part=q[rows]
            winners[rows]=part.argmax(1)
            model.lib.discovery_baseline(part.ctypes.data,w[rows].ctypes.data,winners[rows].ctypes.data,
                                         len(part),losses[rows].ctypes.data,runners[rows].ctypes.data)

        for _ in score_map(baseline,range(0,len(w),4096)):
            pass
        packed=copy_assessment(q,k,w,winners,runners)
        copy_data=copy_examples(p,c,y)
        outcomes=copy_outcomes(copy_data,score_map=score_map)

        def score(spec):
            candidates=[]
            f,g=states[state_spec(spec)]
            if spec[0]&COPY:
                z,gains=copy_grid(copy_data,f,model.classes,spec,outcomes=outcomes)
            else:
                grad=gradient(model,p,y,f,c,spec,9)
            for cap,mult in ((96,.7),(224,1.)):
                if spec[0]&COPY:
                    rel,potential=copy_relation(spec,z,gains,cap)
                else:
                    rel,potential=proposal(spec,grad,cap,mult)
                if not potential:
                    continue
                acc,bits=measured_update(model,rel,g,q,k,w,winners,losses,runners,packed=packed)
                candidates.append((float(accuracy_reward*acc-bits*.12),float(acc),float(bits),rel))
            return candidates

        selected={r.spec for r in rules}
        available=[spec for spec in pool if spec not in selected]
        candidates=list(chain.from_iterable(score_map(score,available)))
        candidates.sort(key=lambda r:r[0],reverse=True)
        for _,acc,bits,rule in candidates:
            payload=pack_relations(model.classes,[*rules,rule])+backbone
            if len(payload)>=LIMIT:
                continue
            model=DiscoveryRecall(adaptive,classes,[*rules,rule])
            rules.append(rule)
            record=dict(rule=describe(rule.spec),entries=len(rule.symbols),
                        bytes=len(payload),accuracy=acc,bits=bits)
            records.append(record)
            print(record,flush=True)
            yield model,payload,records.copy(),screened
            break
        else:
            break


def refit(x,y,teacher,stop,budget, *, stream=None):
    recall=Recall(WIDTH,budget)
    order=list(range(WIDTH-1,WIDTH-6,-1))
    shares=(9,23,30,24,14)
    if stream is None:
        weights=np.empty(stop,np.uint8)
        for i in range(0,stop,4096):
            batch=slice(i,min(i+4096,stop))
            codes=np.empty((len(y[batch]),2),np.int32)
            teacher.predict_proba(x[batch],codes=codes)
            weights[batch]=np.where(codes[:,1]==y[batch],1,3)
        recall.fit_tables(x[:stop],y[:stop],order,shares,weight_step=4,example_weights=weights)
    else:
        copies=stream_copies(stream[:stop+WIDTH-1],WIDTH)
        weights=1+2*(copies!=y[:stop]).astype(np.uint8)
        recall.fit_stream(stream[:stop+WIDTH],order,shares,weight_step=4,example_weights=weights)
    model=AdaptiveRecall(recall)
    model.fit_gate(model.evidence(x[stop:],y[stop:]),accuracy_bonus=16)
    return model


def run(*, dataset=None, profiles=('frozen','broader'), workers=DEFAULT_WORKERS, validation_batch_blocks=16):
    data,blocks,manifest=split() if dataset is None else dataset
    assert manifest==json.loads((RESULTS/'equal_split.json').read_text())
    old=json.loads((RESULTS/'recover_results.json').read_text())
    assert old['test']==manifest['test']['sha256'] and old['train']==manifest['train']
    cfg=old['selected']['adaptive']
    adaptive=AdaptiveRecall.unpack(load(cfg['checkpoint'],cfg['sha256']))
    x,y=inputs(data,old['trained_targets'])
    classes=byte_classes(data[:-WIDTH])
    validation=blocks['validation']
    windows=np.lib.stride_tricks.sliding_window_view(validation[::2,:-1],WIDTH,axis=1)
    v=scratch_array(windows.shape,windows.dtype)
    v[:]=windows
    v=v.reshape(-1,WIDTH)
    w=validation[::2,WIDTH:].flatten()
    runs=[]
    chosen=None
    with scoring_map(workers) as score_map:
        validate=partial(evaluate,blocks=validation,score_map=score_map,batch_blocks=validation_batch_blocks)
        for profile in profiles:
            if profile=='frozen':
                backbone,stop=adaptive,len(y)-500000
            else:
                stop=len(y)-1500000
                backbone=refit(x,y,None,stop,245000,stream=data)
            idx=np.linspace(stop,len(y)-1,144000,dtype=int)
            print(profile,'validation baseline',validate(backbone),flush=True)
            models=_discover(backbone,classes,sample_rows(x,idx),y[idx],v,w,score_map)
            for model,payload,rules,screened in models:
                metric=validate(model)
                record=dict(profile=profile,validation=metric,rules=rules,bytes=len(payload))
                runs.append(record)
                print(profile,metric,flush=True)
                score=metric['accuracy'],-metric['bits']
                if chosen is None or score>chosen[0]:
                    chosen=score,payload,record,screened
    if chosen is None:
        raise RuntimeError('No model fit the checkpoint limit')
    _,payload,record,screened=chosen
    checkpoint('discovered.bin').write_bytes(payload)
    result=dict(train=manifest['train'],validation=manifest['validation']['sha256'],
                trained_targets=len(y),selected=dict(record,sha256=hashlib.sha256(payload).hexdigest()),
                classes=[np.flatnonzero(classes==i).tolist() for i in range(CLASSES)],runs=runs,
                screening=[dict(describe(spec),gain=score) for spec,score in
                           sorted(screened.items(),key=lambda pair:-pair[1])])
    output('discovery_search.json').write_text(json.dumps(result,indent=2)+'\n')
