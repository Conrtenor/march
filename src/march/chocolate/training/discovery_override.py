"""Fit conditional arithmetic overrides and freeze them before replaying the shared test."""
import ctypes as ct
import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, replace
from time import perf_counter

import numpy as np

from march.chocolate.training.byte_workspace import sample_rows
from march.chocolate.training.discover_fit import forecasts
from march.chocolate.training.discovery_trust import evaluate
from march.chocolate.training.equal_data import WIDTH, split
from march.chocolate.training.equal_eval import file_counts
from march.chocolate.training.compact_bench import independent
from march.chocolate.training.paths import RESULTS, checkpoint, output
from march.chocolate.training.recover_bench import load
from march.chocolate.training.residual_bench import batches, timing
from march.chocolate.discovery import DiscoveryRecall
from march.chocolate.override import NativeSeries, OverrideRecall, SeriesRule
from march.chocolate.recall import stream_copies


def series_seeds(stream, lib=None):
    if lib is not None:
        counts=Counter()
        data=np.frombuffer(stream,np.uint8)
        fn=lib.series_seed_events
        size,ptr=ct.c_size_t,ct.c_void_p
        fn.argtypes=[ptr,size,ct.c_int,ptr,size]
        fn.restype=size
        for radix in (10,16):
            out=np.empty(max(16,len(data)//256),np.uint64)
            while True:
                n=fn(data.ctypes.data,len(data),radix,out.ctypes.data,len(out))
                if n==size(-1).value:
                    raise MemoryError('arithmetic seed table')
                if n<=len(out):
                    break
                out=np.empty(n,np.uint64)
            for tag in out[:n].tolist():
                pos,width,digits,step=tag>>16,(tag>>12)&15,(tag>>8)&15,(tag&255)-16
                counts[stream[pos-width:pos],radix,digits,step]+=1
        return counts
    counts=Counter()
    for radix,regex in [(10,rb'[0-9]+'),(16,rb'[0-9a-fA-F]+')]:
        last={}
        for match in re.finditer(regex,stream):
            token=match[0]
            digits=len(token)
            pos=match.start()
            if pos<8 or digits>6:
                continue
            value=int(token,radix)
            for size in (2,4,5,6,8):
                marker=stream[pos-size:pos]
                key=marker,digits
                old=last.get(key)
                step=value-old[0] if old else 0
                if old and pos-old[1]<=105 and 0<abs(step)<=16 and old[2]==step:
                    counts[marker,radix,digits,step]+=1
                last[key]=(value,pos,step)
    return counts


@dataclass
class Sample:
    stream: np.ndarray
    top_copy: np.ndarray
    oracle: dict

    def __post_init__(self):
        self.text=self.stream.tobytes()
        self.starts={}

    def positions(self,marker,offset):
        if marker not in self.starts:
            expression=re.escape(marker)
            if any(marker[:i]==marker[-i:] for i in range(1,len(marker))):
                expression=rb'(?='+expression+rb')'
            matches=re.finditer(expression,self.text)
            starts=np.fromiter((m.start()+len(marker) for m in matches),dtype=np.uint32)
            self.starts[marker]=starts
        positions=self.starts[marker]+offset
        positions=positions[(positions>=WIDTH)&(positions<len(self.stream))]
        return positions[self.top_copy[positions]>=0]


def sample(base,data=None,blocks=None):
    if data is not None:
        stream=data
        starts=np.arange(WIDTH,len(data),dtype=np.uint32)
        rows=np.lib.stride_tricks.sliding_window_view(data[:-1],WIDTH)
    else:
        stream=blocks.ravel()
        starts=(np.arange(len(blocks))[:,None]*blocks.shape[1]+
                np.arange(WIDTH,blocks.shape[1])).ravel()
        rows=batches(blocks).reshape(-1,WIDTH)
    copy=np.full(len(stream),-1,np.int16)
    counts=Counter()
    for i in range(0,len(rows),4096):
        part=rows[i:i+4096]
        codes=np.empty((len(part),2),np.int32)
        p=base.predict_proba(part,codes=codes)
        where=starts[i:i+len(part)]
        won=(codes[:,1]==p.argmax(1))
        copy[where[won]]=codes[won,1]
        true=stream[where]
        missed=won&(codes[:,1]!=true)
        counts['wrong_first']+=int(missed.sum())
        counts['correct_first']+=int((won&~missed).sum())
        p[np.arange(len(part)),codes[:,1]]=-1
        counts['runner_up_correct_on_wrong_first']+=int((missed&(p.argmax(1)==true)).sum())
    return Sample(stream,copy,dict(counts))


def events(fn,rule,sample,positions):
    field=NativeSeries.from_buffer_copy(rule.pack())
    pred=np.empty(len(positions),np.int16)
    fn(sample.stream.ctypes.data,WIDTH,positions.ctypes.data,sample.top_copy.ctypes.data,
       len(pred),ct.byref(field),pred.ctypes.data)
    fired=pred>=0
    ids=positions[fired]
    return ids, pred[fired]


def series_kernel(base):
    fn=base.lib.series_events
    ptr=ct.c_void_p
    fn.argtypes=[ptr,ct.c_int,ptr,ptr,ct.c_size_t,ct.POINTER(NativeSeries),ptr]
    fn.restype=None
    return fn


def rule_support(rule, sample, ids, pred):
    hit=sample.stream[ids]==pred
    hits=int(hit.sum())
    if hits<16:
        return None
    copies=sample.top_copy[ids]
    harms=sample.stream[ids]==copies
    if hits>=.98*len(ids) and not harms.any():
        return rule,hits,len(ids)

    fired=np.bincount(copies,minlength=256)
    fixes=np.bincount(copies[hit],minlength=256)
    spoiled=np.bincount(copies[harms],minlength=256)
    safe=(spoiled==0)&(fixes>=12)&(fixes>=.99*fired)
    mask=sum(1<<i for i,c in enumerate(b'0123456789ABCDEFabcdef') if safe[c])
    if mask:
        return replace(rule,copy_mask=mask),int(fixes[safe].sum()),int(fired[safe].sum())
    return None


def score_possible_copies(base,train,events_by_rule):
    if not events_by_rule:
        return
    possible=np.unique(np.concatenate([ids for _,ids,_,_ in events_by_rule]))
    windows=np.lib.stride_tricks.sliding_window_view(train.stream[:-1],WIDTH)
    p,codes=forecasts(base,sample_rows(windows,possible-WIDTH))
    assert np.array_equal(codes[:,1],train.top_copy[possible])
    first=np.zeros(len(train.stream),bool)
    first[possible]=p.argmax(1)==codes[:,1]
    for rule,ids,pred,val_pos in events_by_rule:
        won=first[ids]
        yield rule,ids[won],pred[won],val_pos


def fit(base,train,val,seeds, *, sparse=False):
    fn=series_kernel(base)
    possible=[]
    screened=0
    # Mine growing or descending fields with repeated training support. Restrict
    # overrides to rules with no displaced correct copies on fit or validation.
    for (marker,radix,digits,step),support in seeds.most_common(180):
        if support<40:
            continue
        for offset in range(digits):
            positions=train.positions(marker,offset)
            val_pos=val.positions(marker,offset)
            if not len(val_pos):
                continue
            for evidence in (2,3,4):
                for upper in range(1+(radix==16)):
                    for copy_filter in (0,1,2,3):
                        rule=SeriesRule(marker,radix,digits,offset,evidence,upper,copy_filter,step)
                        screened+=1
                        if sparse:
                            vi,vp=events(fn,rule,val,val_pos)
                            if (val.stream[vi]==vp).sum()<3:
                                continue
                        ids,pred=events(fn,rule,train,positions)
                        if (train.stream[ids]==pred).sum()>=16:
                            possible.append((rule,ids,pred,val_pos))
    candidates=score_possible_copies(base,train,possible) if sparse else possible
    options=[]
    for rule,ids,pred,val_pos in candidates:
        supported=rule_support(rule,train,ids,pred)
        if supported is None:
            continue
        rule,hits,fires=supported
        vi,vp=events(fn,rule,val,val_pos)
        if len(vi)>=3 and np.all(val.stream[vi]==vp):
            options.append((rule,vi,hits,fires))
    selected=[]
    seen=set()
    limit=(99999-len(base.pack(dense=True))-6)//ct.sizeof(NativeSeries)
    while options and len(selected)<limit:
        # Reward coverage on different validation rows. Prefer additional
        # evidence when two rules produce exactly the same validation wins.
        def rank(item):
            rule,ids,hits,fires=item
            return (sum(int(i) not in seen for i in ids),hits/fires,rule.evidence,hits)
        best=max(options,key=rank)
        if rank(best)[0]==0:
            break
        rule,ids,hits,fires=best
        selected.append(rule)
        seen.update(map(int,ids))
        options=[item for item in options if item[0]!=rule]
    return selected,dict(hypotheses=screened,unique_validation_fixes=len(seen))


def run(*, dataset=None, fit_only=False):
    data,blocks,manifest=split() if dataset is None else dataset
    archive=json.loads((RESULTS/'discovery_fallback_broad.json').read_text())
    assert manifest['train']==archive['train'] and manifest['test']['sha256']==archive['test']
    raw=load('discovered_fallback_broad.bin',archive['selected']['sha256'])
    base=DiscoveryRecall.unpack(raw)
    started=perf_counter()
    seeds=series_seeds(data[:8_000_000].tobytes(),base.lib)
    mined=perf_counter()
    val=sample(base,blocks=blocks['validation'])
    if fit_only:
        copies=np.full(len(data),-1,np.int16)
        copies[WIDTH:]=stream_copies(data[:-1],WIDTH)
        train=Sample(data,copies,{})
    else:
        train=sample(base,data=data)
    print('training and validation opportunities',train.oracle,val.oracle,flush=True)
    observed=perf_counter()
    rules,search=fit(base,train,val,seeds,sparse=fit_only)
    print('selected',search,rules,flush=True)
    candidate=OverrideRecall(base,rules)
    payload=candidate.pack()
    assert len(payload)<100_000
    checkpoint('discovered_override.bin').write_bytes(payload)
    finished=perf_counter()
    if fit_only:
        return
    candidate=OverrideRecall.unpack(payload)
    models=dict(baseline=base,override=candidate)
    results={}
    transitions={}
    file_stats={}
    test_files=[path for path,blocks_in_file in file_counts(manifest) for _ in range(blocks_in_file)]
    for name in ('validation','test'):
        results[name]=evaluate(models,blocks[name])
        tally=Counter()
        for i,(x,y) in enumerate(zip(batches(blocks[name]),blocks[name][:,WIDTH:],strict=True)):
            codes=np.empty((len(y),2),np.int32)
            p=base.predict_proba(x,codes=codes)
            q=candidate.predict_proba(x)
            np.testing.assert_allclose(q.sum(1),p.sum(1),atol=4e-7)
            np.testing.assert_allclose(q.sum(1),1,atol=2e-5)
            before=p.argmax(1)
            after=q.argmax(1)
            copied=before==codes[:,1]
            wrong=copied&(before!=y)
            changed=before!=after
            assert not np.any(changed&~copied)
            if name=='test':
                file_stats.setdefault(test_files[i],Counter()).update(
                    fixed=int((changed&(after==y)).sum()),lost=int((changed&(before==y)).sum()),
                    overrides=int(changed.sum()))
            tally['wrong_first']+=int(wrong.sum())
            tally['right_first']+=int((copied&~wrong).sum())
            tally['overrides']+=int(changed.sum())
            tally['fixed']+=int((changed&(after==y)).sum())
            tally['lost_correct']+=int((changed&(before==y)).sum())
            tally['changed_to_other_error']+=int((changed&(before!=y)&(after!=y)).sum())
        transitions[name]=dict(tally)
    assert results['test']['baseline']==archive['held_out']['fallback']
    assert transitions['validation']['fixed']==search['unique_validation_fixes']
    paired=timing(models,blocks['test'])
    shuffled=independent(models,blocks['validation'])
    result=dict(train=manifest['train'],test=archive['test'],trained_targets=archive['trained_targets'],
                predecessor_sha256=archive['selected']['sha256'],bytes=len(payload),
                sha256=hashlib.sha256(payload).hexdigest(),array_bytes=candidate.array_bytes,rules=[dict(asdict(r),marker=r.marker.hex()) for r in rules],
                search=search,oracle=dict(train=train.oracle,validation=val.oracle),
                incremental_fit_s=dict(mining=mined-started,baseline_scoring=observed-mined,
                                       rule_selection_and_packing=finished-observed,total=finished-started),
                metrics=results,transitions=transitions,paired=paired,files=file_stats,
                shuffled_validation=shuffled,
                archived_transformer=archive['archived_transformer'])
    output('discovery_override.json').write_text(json.dumps(result,indent=2)+'\n')
    print(transitions,results['test']['override'],{k:v['median_ms'] for k,v in paired.items()},flush=True)
