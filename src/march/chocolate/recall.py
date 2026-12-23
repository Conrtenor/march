"""Persistent position selection, information-budgeted tables and long-range recall."""
import ctypes as ct
from march.chocolate._paths import kernel_path
import struct

import numpy as np
from march.chocolate.byte_tables import byte_array, merge
from march.chocolate._order import _order


class Relationships:
    """Accumulate reciprocal-rank evidence, retaining offsets across prefix updates."""
    def __init__(self, width):
        self.scores = np.zeros(width, dtype=np.float32)

    def observe(self, order):
        for rank, col in enumerate(order,1):
            self.scores[col] += 1/rank

    def select(self, depth):
        return [int(i) for i in np.argsort(-self.scores,kind='stable')[:depth]
                if self.scores[i]>0]


class Level(ct.Structure):
    _fields_ = [('column',ct.c_uint32),('size',ct.c_uint32)] + [
        (name,ct.c_void_p) for name in ('keys','ends','symbols','weights')]


def _native():
    fn = ct.CDLL(str(kernel_path('recall_kernel.so'))).recall_predict
    fn.argtypes = [ct.POINTER(Level),ct.c_size_t,ct.c_void_p,ct.c_void_p,
                   ct.c_int,ct.c_int,ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_void_p]
    fn.restype = None
    return fn


def stream_copies(stream, width):
    """Return the retrieved symbol for every consecutive window in a byte stream."""
    data = np.ascontiguousarray(byte_array(stream), dtype=np.uint8)
    if data.ndim != 1 or not 2 <= width <= 1024 or not width <= len(data) < 1_000_000_000:
        raise ValueError('invalid stream or recall width')
    out = np.empty(len(data)-width+1, np.int16)
    fn = ct.CDLL(str(kernel_path('recall_kernel.so'))).recall_stream_copies
    fn.argtypes = [ct.c_void_p,ct.c_size_t,ct.c_int,ct.c_void_p]
    fn.restype = None
    fn(data.ctypes.data,len(out),width,out.ctypes.data)
    return out


def _byte_column_counts(remaining, state, labels, _):
    """Count all candidate columns using one grouping of the parent states."""
    order = np.argsort(state, kind='stable').astype(np.uint32)
    sizes = np.bincount(state)
    ends = np.cumsum(sizes, dtype=np.uint32)
    labels = labels.astype(np.uint8)
    joint = np.empty(len(state), np.uint32)
    total = np.empty_like(joint)
    count = ct.CDLL(str(kernel_path('recall_kernel.so'))).recall_column_counts
    count.argtypes = [ct.c_void_p]*4 + [ct.c_size_t, ct.c_void_p, ct.c_void_p]
    count.restype = None
    for i, col in remaining.items():
        count(col.ctypes.data, labels.ctypes.data, order.ctypes.data, ends.ctypes.data,
              len(ends), joint.ctypes.data, total.ctypes.data)
        yield i, joint, total


def _counts(x,y,parents,col,block=262144,example_weights=None):
    """Collect observed transitions only, replaying already retained prefixes."""
    acc = None
    for start in range(0,len(y),block):
        rows = x[start:start+block]
        state = np.zeros(len(rows),dtype=np.int64)
        for level in parents:
            index, keys = level[:2]
            lookup = state*256+rows[:,index].astype(np.int64,copy=False)
            pos = np.searchsorted(keys,lookup).clip(max=len(keys)-1)
            state = np.where(keys[pos]==lookup,pos+1,0)
        pairs = (state*256+rows[:,col].astype(np.int64,copy=False))*256 + y[start:start+block].astype(np.int64,copy=False)
        weight = None if example_weights is None else example_weights[start:start+block]
        if parents:
            mask = state>0
            pairs = pairs[mask]
            if weight is not None:
                weight = weight[mask]
        if len(pairs):
            acc = merge(acc,pairs,weight)
    return acc


class _StreamCounts:
    """Carry retained parent IDs between passes over a consecutive byte stream."""
    def __init__(self, data, labels):
        self.data = data
        self.states = np.empty(len(labels),np.uint16)
        lib = ct.CDLL(str(kernel_path('recall_kernel.so')))
        ptr = ct.c_void_p
        self.advance = lib.recall_stream_states
        self.advance.argtypes = [ptr,ptr,ct.c_size_t,ptr,ct.c_int]
        self.advance.restype = None
        self.collect = lib.recall_stream_counts
        self.collect.argtypes = [ptr,ptr,ptr,ptr,ct.c_size_t,ptr,ct.c_size_t]
        self.collect.restype = ct.c_int

    def __call__(self, x, y, parents, col, *, example_weights):
        states = None
        if parents:
            previous,keys = parents[-1][:2]
            parent_count = len(parents[-2][1]) if len(parents)>1 else 0
            lookup = np.zeros((parent_count+1)*256,np.uint16)
            lookup[keys] = np.arange(1,len(keys)+1,dtype=np.uint16)
            self.advance(self.states.ctypes.data,self.data[previous:].ctypes.data,len(y),
                         lookup.ctypes.data,len(parents)==1)
            states = self.states.ctypes.data
        weights = None if example_weights is None else example_weights.ctypes.data
        slots = 1<<16 if states is None else 1<<18
        while True:
            table = np.zeros((slots,2),np.uint32)
            if self.collect(self.data[col:].ctypes.data,y.ctypes.data,weights,states,
                            len(y),table.ctypes.data,slots):
                break
            slots *= 2
        occupied = np.flatnonzero(table[:,1])
        if not len(occupied):
            return None
        if states is None:
            return occupied,table[occupied,1].astype(np.int64)
        pairs,counts = table[occupied].T
        order = np.argsort(pairs,kind='stable')
        return pairs[order].astype(np.int64),counts[order].astype(np.int64)


def _allocate(pairs, counts, prior, allowance, *, key_order=False, weight_step=1, weight_codebook=None):
    """Spend bytes where the empirical distribution improves on the parent."""
    key = pairs>>8
    start = np.r_[0,np.flatnonzero(key[1:]!=key[:-1])+1]
    keys = key[start]
    symbols = pairs.astype(np.uint8)
    row = np.cumsum(np.r_[0,key[1:]!=key[:-1]])
    total = np.add.reduceat(counts,start)
    distinct = np.diff(np.r_[start,len(pairs)])
    parent = prior[key>>8,symbols]
    # Retain positive departures, backing the remaining mass off to the parent.
    weight = np.floor(256*counts/(total+distinct)[row]).astype(np.int64)
    if weight_codebook is None:
        weight = weight//weight_step*weight_step
    else:
        # Floor to the closest allowed increment to preserve total mass.
        weight = weight_codebook[np.searchsorted(weight_codebook,weight,side='right')-1]
    keep = (weight>0) & (counts>parent*total[row])
    weights = np.where(keep,weight,0)
    backoff = 1-np.add.reduceat(weights,start)/256
    gain = np.add.reduceat(counts*np.log2(backoff[row]+weights/(256*parent)),start)
    costs = 8+2*np.add.reduceat(keep.astype(np.int64),start)
    score = (gain-(costs-8)/2)/costs
    ranked = np.flatnonzero(score>0) if key_order else np.argsort(-score,kind='stable')
    chosen = ranked[(score[ranked]>0)&(np.cumsum(costs[ranked])<=allowance)]
    if not len(chosen):
        return None
    chosen.sort()
    accept = np.zeros(len(keys),bool)
    accept[chosen] = True
    take = keep & accept[row]
    ids = keys[chosen].astype(np.uint32)
    ends = np.cumsum((costs[chosen]-8)//2,dtype=np.uint32)
    return ids,ends,symbols[take],weights[take].astype(np.uint8)


def _expand(prior,level):
    _,keys,ends,syms,weights = level
    starts = np.r_[0,ends[:-1]].astype(np.int64)
    mass = np.add.reduceat(weights,starts)
    out = prior[keys>>8]*((256-mass.astype(np.float32))/256)[:,None]
    out[np.repeat(np.arange(len(keys)),ends-starts),syms] += weights.astype(np.float32)/256
    return np.vstack((prior[0],out))


class Recall:
    """Byte model. All fitted values and structure are counted in the packed size."""
    def __init__(self,width=256,budget=400384):
        if not 2 <= width <= 65535 or budget < 4096+4*width:
            raise ValueError('invalid width or budget')
        self.width,self.budget = width,budget
        self.bank = Relationships(width)
        self.history = []
        self.fn = _native()

    def _validate(self,x,y):
        x,y = byte_array(x),byte_array(y)
        if x.ndim!=2 or x.shape[1]!=self.width or not len(x) or y.shape!=(len(x),):
            raise ValueError('expected context rows and one byte per row')
        return x,y

    def discover(self,x,y):
        x,y = self._validate(x,y)
        sample = np.linspace(0,len(y)-1,min(len(y),32768),dtype=int)
        rows = np.asfortranarray(x[sample], dtype=np.uint8)
        order = _order(rows,y[sample],8,column_counts=_byte_column_counts)
        self.bank.observe(order)
        self.history.append([self.width-i for i in order])

    def fit_stream(self, data, order, shares, *, example_weights=None, **kwargs):
        """Fit the same tables on a byte stream without rebuilding its parent IDs."""
        data = np.ascontiguousarray(byte_array(data),dtype=np.uint8)
        if data.ndim!=1 or len(data)<=self.width:
            raise ValueError('expected a stream with one or more targets')
        windows = np.lib.stride_tricks.sliding_window_view(data,self.width+1)
        x,y = windows[:,:-1],windows[:,-1]
        weights = None if example_weights is None else np.ascontiguousarray(example_weights)
        collect = (_StreamCounts(data,y) if self.budget<65536*8 and len(y)<=0xffffffff//255
                   else _counts)
        return self.fit_tables(x,y,order,shares,example_weights=weights,_collect=collect,**kwargs)

    def fit_tables(self,x,y,order,shares, *, key_order=False, weight_step=1,
                   weight_codebook=None, example_weights=None, _collect=_counts):
        x,y = self._validate(x,y)
        if type(weight_step) is not int or not 1 <= weight_step <= 16:
            raise ValueError("weight step must be an integer between 1 and 16")
        if weight_codebook is not None:
            weight_codebook = np.asarray(weight_codebook)
            if (weight_codebook.ndim!=1 or len(weight_codebook)<2
                    or weight_codebook.dtype.kind not in 'iu'
                    or weight_codebook[0]!=0 or weight_codebook[-1]>255
                    or np.any(weight_codebook[1:]<=weight_codebook[:-1])):
                raise ValueError("weight codebook must increase from zero to at most 255")
        if (not all(0 <= i < self.width for i in order) or len(order)>self.width
                or not all(v>0 for v in shares)):
            raise ValueError("invalid order or memory shares")
        total = len(y)
        if example_weights is not None:
            example_weights = np.asarray(example_weights)
            if (example_weights.shape!=y.shape or example_weights.dtype!=np.uint8
                    or not example_weights.min()):
                raise ValueError("expected one positive uint8 weight per example")
            total = int(example_weights.sum(dtype=np.int64))
        labels = y.astype(np.int64,copy=False) if y.dtype==np.uint64 else y
        if example_weights is None or total>2**53 or len(labels)<262144:
            counts = np.bincount(labels,weights=example_weights,minlength=256)
        else:
            # Integer-weighted sums are exact at this size. Bound bincount's
            # internal input casts to an integer and float buffer per chunk.
            counts = np.zeros(256)
            for start in range(0,len(labels),262144):
                batch = slice(start,start+262144)
                counts += np.bincount(labels[batch],weights=example_weights[batch],minlength=256)
        self.base = ((counts+.5)/(total+128)).astype(np.float32)
        self.gate = np.zeros(17*4*5,dtype=np.float32)
        self.layers = []
        prior = self.base[None,:]
        depth = min(len(order),len(shares))
        remaining = self.budget-len(self.pack())-10*depth
        for j,col in enumerate(order[:depth]):
            acc = _collect(x,y,self.layers,col,example_weights=example_weights)
            if acc is None:
                break
            allowance = int(remaining*shares[j]/sum(shares[j:depth]))
            arrays = _allocate(*acc,prior,allowance,key_order=key_order,weight_step=weight_step,weight_codebook=weight_codebook)
            if arrays is None:
                break
            remaining -= sum(a.nbytes for a in arrays)
            self.layers.append((col,*arrays))
            prior = _expand(prior,self.layers[-1])
        self._compile()
        assert len(self.pack()) <= self.budget
        return self

    def _compile(self):
        self.plan = (Level*len(self.layers))()
        for dest,(col,keys,ends,symbols,weights) in zip(self.plan,self.layers):
            assert 0<=col<self.width and len(keys)==len(ends) and ends[-1]==len(symbols)==len(weights)
            dest.column,dest.size = col,len(keys)
            for name,a,dtype in zip(('keys','ends','symbols','weights'),
                                    (keys,ends,symbols,weights),
                                    (np.uint32,np.uint32,np.uint8,np.uint8)):
                assert a.dtype==dtype and a.flags.c_contiguous and a.flags.aligned
                a.flags.writeable=False
                setattr(dest,name,a.ctypes.data)

    def pack(self):
        b = bytearray(struct.pack('<HH',self.width,len(self.layers)))
        for a in (self.bank.scores,self.base,self.gate):
            b.extend(a.tobytes())
        for col,keys,ends,symbols,weights in self.layers:
            b.extend(struct.pack('<HII',col,len(keys),len(weights)))
            for a in (keys,ends,symbols,weights):
                b.extend(a.tobytes())
        return bytes(b)

    def predict_proba(self,rows,history=None,codes=None):
        x = np.ascontiguousarray(byte_array(rows),dtype=np.uint8)
        history = self.width if history is None else history
        if x.ndim!=2 or x.shape[1]!=self.width or not 0<=history<=self.width:
            raise ValueError('invalid history or input')
        out = np.empty((len(x),256),dtype=np.float32)
        if codes is not None and (codes.shape!=(len(x),2) or codes.dtype!=np.int32 or
                                  not codes.flags.c_contiguous or not codes.flags.writeable):
            raise ValueError('invalid code buffer')
        self.fn(self.plan,len(self.plan),self.base.ctypes.data,self.gate.ctypes.data,
                self.width,history,x.ctypes.data,len(x),out.ctypes.data,
                None if codes is None else codes.ctypes.data)
        return out

    def calibrate(self,x,y):
        """Learn mixture probabilities from a training tail excluded from counts."""
        x,y = self._validate(x,y)
        self.gate.fill(0)
        records = []
        for start in range(0,len(x),4096):
            part = x[start:start+4096]
            codes = np.empty((len(part),2),np.int32)
            p = self.predict_proba(part,codes=codes)
            ids, sym = codes.T
            valid = ids>=0
            prob = p[np.arange(len(part)),sym]
            hit = sym==y[start:start+len(part)]
            records.append((ids[valid],hit[valid],prob[valid]))
        ids,hit,prob = [np.concatenate(a) for a in zip(*records)]
        self.fit_copy_gate(ids,hit,prob)

    def fit_copy_gate(self,ids,hit,prob):
        """Calibrate the coarse copy gate from local, unblended predictions."""
        # EM responsibilities of copying vs predicting from the local distribution.
        trials = np.bincount(ids,minlength=len(self.gate))
        ids,prob = ids[hit],prob[hit]
        w = np.full(len(self.gate),.3)
        for _ in range(24):
            q = w[ids]
            successes = np.bincount(ids,weights=q/(q+(1-q)*prob),minlength=len(w))
            w = successes/(trials+8)
        self.gate[:] = w

    @classmethod
    def unpack(cls, data, budget=400384):
        """Reconstruct the entire learned model from the budgeted payload."""
        if not 4 <= len(data) <= budget:
            raise ValueError('invalid payload size')
        width,depth = struct.unpack_from('<HH',data)
        m = cls(width,budget)
        cursor = 4

        def take(n,dtype):
            nonlocal cursor
            a = np.frombuffer(data,dtype=dtype,count=n,offset=cursor).copy()
            cursor += a.nbytes
            return a

        m.bank.scores = take(width,np.float32)
        m.base = take(256,np.float32)
        m.gate = take(340,np.float32)
        m.layers = []
        for _ in range(depth):
            col,n,k = struct.unpack_from('<HII',data,cursor)
            cursor += 10
            if col>=width or n==0 or k==0:
                raise ValueError('invalid dimensions')
            keys,ends = take(n,np.uint32),take(n,np.uint32)
            symbols,weights = take(k,np.uint8),take(k,np.uint8)
            if (ends[-1]!=k or not ends[0] or (ends[1:]<=ends[:-1]).any()
                    or (keys[1:]<=keys[:-1]).any()
                    or (np.add.reduceat(weights,np.r_[0,ends[:-1]].astype(np.int64))>=256).any()):
                raise ValueError('invalid packed layer')
            m.layers.append((col,keys,ends,symbols,weights))
        if cursor!=len(data):
            raise ValueError('unexpected trailing data')
        m._compile()
        return m
