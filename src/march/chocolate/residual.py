"""Calibrate byte odds and copy reliability using the same training tail as AdaptiveRecall."""
import ctypes as ct
import copy
import lzma

import numpy as np

from march.chocolate._paths import kernel_path
from march.chocolate.adaptive import AdaptiveRecall
from march.chocolate.byte_tables import byte_array
from march.chocolate.recall import Level, _expand

MAGIC = b'MRES\x01'
SHAPE = (3, 13, 128)
GROUPS = (3, 64)


class Index(ct.Structure):
    _fields_ = [('slots', ct.c_void_p), ('mask', ct.c_uint32), ('prefix', ct.c_void_p), ('direct', ct.c_void_p)]


def _kernel():
    lib = ct.CDLL(str(kernel_path('recall_kernel.so')))
    ptr, size = ct.c_void_p, ct.c_size_t
    plan, index = ct.POINTER(Level), ct.POINTER(Index)
    lib.residual_features.argtypes = [ptr, ct.c_int, size, ptr]
    lib.residual_groups.argtypes = [ptr, ct.c_int, size, ptr, ptr, ptr]
    lib.residual_sum.argtypes = [ptr, ptr, size, ptr]
    lib.residual_index.argtypes = [plan, index, size]
    lib.recall_residual.argtypes = [plan, size, ptr, ptr, ct.c_int, ptr, size, ptr, index, ptr, ptr]
    for name in ('residual_index','residual_features','residual_groups','residual_sum','recall_residual'):
        getattr(lib, name).restype = None
    return lib


class IndexedRecall:
    def __init__(self, adaptive, *, cached_prefixes=16):
        if not 1<=cached_prefixes<=256:
            raise ValueError("invalid number of cached prefixes")
        # The legacy float gate is unused by adaptive scoring.
        self.model = copy.copy(adaptive)
        self.model.recall = r = copy.copy(adaptive.recall)
        r.gate = np.zeros_like(r.gate)
        self.lib = _kernel()
        self.index = (Index*len(r.plan))()
        self.tables = []
        for ix, level in zip(self.index, r.plan):
            if level.size>65535:
                raise ValueError('index exceeds 16 bits')
            slots = np.zeros(1 << (2*level.size-1).bit_length(), np.uint16)
            self.tables.append(slots)
            ix.slots, ix.mask = slots.ctypes.data, len(slots)-1
        self.lib.residual_index(r.plan, self.index, len(r.plan))
        self.prefix = np.empty(0,np.float32)
        if r.layers and r.plan[0].size<256:
            keys = r.layers[0][1]
            if keys[-1]>=256:
                raise ValueError('invalid first level')
            # Each pre-expanded context costs 1 KiB of runtime memory.
            hot = np.argsort(-r.base[keys],kind='stable')[:cached_prefixes]
            self.prefix = _expand(r.base[None,:],r.layers[0])[hot+1]
            direct = np.zeros(256,np.uint16)
            direct[keys[hot]] = (hot+1)*256+np.arange(len(hot))
            self.tables.append(direct)
            self.index[0].direct = direct.ctypes.data
            self.index[0].prefix = self.prefix.ctypes.data

    @property
    def indexed_bytes(self):
        return (len(self.model.recall.pack())+self.model.gate.nbytes+
                sum(a.nbytes for a in [*self.tables,self.prefix]))

    def _prediction_rows(self, rows):
        x = np.asarray(rows)
        if x.dtype != np.uint8:
            x = byte_array(x).astype(np.uint8)
        x = np.ascontiguousarray(x)
        if x.ndim!=2 or x.shape[1]!=self.model.recall.width:
            raise ValueError('invalid window shape')
        return x

    def _prediction_buffer(self, rows, out=None):
        x=self._prediction_rows(rows)
        shape=(len(x),256)
        if out is None:
            out=np.empty(shape,np.float32)
        elif (not isinstance(out,np.ndarray) or out.shape!=shape or out.dtype!=np.float32
              or not (out.flags.c_contiguous and out.flags.aligned and out.flags.writeable)
              or np.may_share_memory(x,out)):
            raise ValueError('invalid prediction buffer')
        return x,out


class ResidualRecall(IndexedRecall):
    def __init__(self, adaptive, logits, adjustment):
        super().__init__(adaptive)
        self.logits = np.array(logits, dtype=np.int8, order='C')
        self.adjustment = np.array(adjustment, dtype=np.int8, order='C')
        if self.logits.shape != SHAPE or self.adjustment.shape != GROUPS:
            raise ValueError('invalid correction dimensions')
        if np.any(abs(self.logits.astype(int))>32) or np.any(abs(self.adjustment.astype(int))>8):
            raise ValueError('invalid log multipliers')
        self.factors = np.exp(self.logits*.25).astype('f')
        self.adjust = np.exp(self.adjustment*.18).astype('f')

    @property
    def array_bytes(self):
        return self.indexed_bytes+sum(a.nbytes for a in [self.factors,self.adjust,self.logits,self.adjustment])

    def predict_proba(self, rows):
        x,out = self._prediction_buffer(rows)
        r = self.model.recall
        self.lib.recall_residual(r.plan,len(r.plan),r.base.ctypes.data,self.model.gate.ctypes.data,
                                 r.width,x.ctypes.data,len(x),out.ctypes.data,self.index,
                                 self.factors.ctypes.data,self.adjust.ctypes.data)
        return out

    def pack(self):
        data = lzma.compress(self.logits.tobytes()+self.adjustment.tobytes(),preset=1)
        return MAGIC+len(data).to_bytes(2,'little')+data+self.model.pack()

    @classmethod
    def unpack(cls, raw):
        if not raw.startswith(MAGIC):
            raise ValueError('invalid residual header')
        start = len(MAGIC)+2
        end = start+int.from_bytes(raw[len(MAGIC):start],'little')
        decoder = lzma.LZMADecompressor(memlimit=32*1024*1024)
        n = int(np.prod(SHAPE))
        size = n+int(np.prod(GROUPS))
        try:
            data = decoder.decompress(raw[start:end],max_length=size+1)
        except lzma.LZMAError as exc:
            raise ValueError('invalid residual data') from exc
        if len(data)!=size or not decoder.eof or decoder.unused_data:
            raise ValueError('invalid residual length')
        values = np.frombuffer(data,np.int8)
        return cls(AdaptiveRecall.unpack(raw[end:]),values[:n].reshape(SHAPE),values[n:].reshape(GROUPS))

    @classmethod
    def candidates(cls, adaptive, rows, targets):
        """One pass of smoothed observed/expected ratios, then fit copy odds."""
        rows, y = adaptive.recall._validate(rows,targets)
        x = np.ascontiguousarray(rows,dtype=np.uint8)
        y = y.astype(np.uint8,copy=False)
        lib = _kernel()
        features = np.empty((len(x),3),np.uint8)
        groups = np.empty_like(features)
        codes = np.empty((len(x),2),np.int32)
        lib.residual_features(x.ctypes.data,x.shape[1],len(x),features.ctypes.data)
        p = np.empty((len(x),128),np.float32)
        tail = np.empty(len(x),np.float32)
        for i in range(0,len(x),4096):
            part = slice(i,i+4096)
            q = adaptive.predict_proba(x[part],codes=codes[part])
            p[part] = q[:,:128]
            tail[part] = q[:,128:].sum(1)
        lib.residual_groups(x.ctypes.data,x.shape[1],len(x),features.ctypes.data,
                            codes.ctypes.data,groups.ctypes.data)
        # Fit only the ASCII factors. Preserve remaining mass in normalization.
        z = np.zeros(SHAPE,np.int8)
        corrected = p.copy()
        for d, f in enumerate(features.T.copy()):
            expected = np.zeros(SHAPE[1:])
            lib.residual_sum(p.ctypes.data,f.ctypes.data,len(x),expected.ctypes.data)
            actual = np.bincount(f.astype(int)*256+y,minlength=13*256).reshape(13,256)[:,:128]
            update = .85*np.log((actual+6)/(expected+6))
            z[d] = np.rint(update*4).clip(-32,32)
            multiplier = np.exp(update).astype('f')[f]
            p *= multiplier
            norm = p.sum(1)+tail
            tail /= norm
            p /= norm[:,None]
            corrected *= np.exp(z[d]*.25).astype('f')[f]
        adjust = np.zeros(GROUPS,np.int8)
        yield 'line_token', cls(adaptive,z,adjust)
        valid = (codes[:,1]>=0)&(codes[:,1]<128)&(y<128)
        sym = codes[valid,1]
        prob = corrected[valid]
        ix = np.arange(len(sym))
        copy_score = prob[ix,sym]
        prob[ix,sym] = 0
        other = prob.argmax(1)
        ratio = copy_score/prob[ix,other]
        gain = (sym==y[valid]).astype(int)-(other==y[valid])
        grid = np.arange(-8,9)
        for d, name in enumerate(('boundary','line_copy','length')):
            group = groups[valid,d]
            base = (ratio>=1).astype(int)
            scores = [np.bincount(group,weights=gain*((ratio*np.exp(w)>=1)-base),
                                  minlength=64)-12*w*w for w in grid*.18]
            adjust[d] = grid[np.argmax(scores,axis=0)]
            ratio *= np.exp(adjust[d,group]*.18)
            yield name, cls(adaptive,z,adjust)
