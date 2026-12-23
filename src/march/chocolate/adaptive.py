"""Fit a context-dependent copy decision while keeping prediction in native recall."""
import ctypes as ct
import lzma

import numpy as np

from march.chocolate._paths import kernel_path
from march.chocolate.byte_tables import byte_array
from march.chocolate.compact import pack_compact, unpack_compact
from march.chocolate.recall import Level

MAGIC = b"MRTE\x01"
GROUPS = 340*12
CANDIDATE_WEIGHTS = np.arange(0,249,8)
CANDIDATE_WEIGHTS[-1] = 255


class AdaptiveRecall:
    def __init__(self, recall):
        self.recall = recall
        self.gate = np.zeros(GROUPS,dtype=np.uint8)
        fn = ct.CDLL(str(kernel_path('recall_kernel.so'))).recall_adaptive
        fn.argtypes = [ct.POINTER(Level),ct.c_size_t,ct.c_void_p,ct.c_void_p,
                       ct.c_int,ct.c_int,ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_void_p]
        fn.restype = None
        self.native = fn

    def predict_proba(self, rows, *, codes=None):
        x = np.ascontiguousarray(byte_array(rows),dtype=np.uint8)
        width = self.recall.width
        if x.ndim != 2 or x.shape[1] != width:
            raise ValueError("invalid recall windows")
        out = np.empty((len(x),256),dtype=np.float32)
        if codes is not None and (codes.dtype!=np.int32 or codes.shape!=(len(x),2)
                                  or not codes.flags.c_contiguous or not codes.flags.writeable):
            raise ValueError("invalid code buffer")
        self.native(self.recall.plan,len(self.recall.plan),self.recall.base.ctypes.data,
                    self.gate.ctypes.data,width,width,x.ctypes.data,len(x),out.ctypes.data,
                    None if codes is None else codes.ctypes.data)
        return out

    def evidence(self, windows, targets):
        """Cache local outcomes. Every copy weight can be scored from these statistics."""
        w,t = self.recall._validate(windows,targets)
        saved = self.gate.copy()
        self.gate.fill(0)
        records = []
        try:
            for start in range(0,len(t),4096):
                labels = t[start:start+4096]
                codes = np.empty((len(labels),2),dtype=np.int32)
                p = self.predict_proba(w[start:start+4096],codes=codes)
                index = np.arange(len(labels))
                local = p.argmax(1)
                group,copy = codes.T
                ok = group>=0
                records.append((group[ok],p[index,labels][ok],p[index,local][ok],
                                p[index,copy][ok],(copy==labels)[ok],(local==labels)[ok],
                                (copy<local)[ok]))
        finally:
            self.gate[:] = saved
        return [np.concatenate(column) for column in zip(*records,strict=True)]

    def fit_gate(self, evidence, accuracy_bonus=0., shrink=16.):
        group,truth,top,copy,copy_hit,local_hit,copy_first = evidence
        parents = group//12
        # Shrink each group towards the preferred weight of its original coarse bin.
        b = np.bincount(group,minlength=GROUPS)
        p = np.bincount(parents,minlength=340)
        losses, accuracies = [], []
        for integer_weight in CANDIDATE_WEIGHTS:
            w = integer_weight/256.
            prob = truth*(1-w)+copy_hit*w
            losses.append(np.bincount(group,-np.log2(prob),minlength=GROUPS))
            delta = copy*(1-w)+w-top*(1-w)
            selected = (delta>0)|((delta==0)&copy_first)
            acc = np.where(selected,copy_hit,local_hit)
            accuracies.append(np.bincount(group,acc,minlength=GROUPS))
        score = np.array(losses)-accuracy_bonus*np.array(accuracies)
        prior = score.reshape(len(CANDIDATE_WEIGHTS),340,12).sum(2)
        prior = np.repeat(prior/np.maximum(p,1),12,axis=1)
        chosen = (score+shrink*prior).argmin(0)
        self.gate[:] = np.where(b==0,0,CANDIDATE_WEIGHTS[chosen]).astype(np.uint8)
        return self

    def pack(self, *, dense=False):
        gate = lzma.compress(self.gate.tobytes(),preset=1)
        return MAGIC+len(gate).to_bytes(2,"little")+gate+pack_compact(self.recall,dense=dense)

    @classmethod
    def unpack(cls, payload):
        if not payload.startswith(MAGIC) or len(payload)<len(MAGIC)+2:
            raise ValueError("invalid adaptive recall header")
        start = len(MAGIC)+2
        end = start+int.from_bytes(payload[len(MAGIC):start],"little")
        decoder = lzma.LZMADecompressor(memlimit=32*1024*1024)
        try:
            gate = decoder.decompress(payload[start:end],max_length=GROUPS+1)
        except lzma.LZMAError as exc:
            raise ValueError("invalid adaptive gate data") from exc
        if not decoder.eof or decoder.unused_data or len(gate)!=GROUPS:
            raise ValueError("invalid adaptive gate size")
        model = cls(unpack_compact(payload[end:]))
        model.gate[:] = np.frombuffer(gate,dtype=np.uint8)
        return model
