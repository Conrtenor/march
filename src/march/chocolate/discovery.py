"""Discover sparse corrections from byte recurrence and learned byte classes."""
import ctypes as ct
import lzma
import struct
from dataclasses import dataclass

import numpy as np

from march.chocolate.adaptive import AdaptiveRecall
from march.chocolate.byte_tables import byte_array
from march.chocolate.recall import Level
from march.chocolate.residual import IndexedRecall

LAG, AGE, ALIGNED, RUN, BEFORE, PAIR, ALIGNED_PAIR, TRUST = range(8)
COPY = 8
BY_CLASS = 16
FALLBACK = 32
PROTECTED = 64
LOCAL_WITNESS = 128
NAMES = ('lag','age','aligned','run','before','pair','aligned_pair','trust')
CLASSES = 16
STATES = 257
MAX_RULES = 8
MAGIC = b'MDSC\x01'
RULE = struct.Struct('<HHH')
STEP = .25


def _validate_spec(spec,width):
    tag,arg,limit=spec
    operation=tag&7
    if (not 0<=tag<256 or (tag&(PROTECTED|LOCAL_WITNESS) and not tag&FALLBACK) or (tag&FALLBACK and tag&COPY) or (tag&BY_CLASS and not tag&COPY) or operation>=len(NAMES)
            or not 0<=arg<=65535 or not 0<=limit<=65535
            or (operation in (LAG,PAIR) and not 0<arg<=width)
            or (operation in (AGE,ALIGNED,ALIGNED_PAIR) and arg>=256)
            or (operation==AGE and not 1<=limit<=256)
            or (operation==TRUST and not 0<=arg<=2)
            or (operation==RUN and not 1<=limit<=15)):
        raise ValueError('invalid relation bounds')


class NativeRule(ct.Structure):
    _fields_ = [('operation',ct.c_uint16),('argument',ct.c_uint16),('limit',ct.c_uint16),
                ('ends',ct.c_void_p),('symbols',ct.c_void_p),('deltas',ct.c_void_p)]


class NativeDiscovery(ct.Structure):
    _fields_ = [('rules',ct.POINTER(NativeRule)),('count',ct.c_size_t),('classes',ct.c_void_p),
                ('series',ct.c_void_p),('ordered',ct.c_int),('line_fallback',ct.c_int)]


@dataclass(frozen=True)
class Relation:
    spec: tuple
    lengths: np.ndarray
    symbols: np.ndarray
    weights: np.ndarray

    @classmethod
    def from_grid(cls,spec,grid):
        states,symbols = np.nonzero(grid)
        return cls(spec,np.bincount(states,minlength=STATES).astype('<u2'),
                   symbols.astype('u1'),grid[states,symbols].astype('i1'))


def pack_relations(classes, rules):
    """Serialize the correction prefix independently of its shared backbone."""
    chunks=[classes.tobytes(),bytes([len(rules)])]
    for rule in rules:
        chunks.extend((RULE.pack(*rule.spec),rule.lengths.astype('<u2').tobytes(),
                       rule.symbols.tobytes(),rule.weights.tobytes()))
    packed=lzma.compress(b''.join(chunks),preset=6)
    return MAGIC+len(packed).to_bytes(4,'little')+packed


class DiscoveryRecall(IndexedRecall):
    def __init__(self, adaptive, classes, rules, *, cached_prefixes=16):
        super().__init__(adaptive,cached_prefixes=cached_prefixes)
        self.classes = np.array(classes,dtype=np.uint8)
        self.rules = tuple(rules)
        if (self.classes.shape != (256,) or self.classes.max()>=CLASSES or len(rules)>MAX_RULES):
            raise ValueError('invalid discovery model')
        self.compiled = (NativeRule*len(self.rules))()
        self.arrays = []
        width = self.model.recall.width
        for native,rule in zip(self.compiled,self.rules):
            _validate_spec(rule.spec,width)
            n = len(rule.symbols)
            if (rule.lengths.shape!=(STATES,) or n!=len(rule.weights)
                or rule.symbols.dtype!=np.uint8 or not rule.symbols.flags.c_contiguous
                or rule.lengths.dtype.kind!='u' or n!=rule.lengths.sum() or n>10000 or np.max(np.abs(rule.weights.astype(int)),initial=0)>12):
                raise ValueError('invalid correction entries')
            ends = np.r_[0,rule.lengths.cumsum()].astype(np.uint16)
            deltas = np.expm1(rule.weights*STEP).astype('f')
            self.arrays.extend((ends,deltas))
            native.operation,native.argument,native.limit=rule.spec
            native.ends,native.symbols,native.deltas=ends.ctypes.data,rule.symbols.ctypes.data,deltas.ctypes.data
        self.native = NativeDiscovery(self.compiled,len(self.rules),self.classes.ctypes.data)
        ptr=ct.c_void_p
        index_type=type(self.index)._type_
        self.lib.recall_discovery.argtypes=[ct.POINTER(Level),ct.c_size_t,ptr,ptr,ct.c_int,ptr,
                                            ct.c_size_t,ptr,ct.POINTER(index_type),
                                            ct.POINTER(NativeDiscovery),ptr]
        self.lib.recall_discovery_top1.argtypes=self.lib.recall_discovery.argtypes[:-1]
        self.lib.discovery_states.argtypes=[ptr,ct.c_int,ct.c_size_t,ct.c_uint16,ct.c_uint16,
                                             ct.c_uint16,ptr,ptr]
        self.lib.discovery_trust_states.argtypes=[ptr,ct.c_int,ct.c_size_t,ct.c_int,ptr,ptr,ptr]
        self.lib.discovery_trust_states.restype=None
        self.lib.discovery_sum.argtypes=[ptr,ptr,ct.c_size_t,ptr]
        self.lib.discovery_promote.argtypes=[ptr,ptr,ptr,ptr,ptr,ct.c_size_t,ptr,ct.c_size_t,ct.c_double,ct.c_int,ptr]
        self.lib.discovery_promote.restype=None
        self.lib.discovery_baseline.argtypes=[ptr,ptr,ptr,ct.c_size_t,ptr,ptr]
        self.lib.discovery_assess.argtypes=[ptr,ptr,ptr,ptr,ptr,ptr,ptr,ptr,ct.c_size_t,ct.POINTER(NativeRule),ptr]
        self.lib.discovery_assess_copy.argtypes=self.lib.discovery_assess.argtypes
        self.lib.discovery_assess_subset.argtypes=[ptr]*6+[ct.c_size_t,ct.POINTER(NativeRule),ptr,ptr]
        self.lib.discovery_assess_subset.restype=None
        for name in ('recall_discovery','recall_discovery_top1','discovery_states','discovery_sum','discovery_baseline',
                     'discovery_assess','discovery_assess_copy'):
            getattr(self.lib,name).restype=None

    @property
    def array_bytes(self):
        return (self.indexed_bytes+self.classes.nbytes+sum(a.nbytes for a in self.arrays)+
                sum(r.lengths.nbytes+r.symbols.nbytes+r.weights.nbytes for r in self.rules))

    def states(self, rows, spec, *, codes=None):
        rows=np.asarray(rows)
        if rows.dtype!=np.uint8:
            rows=byte_array(rows).astype(np.uint8)
        rows=np.ascontiguousarray(rows)
        if rows.ndim!=2 or not 0<rows.shape[1]<=65535:
            raise ValueError('invalid relation windows')
        _validate_spec(spec,rows.shape[1])
        out = np.empty(len(rows),np.uint16)
        if (spec[0]&7)==TRUST:
            if (codes is None or codes.shape!=(len(rows),2) or codes.dtype!=np.int32
                    or not codes.flags.c_contiguous or np.any((codes[:,0]>=4080) |
                    ((codes[:,0]>=0)&(codes[:,0]<240)))):
                raise ValueError('invalid adaptive retrieval evidence')
            self.lib.discovery_trust_states(rows.ctypes.data,rows.shape[1],len(rows),spec[1],
                                            codes.ctypes.data,self.classes.ctypes.data,out.ctypes.data)
        else:
            self.lib.discovery_states(rows.ctypes.data,rows.shape[1],len(rows),spec[0]&7,*spec[1:],
                                      self.classes.ctypes.data,out.ctypes.data)
        return out

    def predict_next(self,rows):
        """Return the highest-scoring byte for each context."""
        x=self._prediction_rows(rows)
        out=np.empty(len(x),np.uint8)
        r=self.model.recall
        self.lib.recall_discovery_top1(r.plan,len(r.plan),r.base.ctypes.data,self.model.gate.ctypes.data,
                                      r.width,x.ctypes.data,len(x),out.ctypes.data,self.index,ct.byref(self.native))
        return out

    def predict_proba(self,rows,*,codes=None,out=None):
        x,out = self._prediction_buffer(rows,out)
        r = self.model.recall
        if codes is not None and (codes.shape!=(len(x),2) or codes.dtype!=np.int32 or
                                  not codes.flags.c_contiguous or not codes.flags.writeable or
                                  np.may_share_memory(codes,out)):
            raise ValueError('invalid codes buffer')
        self.lib.recall_discovery(r.plan,len(r.plan),r.base.ctypes.data,self.model.gate.ctypes.data,
                                  r.width,x.ctypes.data,len(x),out.ctypes.data,self.index,
                                  ct.byref(self.native),None if codes is None else codes.ctypes.data)
        return out

    def pack(self, *, dense=False):
        return pack_relations(self.classes,self.rules)+self.model.pack(dense=dense)

    @classmethod
    def unpack(cls,payload):
        if not payload.startswith(MAGIC) or len(payload)<len(MAGIC)+4:
            raise ValueError('invalid discovery header')
        start=len(MAGIC)+4
        stop=start+int.from_bytes(payload[len(MAGIC):start],'little')
        decoder=lzma.LZMADecompressor(memlimit=32*1024*1024)
        try:
            raw=decoder.decompress(payload[start:stop],max_length=256*1024)
        except lzma.LZMAError as exc:
            raise ValueError('invalid discovery stream') from exc
        if not decoder.eof or decoder.unused_data or len(raw)<257 or raw[256]>MAX_RULES:
            raise ValueError('invalid discovery stream')
        pos=257
        rules=[]
        for _ in range(raw[256]):
            if pos+RULE.size+2*STATES>len(raw):
                raise ValueError('truncated rule')
            spec=RULE.unpack_from(raw,pos)
            pos+=RULE.size
            lengths=np.frombuffer(raw,'<u2',STATES,pos)
            pos+=2*STATES
            n=int(lengths.sum())
            if pos+2*n>len(raw):
                raise ValueError('truncated corrections')
            rules.append(Relation(spec,lengths,np.frombuffer(raw,'u1',n,pos),
                                  np.frombuffer(raw,'i1',n,pos+n)))
            pos+=2*n
        if pos!=len(raw):
            raise ValueError('unexpected rule data')
        return cls(AdaptiveRecall.unpack(payload[stop:]),np.frombuffer(raw,'u1',256),rules)
