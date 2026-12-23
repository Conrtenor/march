"""Override first-ranked copies using continuations learned from recurring fields."""
import ctypes as ct
import struct
from dataclasses import dataclass

import numpy as np

from march.chocolate.discovery import DiscoveryRecall

MAGIC=b'MSER\x02'
ORDERED_MAGIC=b'MSER\x03'
LINE_MAGIC=b'MSER\x04'
FORMAT=struct.Struct('<8s7BbI')
MAX_RULES=128
HEX_LOWER=b'0123456789abcdef'
HEX_UPPER=b'0123456789ABCDEF'


class NativeSeries(ct.Structure):
    _fields_=[('marker',ct.c_uint8*8)]+[(name,ct.c_uint8) for name in
              ('length','radix','digits','offset','evidence','upper','copy_filter')]+[('step',ct.c_int8),('copy_mask',ct.c_uint32)]


class NativePlan(ct.Structure):
    _fields_=[('rules',ct.POINTER(NativeSeries)),('ends',ct.c_void_p),('eligible',ct.c_void_p)]


@dataclass(frozen=True)
class SeriesRule:
    marker: bytes
    radix: int
    digits: int
    offset: int
    evidence: int
    upper: int
    copy_filter: int
    step: int
    copy_mask: int=0

    def pack(self):
        if (not 1<=len(self.marker)<=8 or self.radix not in (10,16) or not 1<=self.digits<=6
                or not 0<=self.offset<self.digits or not 2<=self.evidence<=8
                or self.upper not in (0,1) or self.copy_filter not in range(4)
                or not 0<=self.copy_mask<1<<22 or not 1<=abs(self.step)<=16):
            raise ValueError('invalid arithmetic override rule')
        return FORMAT.pack(self.marker,len(self.marker),self.radix,self.digits,self.offset,
                           self.evidence,self.upper,self.copy_filter,self.step,self.copy_mask)

    @classmethod
    def unpack(cls,raw):
        marker,length,*params=FORMAT.unpack(raw)
        if length>8:
            raise ValueError('invalid marker length')
        rule=cls(marker[:length],*params)
        if rule.pack()!=raw:
            raise ValueError('invalid rule encoding')
        return rule


class OverrideRecall(DiscoveryRecall):
    def __init__(self,base,rules,*,cached_prefixes=64,ordered_records=False,line_fallback=False):
        super().__init__(base.model,base.classes,base.rules,cached_prefixes=cached_prefixes)
        self.native.ordered=bool(ordered_records)
        self.native.line_fallback=bool(line_fallback)
        if line_fallback and not ordered_records:
            raise ValueError('line fallback requires ordered-record checkpoint support')
        self.series_rules=tuple(rules)
        if len(self.series_rules)>MAX_RULES:
            raise ValueError('too many override rules')
        dispatch=[[] for _ in range(256)]
        self.eligible=np.zeros((256,32),np.uint8)
        for rule in self.series_rules:
            native=NativeSeries.from_buffer_copy(rule.pack())
            alphabet=(HEX_UPPER if rule.upper else HEX_LOWER)[:rule.radix]
            previous=alphabet if rule.offset else rule.marker[-1:]
            for byte in previous:
                dispatch[byte].append(native)
                for bit,copy in enumerate(b'0123456789ABCDEFabcdef'):
                    if bit>=rule.radix and rule.radix==10:
                        break
                    if not rule.copy_mask or rule.copy_mask&(1<<bit):
                        self.eligible[byte,copy>>3] |= 1<<(copy&7)
        items=[native for group in dispatch for native in group]
        self.series_entries=(NativeSeries*len(items))(*items)
        self.ends=np.cumsum([0,*map(len,dispatch)],dtype=np.uint16)
        self.plan=NativePlan(self.series_entries,self.ends.ctypes.data,self.eligible.ctypes.data)
        self.native.series=ct.addressof(self.plan)

    @property
    def array_bytes(self):
        return super().array_bytes + self.eligible.nbytes + self.ends.nbytes + ct.sizeof(self.series_entries)

    def pack(self, *, dense=True):
        header=LINE_MAGIC if self.native.line_fallback else ORDERED_MAGIC if self.native.ordered else MAGIC
        return (header+bytes([len(self.series_rules)])+b''.join(r.pack() for r in self.series_rules)
                +super().pack(dense=dense))

    @classmethod
    def unpack(cls,payload):
        start=len(MAGIC)+1
        line=payload.startswith(LINE_MAGIC)
        ordered=line or payload.startswith(ORDERED_MAGIC)
        if not (ordered or payload.startswith(MAGIC)) or len(payload)<start or payload[start-1]>MAX_RULES:
            raise ValueError('invalid override header')
        end=start+payload[start-1]*FORMAT.size
        if len(payload)<=end:
            raise ValueError('truncated override checkpoint')
        rules=[SeriesRule.unpack(payload[i:i+FORMAT.size]) for i in range(start,end,FORMAT.size)]
        return cls(DiscoveryRecall.unpack(payload[end:]),rules,ordered_records=ordered,line_fallback=line)
