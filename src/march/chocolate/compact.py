"""Structure-aware storage for Recall. Decode once, then use its native engine."""
import io
import lzma
import struct

import numpy as np

from march.chocolate.recall import Recall

MAGIC = b'MARC\x01'
GROUPED_MAGIC = b'MARC\x02'
MAX_EXPANDED = 64 * 1024 * 1024
LAYER_HEADER = struct.Struct('<HII')


def _write_gaps(keys, stream):
    previous = 0
    for k in keys:
        value = int(k)-previous
        previous = int(k)
        while value >= 128:
            stream.write(bytes([(value & 127) | 128]))
            value >>= 7
        stream.write(bytes([value]))


def _read_gaps(count, stream):
    keys = np.empty(count, dtype='<u4')
    key = 0
    for i in range(count):
        value = 0
        for shift in range(0, 35, 7):
            byte = stream.read(1)
            if not byte:
                raise ValueError("truncated context key")
            digit = byte[0]
            value |= (digit & 127) << shift
            if digit < 128:
                break
        else:
            raise ValueError("invalid context key")
        key += value
        if key >= 2**32 or (i and not value):
            raise ValueError("invalid context key order")
        keys[i] = key
    return keys


def _rank_order(lengths):
    """Put the first updates of all contexts together, then the second, and so on."""
    ends = lengths.astype(np.int64).cumsum()
    starts = ends-lengths
    rank = np.arange(ends[-1])-np.repeat(starts,lengths)
    return np.argsort(rank,kind='stable')


def pack_compact(model, *, dense=False):
    stream = io.BytesIO()
    stream.write(struct.pack('<HH',model.width,len(model.layers)))
    for values in (model.bank.scores, model.base, model.gate):
        stream.write(values.astype('<f4',copy=False).tobytes())
    for column,keys,ends,symbols,weights in model.layers:
        lengths = np.diff(ends.astype(np.int64),prepend=0)
        if np.any((lengths<1)|(lengths>255)):
            raise ValueError("cannot encode context length")
        stream.write(LAYER_HEADER.pack(column,len(keys),len(symbols)))
        _write_gaps(keys,stream)
        stream.write(lengths.astype(np.uint8).tobytes())
        stream.write(symbols.tobytes())
        stream.write(weights[_rank_order(lengths)].tobytes())
    raw=stream.getvalue()
    if dense:
        return MAGIC+lzma.compress(raw,filters=[dict(id=lzma.FILTER_LZMA2, preset=6, lc=0, pb=0)])
    return MAGIC+lzma.compress(raw,preset=6)


def _decompress(payload, magic):
    """Expand one bounded LZMA stream after the given header."""
    decoder = lzma.LZMADecompressor(memlimit=32*1024*1024)
    try:
        raw = decoder.decompress(payload[len(magic):],max_length=MAX_EXPANDED)
    except lzma.LZMAError as exc:
        raise ValueError("invalid compact recall stream") from exc
    if not decoder.eof or decoder.unused_data:
        raise ValueError("truncated, oversized or concatenated compact recall stream")
    return raw


def _split_layers(raw):
    """Separate compact recall columns for compression by field."""
    try:
        width, depth = struct.unpack_from('<HH', raw)
        pos = 4 + 4 * (width + 256 + 340)
        prefix = raw[:pos]
        headers, gaps, lengths, symbols, weights = [], [], [], [], []
        for _ in range(depth):
            header = raw[pos:pos+LAYER_HEADER.size]
            headers.append(header)
            _, count, entries = LAYER_HEADER.unpack(header)
            pos += LAYER_HEADER.size
            start = pos
            for _ in range(count):
                while raw[pos] >= 128:
                    pos += 1
                pos += 1
            gaps.append(raw[start:pos])
            lengths.append(raw[pos:pos+count])
            pos += count
            symbols.append(raw[pos:pos+entries])
            pos += entries
            weights.append(raw[pos:pos+entries])
            pos += entries
    except (IndexError, struct.error) as exc:
        raise ValueError("truncated compact recall columns") from exc
    if pos != len(raw):
        raise ValueError("invalid compact recall columns")
    return b''.join([prefix, *headers, *gaps, *lengths, *symbols, *weights])


def _unpack_grouped(raw):
    """Reassemble the normal Recall payload so Recall.unpack applies every check."""
    width, depth = struct.unpack_from('<HH', raw)
    prefix_end = 4 + 4 * (width + 256 + 340)
    if prefix_end + depth*LAYER_HEADER.size > len(raw):
        raise ValueError("truncated grouped recall header")
    stream = io.BytesIO(raw)
    stream.seek(prefix_end)
    headers = []
    for _ in range(depth):
        header = stream.read(LAYER_HEADER.size)
        column, count, entries = LAYER_HEADER.unpack(header)
        if column >= width or not 0 < count <= entries <= len(raw)//2:
            raise ValueError("invalid grouped recall dimensions")
        headers.append((header, count, entries))
    size = prefix_end + sum(LAYER_HEADER.size+8*count+2*entries for _, count, entries in headers)
    if size > MAX_EXPANDED:
        raise ValueError("oversized grouped recall model")
    keys = [_read_gaps(count, stream) for _, count, _ in headers]
    length_start = stream.tell()
    symbol_start = length_start + sum(count for _, count, _ in headers)
    weight_start = symbol_start + sum(entries for _, _, entries in headers)
    if weight_start + sum(entries for _, _, entries in headers) != len(raw):
        raise ValueError("invalid grouped recall size")
    expanded = bytearray(raw[:prefix_end])
    for (header, count, entries), layer_keys in zip(headers, keys, strict=True):
        lengths = np.frombuffer(raw, np.uint8, count, length_start)
        ends = lengths.cumsum(dtype='<u4')
        if not np.all(lengths) or ends[-1] != entries:
            raise ValueError("invalid grouped recall row lengths")
        weights = np.empty(entries, dtype=np.uint8)
        weights[_rank_order(lengths)] = np.frombuffer(raw, np.uint8, entries, weight_start)
        expanded.extend(header+layer_keys.tobytes()+ends.tobytes()
                        +raw[symbol_start:symbol_start+entries]+weights.tobytes())
        length_start += count
        symbol_start += entries
        weight_start += entries
    return Recall.unpack(expanded, max(len(expanded), 4096+4*width))


def group_compact(payload):
    """Recompress an existing native checkpoint without changing model values."""
    if not payload.startswith(MAGIC):
        raise ValueError("expected an original compact recall payload")
    grouped = _split_layers(_decompress(payload, MAGIC))
    packed = lzma.compress(grouped, filters=[dict(id=lzma.FILTER_LZMA2, preset=6, lc=0, pb=0)])
    return GROUPED_MAGIC + packed


def unpack_compact(payload):
    """Rebuild the normal Recall payload, preserving every quantized update."""
    if payload.startswith(GROUPED_MAGIC):
        raw = _decompress(payload, GROUPED_MAGIC)
        try:
            return _unpack_grouped(raw)
        except (IndexError, struct.error) as exc:
            raise ValueError("truncated grouped recall data") from exc
    if not payload.startswith(MAGIC):
        raise ValueError("invalid compact recall header")
    raw = _decompress(payload, MAGIC)
    stream = io.BytesIO(raw)

    def read(count):
        buf = stream.read(count)
        if len(buf)!=count:
            raise ValueError("truncated compact recall model")
        return buf

    header = read(4)
    width,depth = struct.unpack('<HH',header)
    expanded = bytearray(header+read(4*(width+256+340)))
    for _ in range(depth):
        header = read(LAYER_HEADER.size)
        column,count,entries = LAYER_HEADER.unpack(header)
        if (column>=width or not 0<count<=entries<=len(raw)//2 or
                len(expanded)+LAYER_HEADER.size+8*count+2*entries>MAX_EXPANDED):
            raise ValueError("invalid compact recall dimensions")
        keys = _read_gaps(count,stream)
        lengths = np.frombuffer(read(count),dtype=np.uint8)
        ends = lengths.cumsum(dtype='<u4')
        if not np.all(lengths) or ends[-1]!=entries:
            raise ValueError("invalid compact recall row lengths")
        symbols = read(entries)
        weights = np.empty(entries,dtype=np.uint8)
        weights[_rank_order(lengths)] = np.frombuffer(read(entries),dtype=np.uint8)
        expanded.extend(header+keys.tobytes()+ends.tobytes()+symbols+weights.tobytes())
    if stream.read(1):
        raise ValueError("unexpected compact recall data")
    return Recall.unpack(expanded, max(len(expanded),4096+4*width))
