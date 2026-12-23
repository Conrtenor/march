"""Reclaim large, temporary benchmark arrays when their final view is released."""

import math
import mmap

import numpy as np


def scratch_array(shape,dtype):
    size=math.prod(shape)*np.dtype(dtype).itemsize
    if size<8*1024**2:
        return np.empty(shape,dtype)
    return np.ndarray(shape,dtype,buffer=mmap.mmap(-1,size))


def sample_rows(rows,indices):
    shape=(len(indices),rows.shape[1])
    if math.prod(shape)*rows.itemsize<8*1024**2:
        return rows[indices]
    result=scratch_array(shape,rows.dtype)
    for start in range(0,len(indices),4096):
        batch=slice(start,start+4096)
        result[batch]=rows[indices[batch]]
    return result
