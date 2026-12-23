"""Compare frozen discovery models against the same file-disjoint byte benchmark."""
import numpy as np



def count(p,y):
    truth=p[np.arange(len(y)),y]
    ranks=((p>truth[:,None])|((p==truth[:,None])&(np.arange(256)<y[:,None]))).sum(1)+1
    loss=-np.log2(truth.clip(1e-30))
    return np.column_stack((np.ones(len(y)),ranks==1,ranks<=5,loss))


