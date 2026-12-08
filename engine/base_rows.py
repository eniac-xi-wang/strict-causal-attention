"""Frozen order and parent release payload reader."""
import hashlib

import numpy as np

from common import CONTEXT, DATA, load


class Rows:
    def __init__(self,scope,goal,seed):
        self.root=DATA/scope
        self.manifest=load(self.root/'manifest.json')
        m=self.manifest;info=m['splits']['train']
        if m['scope']!=scope or m['status']!='complete' or info['targets']<goal or m['row_length']!=2049:
            raise ValueError('incompatible packed data or insufficient targets')
        # Only full rows enter the shared shuffled prefix. The final partial pool
        # row is unnecessary because the full pool has >1.6B targets of headroom.
        n=info['targets']//CONTEXT
        if n*CONTEXT<goal:raise ValueError('insufficient full records')
        membership=(goal+CONTEXT-1)//CONTEXT
        primary=np.random.default_rng(20261121).permutation(n)[:membership]
        self.order=primary
        self.valid=np.full(membership,CONTEXT,dtype='int32')
        self.valid[-1]=goal-(membership-1)*CONTEXT
        if seed!=20261121:
            permutation=np.random.default_rng(seed).permutation(membership)
            self.order=primary[permutation];self.valid=self.valid[permutation]
        self.order_hash=hashlib.sha256(self.order.astype('<i8').tobytes()+self.valid.astype('<i4').tobytes()).hexdigest()
        self.train=np.memmap(self.root/'train.bin',dtype='<u2',mode='r',shape=(info['rows'],2049))
        self.dev=np.memmap(self.root/'dev.bin',dtype='<u2',mode='r').reshape(-1,2049)
        self.dev_counts=np.memmap(self.root/'dev.lengths.bin',dtype='<u2',mode='r')
        if len(self.dev)!=len(self.dev_counts):raise ValueError('invalid dev split')
