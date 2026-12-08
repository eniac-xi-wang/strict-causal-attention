"""Read the appended pool through the existing document-v2 window and loss-mask logic."""
import hashlib

import numpy as np

from common import CONTEXT, DATA, load, sha
from document_rows import DocumentRows
from pool_release import BASE, EXTENDED, SUFFIX_SEED


class JoinedPayloadRows:
    """Expose the physical payload-column slice used by DocumentRows.examples."""
    def __init__(self, parent, prefix, suffix):
        self.parent = parent
        self.prefix = prefix
        self.suffix = suffix

    def __getitem__(self, key):
        rows, columns = key
        if columns!=slice(1,None) or rows.step is not None:
            raise IndexError('Expected a contiguous slice of physical payload rows')
        a,b = rows.start,rows.stop
        if b<=self.prefix:
            return self.parent[a:b,1:]
        if a>=self.prefix:
            return self.suffix[a-self.prefix:b-self.prefix]
        return np.concatenate((self.parent[a:self.prefix,1:],self.suffix[:b-self.prefix]))


class ExtendedDocumentRows(DocumentRows):
    def __init__(self, scope, goal, seed, release=None):
        release = DATA/EXTENDED if release is None else release
        root = release/scope
        m = load(root/'manifest.json')
        if (m['parent_manifest']!=sha(DATA/BASE/scope/'manifest.json') or m['version']!=EXTENDED or
                m['scope']!=scope or m['status']!='complete' or goal<=0):
            raise ValueError('Invalid extended document release or token budget')
        if scope=='smoke':
            super().__init__(scope,goal,seed)
            self.root,self.manifest = root,m
            return
        n = m['splits']['train']['targets']//CONTEXT
        prefix = m['frozen_prefix_rows']
        if goal>n*CONTEXT or m['suffix_seed']!=SUFFIX_SEED:
            raise ValueError('Insufficient full rows or invalid suffix seed')
        extend = goal>prefix*CONTEXT
        super().__init__(scope,min(goal,prefix*CONTEXT),20261121 if extend else seed)
        if prefix!=self.manifest['splits']['train']['targets']//CONTEXT:
            raise ValueError('Frozen complete-row prefix changed')
        if extend:
            remaining = (goal+CONTEXT-1)//CONTEXT-prefix
            new = np.random.default_rng(SUFFIX_SEED).permutation(n-prefix)[:remaining]+prefix
            self.order = np.concatenate((self.order,new))
            self.valid = np.full(len(self.order),CONTEXT,dtype='<i4')
            self.valid[-1] = (goal-1)%CONTEXT+1
            if seed!=20261121:
                perm = np.random.default_rng(seed).permutation(len(self.order))
                self.order,self.valid = self.order[perm],self.valid[perm]
            checksum = hashlib.sha256(self.order.astype('<i8',copy=False).tobytes())
            checksum.update(self.valid.tobytes())
            self.order_hash = checksum.hexdigest()
        self.root,self.manifest = root,m
        suffix = np.memmap(root/'train.suffix.bin',dtype='<u2',mode='r').reshape(-1,CONTEXT)
        self.train = JoinedPayloadRows(self.train,prefix,suffix)
        self.ends = np.memmap(root/'train.ends.bin',dtype='<u8',mode='r')
        if len(suffix)+prefix!=m['splits']['train']['rows'] or int(self.ends[-1])!=m['splits']['train']['targets']:
            raise ValueError('Extended pool geometry mismatch')
