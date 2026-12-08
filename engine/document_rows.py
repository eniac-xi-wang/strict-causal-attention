"""Use physical row IDs as budget units; each model example has one source document."""
import numpy as np

from common import CONTEXT, DATA, load, sha
from document_windows import HISTORY, VERSION, slices, window
from base_rows import Rows


class DocumentRows(Rows):
    def __init__(self, scope, goal, seed):
        super().__init__(scope,goal,seed)
        parent=self.root
        self.root=DATA/VERSION/scope
        self.manifest=load(self.root/'manifest.json')
        m=self.manifest
        if (m['version']!=VERSION or m['scope']!=scope or m['history_inputs']!=HISTORY or
                m['parent_manifest']!=sha(parent/'manifest.json') or m['status']!='complete'):
            raise ValueError('Unmatched document recipe')
        self.ends=np.memmap(self.root/'train.ends.bin',dtype='<u8',mode='r')
        self.dev=np.memmap(self.root/'dev.bin',mode='r',dtype='<u2').reshape(-1,CONTEXT+1)
        self.dev_counts=np.fromfile(self.root/'dev.lengths.bin',dtype='<u2')
        self.warmup=np.fromfile(self.root/'dev.warmup.bin',dtype='<u2')
        if len(self.dev)!=len(self.dev_counts) or len(self.dev)!=len(self.warmup):
            raise ValueError('Wrong document evaluation geometry')

    def examples(self, row, count):
        begin=int(row)*CONTEXT
        limit=begin+int(count)
        doc=int(self.ends.searchsorted(np.uint64(begin),side='right'))
        while begin<limit:
            lo=int(self.ends[doc-1]) if doc else 0
            end=min(limit,int(self.ends[doc]))
            for left, start, stop in slices(begin-lo,end-lo):
                a,b=lo+max(0,left),lo+stop
                first,last=a//CONTEXT,(b-1)//CONTEXT
                # The old physical BOS column is metadata, outside the source payload.
                payload=self.train[first:last+1,1:].reshape(-1)[a%CONTEXT:a%CONTEXT+b-a]
                yield window(payload,left==-1),start-left-1
            begin=end
            doc+=1
