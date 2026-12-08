"""Nonoverlapping supervised spans with left context from the same source document."""
import numpy as np

from common import CONTEXT, EOS

VERSION = 'document-v2'
HISTORY = 256  # Includes the input immediately before the first supervised label.


def slices(start, stop):
    while start < stop:
        left = max(-1, start-HISTORY)  # -1 denotes the document's true BOS.
        end = min(stop, left+CONTEXT+1)
        yield left, start, end
        start = end


def window(payload, bos):
    if not bos:
        return payload
    return np.concatenate((np.asarray([EOS], dtype='<u2'), payload))
