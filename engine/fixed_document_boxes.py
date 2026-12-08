"""Fixed-width document packing and document-isolated Megatron FlashAttention."""
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.packed_seq_params import PackedSeqParams

from common import CONTEXT, EOS
from megatron_model import PackedMegatronGPT


def fixed_row_segments(data, row, count):
    """One input per original target, starting each intersecting document independently."""
    base = int(row)*CONTEXT
    payload = data.train[int(row):int(row)+1,1:][0,:count]
    doc = int(data.ends.searchsorted(np.uint64(base),side='right'))
    offset = 0
    segments = []
    while offset<count:
        end = min(int(count),int(data.ends[doc])-base)
        start_of_doc = int(data.ends[doc-1]) if doc else 0
        ids = np.empty(end-offset+1,dtype=payload.dtype)
        ids[0] = EOS if base+offset==start_of_doc else data.train[int(row)-1:int(row),1:][0,-1]
        ids[1:] = payload[offset:end]
        segments.append((ids,0))
        doc += 1
        offset = end
    return segments


def plan_boxes(data, begin, batch, rank, world, carry):
    rows = [(data.order[i],int(data.valid[i]))
            for i in range(begin+rank,min(len(data.order),begin+batch),world) if data.valid[i]>0]
    if not carry:
        return [fixed_row_segments(data,row,n) for row,n in rows]
    windows = [piece for row,n in rows for piece in data.examples(row,n)]
    windows.sort(key=lambda x:len(x[0]),reverse=True)
    free, boxes = [], []
    for piece in windows:
        length = len(piece[0])-1
        if not 0<length<=CONTEXT:
            raise ValueError('Window outside box size')
        best = min(((space,i) for i,space in enumerate(free) if space>=length),default=None)
        if best is None:
            free.append(CONTEXT-length)
            boxes.append([piece])
        else:
            _,i=best
            free[i]-=length
            boxes[i].append(piece)
    return boxes


@dataclass
class BoxParams(PackedSeqParams):
    native_strict: bool = False
    starts: torch.Tensor = None
    q_indices: torch.Tensor = None
    kv_indices: torch.Tensor = None
    shifted_cu: torch.Tensor = None
    shifted_max: int = 0


def collate_boxes(boxes, strict, device='cuda', width=CONTEXT, native_strict=False):
    # Flatten complete boxes for THD kernels. Every segment, including a padding
    # tail, gets its own positions and its own cumulative-length interval.
    size=max(1,len(boxes))*width
    ids=np.full(size,EOS,dtype=np.int64)
    labels=ids.copy()
    positions=np.empty(size,dtype=np.int64)
    valid=np.zeros(size,dtype=np.bool_)
    lengths=[]
    cursor=0
    for i,box in enumerate(boxes or [[]]):
        for tokens,warm in box:
            n=len(tokens)-1
            if not 0<=warm<n or cursor+n>(i+1)*width:
                raise ValueError('Invalid packed segment')
            ids[cursor:cursor+n]=tokens[:-1]
            labels[cursor:cursor+n]=tokens[1:]
            positions[cursor:cursor+n]=np.arange(n)
            valid[cursor+warm:cursor+n]=True
            lengths.append(n)
            cursor+=n
        pad=(i+1)*width-cursor
        if pad:
            positions[cursor:cursor+pad]=np.arange(pad)
            lengths.append(pad)
            cursor+=pad
    def to_device(x):
        return torch.from_numpy(x).to(device)
    ends=np.cumsum([0]+lengths,dtype=np.int32)
    cu=to_device(ends)
    params=BoxParams(qkv_format='thd',cu_seqlens_q=cu,cu_seqlens_kv=cu,
                     max_seqlen_q=max(lengths),max_seqlen_kv=max(lengths))
    if native_strict:
        if not strict:
            raise ValueError('Native strict boundaries require strict attention')
        # Each document of length L describes (L, L-1) queries and keys.
        # A second interval with (0, 1) consumes the unused final KV in place.
        # Bottom-right causal alignment in the first interval gives j <= i-1.
        params.native_strict=True
        q_ends=np.repeat(ends[1:],2)
        k_ends=q_ends.copy()
        k_ends[::2]-=1
        params.cu_seqlens_q=to_device(np.concatenate((ends[:1],q_ends)))
        params.cu_seqlens_kv=to_device(np.concatenate((ends[:1],k_ends)))
        params.max_seqlen_kv=max(1,params.max_seqlen_q-1)
        params.starts=to_device(ends[:-1].astype(np.int64))
    elif strict:
        # An interval of length one has no allowed KV. It has no shifted query.
        query_indices=np.flatnonzero(positions!=0)
        params.starts=to_device(ends[:-1].astype(np.int64))
        params.q_indices=to_device(query_indices)
        params.kv_indices=to_device(query_indices-1)
        shifted=[n-1 for n in lengths if n>1]
        params.shifted_cu=to_device(np.cumsum([0]+shifted,dtype=np.int32))
        params.shifted_max=max(shifted,default=0)
    return (to_device(ids)[None],to_device(labels)[None],to_device(positions)[None],
            to_device(valid)[None],params)


class BoxFlash(nn.Module):
    def __init__(self,strict,native_strict=False):
        super().__init__()
        if native_strict and not strict:
            raise ValueError('Native strict masking requires diagonal-free attention')
        self.repack=strict and not native_strict
        self.native_strict=native_strict

    def forward(self,query,key,value,attention_mask,attn_mask_type=None,attention_bias=None,packed_seq_params=None):
        p=packed_seq_params
        if not isinstance(p,BoxParams) or attention_mask is not None or attention_bias is not None:
            raise ValueError('Expected isolated packed windows')
        if self.native_strict!=p.native_strict:
            raise ValueError('Incompatible document boundaries for this attention mask')
        if self.repack and not p.shifted_max:
            return (query+key+value)*0
        if self.repack:
            q=query.index_select(0,p.q_indices)
            k=key.index_select(0,p.kv_indices)
            v=value.index_select(0,p.kv_indices)
            cu_q=cu_k=p.shifted_cu
            max_q=max_k=p.shifted_max
        else:
            q,k,v=query,key,value
            cu_q,cu_k=p.cu_seqlens_q,p.cu_seqlens_kv
            max_q,max_k=p.max_seqlen_q,p.max_seqlen_kv
        # This is the varlen FlashAttention op used by PyTorch 2.7 nested SDPA.
        result=torch.ops.aten._flash_attention_forward.default(q,k,v,cu_q,cu_k,max_q,max_k,0.,True,False)[0]
        if self.repack:
            result=torch.zeros_like(query).index_copy_(0,p.q_indices,result)
        return result


def zero_segment_starts(module,args,kwargs,output):
    y,bias=output
    if bias is not None:
        y=y+bias
    return y.index_fill(0,kwargs['packed_seq_params'].starts,0),None


class BoxGPT(PackedMegatronGPT):
    def __init__(self,settings,variant,native_strict=False):
        # The per-segment projection hook handles every strict first position.
        super().__init__(settings,'vanilla')
        self.variant=variant
        for layer in self.decoder.layers:
            attn=layer.self_attention
            attn.core_attention=BoxFlash(variant=='diagonal_free',native_strict=native_strict)
            if variant=='diagonal_free':
                attn.register_forward_hook(zero_segment_starts,with_kwargs=True)

    def forward(self,ids,positions,params,labels=None):
        return GPTModel.forward(self,ids,positions,None,labels=labels,packed_seq_params=params)


def boxed_step(iterator,model):
    ids,labels,positions,valid,params=next(iterator)
    losses=model(ids,positions,params,labels=labels)
    def loss_func(values):
        total=values.masked_fill(~valid,0.).sum()
        count=valid.sum(dtype=torch.int)
        return total,count,torch.stack((total.detach().double(),count.double()))
    return losses,loss_func


def heldout_totals(model,data,rank,world):
    """Score the unchanged held-out windows, preserving their warmup and target masks."""
    strict=model.variant=='diagonal_free'
    totals=torch.zeros(2,device='cuda',dtype=torch.float64)
    indices=range(rank,len(data.dev),world)
    for start in range(0,len(indices),16):
        pieces=[]
        for i in indices[start:start+16]:
            warm,count=int(data.warmup[i]),int(data.dev_counts[i])
            pieces.append((data.dev[i,:warm+count+1],warm))
        width=sum(len(tokens)-1 for tokens,_ in pieces)
        ids,labels,pos,valid,params=collate_boxes([pieces],strict,width=width,native_strict=strict)
        losses=model(ids,pos,params,labels=labels)
        totals[0]+=losses.masked_fill(~valid,0).sum(dtype=torch.float64)
        totals[1]+=valid.sum()
    return totals


def boxed_backward(run_step,model,data,begin,batch,rank,world,carry,strict,native_strict=False,per_micro=16):
    boxes=plan_boxes(data,begin,batch,rank,world,carry)
    count=torch.tensor(max(1,(len(boxes)+per_micro-1)//per_micro),device='cuda',dtype=torch.int)
    dist.all_reduce(count,op=dist.ReduceOp.MAX)
    micros=count.item()
    batches=(collate_boxes(boxes[i*per_micro:(i+1)*per_micro],strict,native_strict=native_strict)
             for i in range(micros))
    reports=run_step(forward_step_func=boxed_step,data_iterator=batches,model=model,
                     num_microbatches=micros,seq_length=CONTEXT,micro_batch_size=per_micro,forward_only=False)
    total=torch.stack(reports).sum(0)
    dist.all_reduce(total)
    inputs=sum(len(tokens)-1 for box in boxes for tokens,_ in box)
    slots=(len(boxes)+max(0,micros-(len(boxes)+per_micro-1)//per_micro))*CONTEXT
    return total,micros,(len(boxes),inputs,slots)
