"""Publish a complete training state before changing the resume pointer."""
import json
import random

import numpy as np
import torch
import torch.distributed as dist
from megatron.core.tensor_parallel.random import get_cuda_rng_tracker

from common import dump, load


def save(path, payload):
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def save_checkpoint(out, model, optimizer, state, fingerprint, rank, world):
    local_rng = (torch.get_rng_state(), torch.cuda.get_rng_state(), np.random.get_state(),
                 random.getstate(), get_cuda_rng_tracker().get_states())
    states = [None] * world
    dist.all_gather_object(states, local_rng)
    if rank == 0:
        path = out / f"resume-{state['save_number'] % 2}.pt"
        save(path, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        state=state, rng=states, fingerprint=fingerprint))
        dump(out/'latest.json', dict(file=path.name, step=state['step'], tokens=state['tokens'],
                                     fingerprint=fingerprint))
    dist.barrier()


def trim_metrics(out, step):
    path = out/'metrics.jsonl'
    if not path.is_file():
        return
    tmp = path.with_suffix('.tmp')
    with path.open('rb') as src, tmp.open('wb') as dst:
        for line in src:
            if not line.endswith(b'\n') or json.loads(line)['step'] > step:
                break
            dst.write(line)
    tmp.replace(path)


def restore(out, model, optimizer, fingerprint, rank):
    latest = load(out/'latest.json')
    ckpt = torch.load(out/latest['file'], map_location='cpu', mmap=True, weights_only=False)
    state = ckpt['state']
    if (latest['fingerprint'] != fingerprint or ckpt['fingerprint'] != fingerprint
            or (latest['step'], latest['tokens']) != (state['step'], state['tokens'])):
        raise ValueError('Checkpoint and training recipe do not match')
    model.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    cpu, cuda, numpy_rng, py_rng, megatron_rng = ckpt['rng'][rank]
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(cuda)
    np.random.set_state(numpy_rng)
    random.setstate(py_rng)
    get_cuda_rng_tracker().set_states(megatron_rng)
    if rank == 0:
        trim_metrics(out, state['step'])
    return state
