"""Train frozen-protocol rows using the native Megatron Core schedule, DDP and optimizer."""
import argparse
import inspect
import json
import math
import os
import random
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import megatron.core as core
from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig, finalize_model_grads
from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

from common import HERE, SPEC, digest, dump, load, sha
from checkpoint import restore, save, save_checkpoint, trim_metrics
from extended_document_rows import ExtendedDocumentRows
from fixed_document_boxes import BoxGPT, boxed_backward, heldout_totals
from megatron_model import initialize_from, weight_digest
from model import learning_rate, seed_model


def initialize(seed, **rendezvous):
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    dist.init_process_group('nccl', timeout=timedelta(minutes=5), **rendezvous)
    parallel_state.initialize_model_parallel(1, 1)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    model_parallel_cuda_manual_seed(seed)


def destroy():
    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()


def optimizer_for(model, originals, t):
    config = OptimizerConfig(bf16=True, params_dtype=torch.bfloat16, lr=t['peak_lr'], min_lr=t['min_lr'],
                             weight_decay=t['weight_decay'], adam_beta1=t['betas'][0], adam_beta2=t['betas'][1],
                             adam_eps=t['eps'], clip_grad=t['gradient_clip_norm'])
    if 'config_overrides' in inspect.signature(get_megatron_optimizer).parameters:
        from megatron.core.optimizer import ParamKey, ParamPredicate
        key = ParamKey(predicate=ParamPredicate('ndim_below_two', lambda param: param.ndim < 2))
        opt = get_megatron_optimizer(config, [model], config_overrides={key: {'wd_mult': 0.0}})
    else:
        opt = get_megatron_optimizer(config, [model], no_weight_decay_cond=lambda name, param: param.ndim < 2)
    inner, = opt.chained_optimizers
    with torch.no_grad():
        for params, masters in zip(inner.float16_groups, inner.fp32_from_float16_groups):
            for param, master in zip(params, masters):
                master.copy_(originals[param])
    for group in opt.param_groups:
        group['weight_decay'] = t['weight_decay'] * group['wd_mult']
    return opt


@torch.no_grad()
def evaluate(model, data, rank, world):
    model.eval()
    totals = heldout_totals(model, data, rank, world)
    dist.all_reduce(totals)
    model.train()
    nll, count = totals.tolist()
    if count != data.manifest['splits']['dev']['targets'] or not math.isfinite(nll):
        raise ValueError('Invalid dev token accounting')
    return nll / count


def train(cfg, arm, out, resume):
    t = cfg['training']
    seed = t['init_seed']
    world, rank = dist.get_world_size(), dist.get_rank()
    batch, micro = t['global_sequences_per_update'], t['microbatch_sequences_per_gpu_default']
    if world != 4 or batch != micro * world * t['gradient_accumulation_steps_default']:
        raise ValueError('Invalid four-rank accumulation settings')
    data = ExtendedDocumentRows('full', t['target_tokens'], t['data_order_seed'])
    strict = arm == 'diagonal_free'
    source = seed_model(cfg['model'], arm, seed)
    raw = BoxGPT(cfg['model'], arm, native_strict=strict).to(device='cuda', dtype=torch.bfloat16)
    originals = initialize_from(source, raw)
    model = DistributedDataParallel(raw.config, DistributedDataParallelConfig(grad_reduce_in_fp32=True), raw)
    opt = optimizer_for(model, originals, t)
    del originals, source
    raw.config.no_sync_func = model.no_sync
    raw.config.finalize_model_grads_func = finalize_model_grads
    run_step = get_forward_backward_func()

    sources = sorted(HERE.glob('*.py')) + sorted((SPEC/'reference/diagonal_gpt').glob('*.py'))
    identity = dict(config=cfg, variant=arm, world=world, order_sha256=data.order_hash,
                    manifest_sha256=sha(data.root/'manifest.json'), torch=str(torch.__version__),
                    megatron=core.__version__, sources={str(p.relative_to(SPEC)): sha(p) for p in sources})
    fingerprint = digest(json.dumps(identity, sort_keys=True))
    init = out/'init.json'
    if rank == 0:
        if init.exists():
            if not resume or load(init)['fingerprint'] != fingerprint:
                raise ValueError('Existing run has a different recipe or needs --resume')
        elif (out/'latest.json').exists():
            raise ValueError('Checkpoint without initialization record')
        else:
            dump(init, dict(fingerprint=fingerprint, init_sha256=weight_digest(raw), **identity))
    dist.barrier()

    state = dict(tokens=0, cursor=0, step=0, save_number=0)
    if resume and (out/'latest.json').is_file():
        state = restore(out, raw, opt, fingerprint, rank)
    else:
        if resume and rank == 0:
            trim_metrics(out, 0)
        initial = evaluate(raw, data, rank, world)
        if rank == 0:
            dump(out/'initial-dev.json', dict(nll=initial))
    dist.barrier()

    while state['tokens'] < t['target_tokens']:
        begin, before = state['cursor'], state['tokens']
        valid = int(data.valid[begin:begin+batch].sum(dtype=np.int64))
        now, step = before + valid, state['step'] + 1
        lr = learning_rate(now, t)
        for group in opt.param_groups:
            group['lr'] = lr
        model.zero_grad_buffer()
        opt.zero_grad()
        start = time.monotonic()
        total, _, _ = boxed_backward(run_step, model, data, begin, batch, rank, world, False,
                                     strict, native_strict=strict, per_micro=micro)
        nll, count = total.tolist()
        if count != valid or valid <= 0 or not math.isfinite(nll):
            raise ValueError('Invalid training token accounting')
        ok, norm, _ = opt.step()
        if not ok or norm is None or not math.isfinite(norm):
            raise FloatingPointError('Megatron optimizer update failed')
        torch.cuda.synchronize()
        state.update(cursor=min(begin + batch, len(data.order)), step=step, tokens=now)
        record = dict(step=step, tokens=now, valid=valid, nll=nll/count, grad_norm=norm,
                      clipped=int(norm > t['gradient_clip_norm']), lr=lr, seconds=time.monotonic()-start)
        milestone = any(before < m <= now for m in t['fixed_checkpoint_target_tokens'])
        if milestone or before // t['dev_evaluation_every_targets'] != now // t['dev_evaluation_every_targets']:
            record['dev_nll'] = evaluate(raw, data, rank, world)
        if rank == 0:
            with (out/'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(record)+'\n')
            if milestone:
                save(out/f'weights-{now}.pt', dict(model=raw.state_dict(), tokens=now, variant=arm,
                                                   settings=cfg['model'], engine='megatron'))
        if milestone or step % t['resume_checkpoint_every_updates'] == 0 or now == t['target_tokens']:
            state['save_number'] += 1
            save_checkpoint(out, raw, opt, state, fingerprint, rank, world)
    if state['tokens'] != t['target_tokens'] or state['cursor'] != len(data.order):
        raise ValueError('Final budget mismatch')
    if rank == 0:
        dump(out/'complete.json', dict(**state, fingerprint=fingerprint, checkpoint=load(out/'latest.json')['file']))


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--config', type=Path, required=True)
    cli.add_argument('--variant', choices=('vanilla', 'diagonal_free'), required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--resume', action='store_true')
    args = cli.parse_args()
    cfg = load(args.config)
    if torch.cuda.device_count() != 1 or int(os.environ.get('WORLD_SIZE', 0)) != 4:
        raise ValueError('Expected four individually assigned GPU ranks')
    initialize(cfg['training']['init_seed'])
    try:
        train(cfg, args.variant, args.out, args.resume)
    finally:
        destroy()
