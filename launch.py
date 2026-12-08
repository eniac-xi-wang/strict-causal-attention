"""Launch single-node pretraining with one visible GPU per worker."""
import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SIZES = ('200m', '400m', '800m', '1.6b')
ARMS = ('vanilla', 'diagonal_free')


def required_data(root):
    files = {
        'full': ('manifest.json', 'train.bin', 'dev.bin', 'dev.lengths.bin'),
        'document-v2/full': ('manifest.json', 'train.ends.bin', 'dev.bin', 'dev.lengths.bin', 'dev.warmup.bin'),
        'document-v2-33b/full': ('manifest.json', 'train.ends.bin', 'train.suffix.bin'),
    }
    missing = [str(root/folder/name) for folder, names in files.items() for name in names
               if not (root/folder/name).is_file()]
    if missing:
        raise ValueError('Missing prepared data files:\n' + '\n'.join(missing))


def gpu_ids():
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is None:
        visible = subprocess.check_output(['nvidia-smi', '--query-gpu=index',
                                           '--format=csv,noheader,nounits'], text=True).replace('\n', ',')
    ids = [gpu.strip() for gpu in visible.split(',') if gpu.strip()]
    if len(ids) < 4 or len(set(ids)) != len(ids) or '-1' in ids:
        raise ValueError('Each model needs four distinct visible GPUs')
    return ids


def lock_file(stack, path, wait=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = stack.enter_context(path.open('a'))
    fcntl.flock(handle, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle.fileno()


def load(path):
    return json.loads(path.read_text())


def check_pair(root):
    paths = [root/arm/'init.json' for arm in ARMS]
    if all(path.is_file() for path in paths):
        left, right = map(load, paths)
        for field in ('init_sha256', 'order_sha256', 'manifest_sha256', 'config'):
            if left[field] != right[field]:
                raise ValueError(f'Paired runs differ in {field}')


def run_group(size, assignments, python, out, env, resume, scheduler, port):
    pending = []
    goal = load(ROOT/'configs'/(size+'.json'))['training']['target_tokens']
    for arm, devices in assignments:
        dest = out/arm
        if dest.exists() and not resume:
            raise FileExistsError(f'{dest} already exists; use --resume or another DF_RUN_ROOT')
        if (dest/'complete.json').is_file():
            complete = load(dest/'complete.json')
            if complete['tokens'] != goal or not (dest/complete['checkpoint']).is_file() or not (dest/'init.json').is_file():
                raise ValueError(f'Incomplete final state in {dest}')
            if load(dest/'init.json')['config'] != load(ROOT/'configs'/(size+'.json')):
                raise ValueError(f'Different recipe in {dest}')
            continue
        pending.append((arm, devices))
    if not pending:
        check_pair(out)
        return
    processes = []
    with ExitStack() as stack:
        local_locks = {}
        if scheduler is None:
            for gpu in sorted({gpu for _, devices in pending for gpu in devices}):
                local_locks[gpu] = lock_file(stack, Path('/tmp')/f'df-pretrain-{os.getuid()}'/(gpu+'.lock'))
        try:
            for arm, devices in pending:
                dest = out/arm
                dest.mkdir(parents=True, exist_ok=resume)
                for rank, gpu in enumerate(devices):
                    rank_env = dict(env, CUDA_VISIBLE_DEVICES=gpu, RANK=str(rank), WORLD_SIZE='4',
                                    LOCAL_RANK='0', MASTER_ADDR='127.0.0.1',
                                    MASTER_PORT=str(port + ARMS.index(arm)))
                    command = [python, '-Bu', str(ROOT/'engine/megatron_train.py'), '--config',
                               str(ROOT/'configs'/(size+'.json')), '--variant', arm, '--out', str(dest)]
                    if resume:
                        command.append('--resume')
                    if scheduler:
                        command = [sys.executable, str(scheduler), '--gpu', gpu, '--lease',
                                   str(dest/f'lease-{rank}.json'), '--', *command]
                    log = dest/f'rank-{rank}.log'
                    stream = stack.enter_context(log.open('ab'))
                    proc = subprocess.Popen(command, env=rank_env, cwd=ROOT, stdout=stream,
                                            stderr=subprocess.STDOUT,
                                            pass_fds=() if scheduler else (local_locks[gpu],))
                    processes.append((proc, log))
                print(f'{size} {arm}: GPUs {",".join(devices)}, output {dest}', flush=True)
            paired = False
            while processes:
                for proc, log in processes[:]:
                    code = proc.poll()
                    if code is not None:
                        if code:
                            raise RuntimeError(f'Worker exited with status {code}; see {log}')
                        processes.remove((proc, log))
                if not paired and all((out/a/'init.json').is_file() for a in ARMS):
                    check_pair(out)
                    paired = True
                if processes:
                    time.sleep(1)
            for arm, _ in pending:
                if load(out/arm/'complete.json')['tokens'] != goal:
                    raise RuntimeError(f'{size}/{arm} did not reach its token budget')
        finally:
            for proc, _ in processes:
                if proc.poll() is None:
                    proc.terminate()
            for proc, _ in processes:
                try:
                    proc.wait(timeout=65)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def main():
    cli = argparse.ArgumentParser(description='Train Vanilla and DF with the unfused Q/K RMSNorm recipe.')
    cli.add_argument('size', type=str.lower, choices=(*SIZES, 'all'))
    cli.add_argument('variant', choices=('both', 'vanilla', 'df', 'diagonal_free'), nargs='?', default='both')
    cli.add_argument('--resume', action='store_true')
    args = cli.parse_args()
    data = Path(os.environ.get('DF_DATA_ROOT', ROOT/'data')).expanduser().resolve()
    required_data(data)
    devices = gpu_ids()
    explicit = os.environ.get('DF_GPU_SCHEDULER')
    scheduler = Path(explicit).expanduser().resolve() if explicit else None
    if scheduler and (not scheduler.is_file() or any(not i.isdecimal() for i in devices)):
        raise ValueError('The GPU lease helper needs a valid path and physical GPU indices')
    out = Path(os.environ.get('DF_RUN_ROOT', ROOT/'runs')).expanduser().resolve()
    python = subprocess.check_output(['bash', str(ROOT/'launcher/runtime.sh')], text=True).strip()
    env = dict(os.environ, DF_DATA_ROOT=str(data), PYTHONDONTWRITEBYTECODE='1',
               CUDA_DEVICE_MAX_CONNECTIONS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8',
               TORCH_NCCL_ASYNC_ERROR_HANDLING='1', NCCL_ALGO='Ring', NCCL_PROTO='Simple',
               TORCH_COMPILE_DISABLE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
    arms = ARMS if args.variant == 'both' else ('diagonal_free' if args.variant == 'df' else args.variant,)
    base_port = int(os.environ.get('DF_BASE_PORT', '29810'))
    sizes = SIZES if args.size == 'all' else (args.size,)
    for size in sizes:
        run = out/size
        with ExitStack() as stack:
            lock_file(stack, run/'.launcher.lock', wait=False)
            groups = [[(arm, devices[:4])] for arm in arms]
            if len(arms) == 2 and len(devices) >= 8:
                groups = [[(arms[0], devices[:4]), (arms[1], devices[4:8])]]
            for group in groups:
                run_group(size, group, python, run, env, args.resume, scheduler,
                          base_port + 2*SIZES.index(size))


if __name__ == '__main__':
    def interrupt(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
