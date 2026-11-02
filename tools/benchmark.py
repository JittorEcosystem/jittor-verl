"""Measure common upstream public operations; reports are not support acceptance."""
import argparse
import json
from pathlib import Path
import statistics
import time
from upstream_inventory import ROOT, LIBRARY, check

TASKS = ('grpo', 'gae') if LIBRARY == 'verl' else ('index', 'stack', 'select')

def positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError('must be positive')
    return value

def task(torch, task_name, device, batch, width):
    if task_name not in TASKS:
        raise ValueError('Unsupported task')
    if LIBRARY == 'verl':
        from verl.trainer.ppo.core_algos import compute_gae_advantage_return, compute_grpo_outcome_advantage
        import numpy as np
        rewards = torch.randn(batch, width, device=device)
        mask = torch.ones(batch, width, device=device)
        if task_name == 'grpo':
            if batch % 4:
                raise ValueError('GRPO batch must be divisible by 4 (four responses per prompt)')
            groups = np.arange(batch) // 4
            return lambda: compute_grpo_outcome_advantage(rewards, mask, groups)
        values = torch.randn(batch, width, device=device)
        return lambda: compute_gae_advantage_return(rewards, values, mask, gamma=1.0, lam=0.95)
    from tensordict import TensorDict
    data = TensorDict({'observation': torch.randn(batch, width, device=device),
                       'reward': torch.randn(batch, 1, device=device)}, batch_size=[batch], device=device)
    if task_name == 'index':
        return lambda: data[:batch // 2].clone()
    if task_name == 'select':
        return lambda: data.select('observation').clone()
    return lambda: torch.stack([data, data], dim=0)

def verify_output(output, device):
    if hasattr(output, 'values'):
        values = list(output.values())
    elif isinstance(output, (tuple, list)):
        values = list(output)
    else:
        values = [output]
    if not values or any(str(v.device).split(':')[0] != device for v in values):
        raise RuntimeError('Task output placement differs from requested device')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=['jittor', 'torch'], required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--task', choices=TASKS, required=True)
    p.add_argument('--batch', type=positive, default=32)
    p.add_argument('--width', type=positive, default=128)
    p.add_argument('--warmup', type=positive, default=5)
    p.add_argument('--iterations', type=positive, default=20)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.batch < 2 or (a.task == 'grpo' and a.batch % 4):
        p.error('batch must be >=2; GRPO requires a multiple of 4')
    if a.output.exists() or ROOT in a.output.resolve().parents or a.output.resolve() == ROOT:
        p.error('Output must be a new file outside the repository')
    lock = check()
    from runtime_context import runtime, synchronize
    with runtime(a.backend, a.device, LIBRARY, lock['version']) as (torch, jt, identity):
        torch.manual_seed(a.seed)
        operation = task(torch, a.task, a.device, a.batch, a.width)
        for _ in range(a.warmup):
            output = operation()
            verify_output(output, a.device)
            synchronize(torch, jt, a.device)
        samples = []
        for _ in range(a.iterations):
            synchronize(torch, jt, a.device)
            start = time.perf_counter()
            output = operation()
            synchronize(torch, jt, a.device)
            samples.append(time.perf_counter() - start)
            verify_output(output, a.device)
        record = dict(identity, kind='microbenchmark', task=a.task, shape=[a.batch, a.width],
                      seed=a.seed, warmup=a.warmup, iterations=a.iterations, seconds=samples,
                      median_seconds=statistics.median(samples),
                      input_rows_per_second=a.batch/statistics.median(samples), upstream_commit=lock['commit'],
                      acceptance='Timing only; no numerical oracle comparison or end-to-end training claim.')
    record.update(identity)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as handle:
        json.dump(record, handle, indent=2)
        handle.write('\n')
    print(json.dumps({k: record[k] for k in ('task','median_seconds','input_rows_per_second')}))
if __name__ == '__main__':
    main()
