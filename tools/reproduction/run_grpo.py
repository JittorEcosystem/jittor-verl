"""Reproduce the recorded GRPO configuration with maintained observation assets.

Outputs describe a fresh run, never the unavailable historical archive.
"""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def entry_receipt(run):
    spec = importlib.util.find_spec('verl')
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError('The pinned verl package must be installed')
    path = Path(next(iter(spec.submodule_search_locations))) / 'trainer/main_ppo.py'
    digest = file_digest(path)
    if digest != run['entry_source_sha256']:
        raise RuntimeError('Installed verl entry differs from the recorded source')
    return {'path': str(path.resolve()), 'sha256': digest}


def valid_cuda(records):
    return bool(records) and all(v.get('pointer_memory_type') == 2
                               and v.get('is_jittor_tensor') is True
                               and isinstance(v.get('GPU_UUID'), str)
                               and v['GPU_UUID'].startswith('GPU-') for v in records)


def training_numerics(execution):
    """Check the actual actor/reference scores and loss presented to backward."""
    import numpy as np
    losses = [json.loads(line) for path in execution.glob('training-diagnostic-*.jsonl')
              for line in path.read_text().splitlines()]
    losses = [record for record in losses if record.get('stage') == 'loss_before_backward']
    counts = {rank: sum(record.get('rank') == rank for record in losses) for rank in (0, 1)}
    bad_losses = sum(record.get('finite') is not True or record.get('value') is None
                     or not np.isfinite(record['value']) for record in losses)
    invalid = []
    for record in losses:
        ref = record.get('batch_reference', '')
        if not ref.startswith('batch-pid') or ref != Path(ref).name:
            invalid.append('missing batch reference')
            continue
        try:
            with np.load(execution/(ref+'.npz'), allow_pickle=False) as batch:
                for name in ('old_log_probs', 'ref_log_prob'):
                    key = name if name in batch else name+'.values'
                    values = batch[key]
                    if not values.size or not np.isfinite(values).all():
                        invalid.append(ref+':'+name)
        except (OSError, ValueError, KeyError) as exc:
            invalid.append(ref+':'+type(exc).__name__)
    return dict(losses_by_rank=counts, nonfinite_losses=int(bad_losses), invalid_score_fields=invalid,
                passed=all(counts.values()) and not bad_losses and not invalid)


def training_policy_signal(execution, required_steps=3):
    """Require real, finite advantages on valid response tokens before updates.

    An optimizer return or a KL-only parameter change cannot satisfy this
    necessary policy-signal check. Existing CUDA/gradient/update gates still
    apply separately. Diagnostic event order defines accumulation windows.
    """
    import numpy as np
    windows = {0: [], 1: []}
    invalid = []
    for path in sorted(execution.glob('training-diagnostic-*.jsonl')):
        pending = {}
        for number, line in enumerate(path.read_text().splitlines(), 1):
            try:
                record = json.loads(line)
            except ValueError:
                invalid.append(str(path.name) + ':' + str(number) + ':invalid JSON')
                continue
            stage = record.get('stage')
            if stage not in ('loss_before_backward', 'before_unscale'):
                continue
            rank = record.get('rank')
            if type(rank) is not int or rank not in windows:
                invalid.append(path.name + ':invalid rank')
                continue
            if stage == 'before_unscale':
                batches = pending.pop(rank, [])
                valid = bool(batches) and all(v['valid'] for v in batches)
                windows[rank].append(dict(microbatches=len(batches), valid=valid,
                    valid_tokens=sum(v['tokens'] for v in batches),
                    nonzero_advantage_tokens=sum(v['nonzero'] for v in batches)))
                continue
            reference = record.get('batch_reference', '')
            result = dict(valid=False, tokens=0, nonzero=0)
            if not reference.startswith('batch-pid') or reference != Path(reference).name:
                invalid.append(path.name + ':invalid batch reference')
            else:
                try:
                    with np.load(execution/(reference+'.npz'), allow_pickle=False) as batch:
                        def field(name):
                            key = name if name in batch else name+'.values'
                            return np.asarray(batch[key]).reshape(-1)
                        advantages, mask = field('advantages'), field('response_mask')
                        if (advantages.size and advantages.shape == mask.shape
                                and np.isfinite(advantages).all() and np.isfinite(mask).all()
                                and np.logical_or(mask == 0, mask == 1).all()):
                            selected = advantages[mask == 1]
                            result = dict(valid=bool(selected.size), tokens=int(selected.size),
                                          nonzero=int(np.count_nonzero(selected)))
                        if not result['valid']:
                            invalid.append(reference + ':invalid advantages/mask')
                except (OSError, ValueError, KeyError) as exc:
                    invalid.append(reference + ':' + type(exc).__name__)
            pending.setdefault(rank, []).append(result)
        if any(pending.values()):
            invalid.append(path.name + ':losses without a subsequent optimizer boundary')
    positive = {rank: sum(v['valid'] and v['nonzero_advantage_tokens'] > 0
                          for v in values) for rank, values in windows.items()}
    # Distributed gradients include all ranks. A rank with a zero local
    # advantage can still receive a genuine policy gradient from another rank.
    lengths = {len(values) for values in windows.values()}
    if len(lengths) != 1:
        invalid.append('rank optimizer window counts differ')
    global_windows = []
    for index in range(min(map(len, windows.values()))):
        local = [values[index] for values in windows.values()]
        global_windows.append(dict(valid=all(v['valid'] for v in local),
            nonzero_advantage_tokens=sum(v['nonzero_advantage_tokens'] for v in local)))
    global_positive = sum(v['valid'] and v['nonzero_advantage_tokens'] > 0
                          for v in global_windows)
    return dict(passed=not invalid and global_positive >= required_steps,
                required_global_steps=required_steps,
                positive_global_signal_windows=global_positive,
                global_windows=global_windows,
                positive_signal_windows_by_rank=positive,
                windows_by_rank=windows, invalid_records=invalid,
                scope='Global original advantages on valid response tokens; separately require actual CUDA gradients and parameter updates on every rank')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', default='0,1')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    if output == ROOT or ROOT in output.parents or output.exists():
        parser.error('Output must be a new directory outside the repository')
    for path in (args.model, args.train, args.validation):
        if not path.exists():
            parser.error('Missing model/data: ' + str(path))
    gpu_ids = [value.strip() for value in args.gpus.split(',')]
    if len(gpu_ids) != 2 or not all(gpu_ids) or len(set(gpu_ids)) != 2:
        parser.error('This representative configuration requires two distinct GPUs')
    args.gpus = ','.join(gpu_ids)
    run = json.loads((ROOT/'support/results.json').read_text())['runtime_runs']['official-example-task02-job159415']
    command = shlex.split(run['command'])
    replacements = {'MODEL': str(args.model.resolve()), 'TRAIN_PARQUET': str(args.train.resolve()),
                    'VALIDATION_PARQUET': str(args.validation.resolve())}
    overrides = []
    for token in command[3:]:
        if 'RAY_ADDRESS' in token or 'CASE_ASSET' in token:
            continue
        if token.startswith('actor_rollout_ref.actor.optim.optimizer_impl='):
            token = 'actor_rollout_ref.actor.optim.optimizer_impl=grpo_observer'
        if token.startswith('actor_rollout_ref.actor.optim.optimizer='):
            token = 'actor_rollout_ref.actor.optim.optimizer=ObservedAdamW'
        token = re.sub(r'\$\{([^}]+)\}', lambda m: replacements[m.group(1)], token)
        overrides.append(token)
    env = os.environ.copy()
    worker_env = {'JITTOR_TORCH_SHIM': '1', 'VERL_DEVICE': 'cuda',
                  'JITTOR_VERL_HF_ASYNC_ROLLOUT': '1', 'JITTOR_VERL_FSDP2_RESIDENT_REFERENCE': '1',
                  'JITTOR_VERL_RAY_CUDA_CONTEXT': '1', 'JITTOR_VERL_HF_ASYNC_EVIDENCE': '1',
                  'JITTOR_TORCH_DISTRIBUTED_AUTO_INIT': '1', 'JT_BUILD_USE_NCCL': '1',
                  'JITTOR_DIST_RENDEZVOUS_DIR': str(output/'nccl'),
                  'JT_BACKEND_FALLBACK': 'error', 'JT_USE_CUDA': '1',
                  'VERL_REPRO_REQUIRE_JITTOR': '1',
                  'VERL_REPRO_DIAGNOSTICS': '1',
                  'VERL_CORRECT_JAGGED_POSITIONS': '1',
                  'JITTOR_VERL_TRANSFERQUEUE_NESTED': '1',
                  'JITTOR_VERL_EXECUTION_EVIDENCE_DIR': str(output/'execution'),
                  'VERL_REPRO_OUTPUT': str(output/'updates'), 'HF_HUB_OFFLINE': '1',
                  'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
                  'PYTHONPATH': os.pathsep.join((str(ROOT), str(Path(__file__).resolve().parent)))}
    # Propagate explicit SDK settings into Ray workers as well as the driver.
    for key, value in env.items():
        if key.startswith(('JT_BUILD_', 'JT_USE_', 'JITTOR_')) or key in (
                'LD_LIBRARY_PATH', 'CUDA_HOME', 'VERL_REPRO_STACK_INTERVAL',
                'NCCL_DEBUG', 'NCCL_DEBUG_SUBSYS', 'NCCL_DEBUG_FILE'):
            worker_env.setdefault(key, value)
    # Ray appends a session/socket suffix; long artifact paths exceed AF_UNIX's limit.
    ray_tmp = tempfile.mkdtemp(prefix='jv-ray-', dir='/tmp')
    env.update(worker_env, CUDA_VISIBLE_DEVICES=args.gpus, RAY_TMPDIR=ray_tmp)
    overrides += ['ray_kwargs.ray_init.num_cpus=8',
                  'hydra.run.dir=' + str(output/'hydra'),
                  'trainer.default_local_dir=' + str(output/'checkpoints'),
                  'trainer.rollout_data_dir=' + str(output/'rollouts')]
    overrides += ['++ray_kwargs.ray_init.runtime_env.env_vars.' + key + '=' + json.dumps(value)
                  for key, value in worker_env.items()]
    command = [sys.executable, '-m', 'verl.trainer.main_ppo', *overrides]
    output.mkdir(parents=True)
    manifest = {'command': command, 'worker_env': worker_env, 'gpus': args.gpus, 'ray_tmp': ray_tmp,
                'scope': 'Fresh two-GPU three-step functional GRPO; not historical replay or numerical/performance acceptance',
                'input_sha256': {str(p.resolve()): file_digest(p) for p in (args.train, args.validation)},
                'model_sha256': {str(p.relative_to(args.model)): file_digest(p) for p in args.model.rglob('*') if p.is_file() and '.cache' not in p.parts},
                'recorded_upstream_commit': run['upstream_commit'],
                'verified_entry': entry_receipt(run),
                'integration_commit': subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                'integration_diff': subprocess.check_output(['git', '-C', str(ROOT), 'diff', 'HEAD', '--binary'], text=True),
                'integration_source_sha256': {str(p.relative_to(ROOT)): file_digest(p)
                    for folder in ('jittor_verl', 'tools/reproduction')
                    for p in (ROOT/folder).rglob('*.py')},
                'launcher_sha256': file_digest(Path(__file__)),
                'observer_sha256': file_digest(Path(__file__).with_name('grpo_observer.py'))}
    manifest['packages'] = {name: {'version': importlib.metadata.version(name),
                                  'direct_url': importlib.metadata.distribution(name).read_text('direct_url.json')}
                            for name in ('jittor', 'jittor-compat', 'jittor-verl', 'jittor-tensordict',
                                         'verl', 'tensordict', 'TransferQueue', 'transformers',
                                         'peft', 'datasets', 'ray')}
    manifest['installed_versions'] = {d.metadata['Name']: d.version
                                      for d in importlib.metadata.distributions() if d.metadata['Name']}
    (output/'launch.json').write_text(json.dumps(manifest, indent=2)+'\n')
    if args.dry_run:
        print(output/'launch.json')
        return 0
    with (output/'driver.log').open('w') as log:
        result = subprocess.run(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    records = []
    for path in (output/'updates').glob('*.jsonl'):
        records += [json.loads(line) for line in path.read_text().splitlines()]
    updates = {rank: max((r['step'] for r in records if r['rank'] == rank), default=0) for rank in (0, 1)}
    observations_valid = bool(records) and all(
        r.get('backend') == 'jittor' and r.get('all_gradients_parameters_finite') is True
        and r.get('changed_parameters', 0) > 0 and r.get('gradients', 0) > 0
        and r.get('fallback_before') == r.get('fallback_after') == 0
        and valid_cuda(r.get('cuda')) and valid_cuda(r.get('gradient_cuda'))
        and {v['GPU_UUID'] for v in r['cuda']} == {v['GPU_UUID'] for v in r['gradient_cuda']}
        for r in records)
    rollouts = [json.loads(line) for path in (output/'execution').glob('rollout-*.jsonl')
                for line in path.read_text().splitlines()]
    rollout_valid = len(rollouts) >= 12 and all(
        valid_cuda([r.get('logits', {})]) and r.get('response_tokens', 0) > 0
        and all(r.get(key, {}).get('kind') == 'actual_jittor_counter'
                and r[key].get('count') == 0 for key in ('fallback_before', 'fallback_after'))
        for r in rollouts)
    devices = {rank: sorted({v['GPU_UUID'] for r in records if r['rank'] == rank
                            for v in r.get('cuda', []) if isinstance(v.get('GPU_UUID'), str)})
               for rank in (0, 1)}
    distinct_devices = (all(len(v) == 1 for v in devices.values())
                        and len({value for values in devices.values() for value in values}) == 2)
    numerics = training_numerics(output/'execution')
    policy_signal = training_policy_signal(output/'execution')
    passed = (result.returncode == 0 and all(n >= 3 for n in updates.values())
              and observations_valid and distinct_devices and rollout_valid and numerics['passed']
              and policy_signal['passed'])
    proof = dict(driver_exit_code=result.returncode, effective_updates_by_rank=updates,
                 optimizer_calls_by_rank={rank: sum(r['rank'] == rank for r in records) for rank in (0, 1)},
                 bounded_training_passed=passed, functional_training_passed=False,
                 functional_acceptance_limitation='Whole-flow zero fallback is not yet audited',
                 historical_replay=False,
                 training_numerics=numerics, policy_signal=policy_signal,
                 gpu_uuids_by_rank=devices, distinct_rank_devices=distinct_devices,
                 rollout_observations=len(rollouts), rollout_observations_valid=rollout_valid,
                 zero_fallback_scope='Observed rollout generation and optimizer-worker counters only',
                 whole_flow_zero_fallback_verified=False,
                 numerical_comparison_passed=False, performance_acceptance_passed=False)
    (output/'proof.json').write_text(json.dumps(proof, indent=2)+'\n')
    print(json.dumps(proof))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
