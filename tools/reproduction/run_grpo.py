"""Reproduce the recorded GRPO configuration with maintained observation assets.

Outputs describe a fresh run, never the unavailable historical archive.
"""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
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
    """Require complete windows with finite advantages on valid response tokens.

    Zero advantages are valid GRPO inputs, including equal-reward groups.
    Report nonzero counts without making them an acceptance requirement.
    CUDA, finite gradients and actual parameter updates remain separate gates.
    Diagnostic event order defines accumulation windows.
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
            if stage not in ('loss_before_backward', 'before_unscale', 'before_optimizer'):
                continue
            rank = record.get('rank')
            if type(rank) is not int or rank not in windows:
                invalid.append(path.name + ':invalid rank')
                continue
            if stage in ('before_unscale', 'before_optimizer'):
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
    global_valid = sum(v['valid'] for v in global_windows)
    return dict(passed=not invalid and global_valid >= required_steps,
                required_global_steps=required_steps,
                valid_global_windows=global_valid,
                zero_advantage_batches_allowed=True,
                positive_global_signal_windows=global_positive,
                global_windows=global_windows,
                positive_signal_windows_by_rank=positive,
                windows_by_rank=windows, invalid_records=invalid,
                scope='Finite original advantages on valid response tokens; zero-advantage batches allowed; separately require actual CUDA gradients and parameter updates on every rank')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', default='0,1')
    parser.add_argument('--responses-per-prompt', type=int, default=4)
    parser.add_argument('--max-response-length', type=int, default=512)
    parser.add_argument('--rollout-use-cache', choices=('0', '1'), default='1',
                        help='CUDA KV cache: 1 matches the validated representative configuration; 0 is an explicit uncached control')
    parser.add_argument('--fsdp-global-clip', choices=('0', '1'), default='0',
                        help='Opt in to the pinned private VERL CUDA clip consumer delegating to public sharded gradient clipping')
    parser.add_argument('--fp32-master-adamw', choices=('0', '1'), default='0',
                        help='Explicit public AdamW FP32 master/state chunks, CPU state at rest; model and clipped gradients remain FP16')
    parser.add_argument('--vector-fp16-logprobs', choices=('0', '1'), default='0',
                        help='Opt in to equivalent private FP16 whole-tensor log-softmax/gather')
    parser.add_argument('--gradient-checkpointing', choices=('0', '1'), default=None,
                        help='Explicit original model gradient checkpointing setting; absent preserves recorded configuration')
    parser.add_argument('--component-preflight', choices=('run', 'inherit'), default='run',
                        help='run the auxiliary GPU probes, or explicitly inherit completed unchanged component checks and validate the full training directly; never fabricates a micro pass')
    parser.add_argument('--response-fields-check', action='store_true',
                        help='Run only the affected response consumers on real CUDA in the same normal driver before original main')
    parser.add_argument('--position-indices-check', action='store_true',
                        help='Check affected position tuple indices on real CUDA in the same normal driver before original main')
    parser.add_argument('--trainer-padding-check', action='store_true',
                        help='Check affected private trainer TensorDict padding on real CUDA in the same normal driver before original main')
    parser.add_argument('--canonical-cpu-offsets-check', action='store_true',
                        help='Check affected canonical CPU minibatch offsets/original iterator and explicit CUDA transfer before original main')
    parser.add_argument('--ppo-loss-check', action='store_true',
                        help='Check affected original PPO loss/VJP on real CUDA in the same normal driver before original main')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--initial-scale', type=float, default=None,
                        help='Fresh FP16 scaler scale; original checkpoint restore remains authoritative')
    args = parser.parse_args()
    if args.initial_scale is not None and (not math.isfinite(args.initial_scale) or args.initial_scale <= 0):
        parser.error('Initial scale must be positive and finite')
    if args.responses_per_prompt < 2 or args.max_response_length < 1:
        parser.error('GRPO needs at least two responses and a positive response length')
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
    checkpoint_tokens = 0
    for token in command[3:]:
        if 'RAY_ADDRESS' in token or 'CASE_ASSET' in token:
            continue
        if token.startswith('actor_rollout_ref.rollout.n='):
            token = 'actor_rollout_ref.rollout.n=' + str(args.responses_per_prompt)
        if token.startswith('data.max_response_length='):
            token = 'data.max_response_length=' + str(args.max_response_length)
        if token.startswith('actor_rollout_ref.actor.optim.optimizer_impl='):
            token = 'actor_rollout_ref.actor.optim.optimizer_impl=grpo_observer'
        if token.startswith('actor_rollout_ref.actor.optim.optimizer='):
            token = 'actor_rollout_ref.actor.optim.optimizer=ObservedAdamW'
        if token.startswith('actor_rollout_ref.model.enable_gradient_checkpointing='):
            checkpoint_tokens += 1
            if args.gradient_checkpointing is not None:
                token = 'actor_rollout_ref.model.enable_gradient_checkpointing=' + ('true' if args.gradient_checkpointing == '1' else 'false')
        token = re.sub(r'\$\{([^}]+)\}', lambda m: replacements[m.group(1)], token)
        overrides.append(token)
    if checkpoint_tokens > 1:
        raise RuntimeError('Recorded configuration repeats gradient checkpointing')
    if args.gradient_checkpointing is not None and checkpoint_tokens == 0:
        overrides.append('actor_rollout_ref.model.enable_gradient_checkpointing=' + ('true' if args.gradient_checkpointing == '1' else 'false'))
    if args.fp32_master_adamw == '1':
        # The original clip path and the public optimizer gradient coincide
        # under this existing public FSDP reshard policy.
        key = 'actor_rollout_ref.actor.fsdp_config.reshard_after_forward='
        present = [i for i, token in enumerate(overrides) if token.startswith(key)]
        if len(present) > 1:
            raise RuntimeError('Repeated FSDP reshard configuration')
        if present:
            overrides[present[0]] = key + 'true'
        else:
            overrides.append(key + 'true')
    inventory = []
    if not args.dry_run:
        from jittor_verl.cuda_evidence import visible_cuda_devices
        previous_mask = os.environ.get('CUDA_VISIBLE_DEVICES')
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
        try:
            inventory = visible_cuda_devices()
        finally:
            if previous_mask is None:
                os.environ.pop('CUDA_VISIBLE_DEVICES', None)
            else:
                os.environ['CUDA_VISIBLE_DEVICES'] = previous_mask
        if len(inventory) != 2:
            raise RuntimeError('GRPO requires exactly two actually visible CUDA devices')
    env = os.environ.copy()
    env.pop("RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES", None)
    if args.initial_scale is None:
        env.pop('JITTOR_VERL_GRPO_INITIAL_SCALE', None)
    # Original verl reads this public setting at its private worker bootstrap.
    # Give full training its own fresh Store; the micro uses a different file.
    worker_env = {'DIST_INIT_METHOD': 'file://' + str(output/'full-public-FileStore.sqlite'),
                  'JITTOR_TORCH_SHIM': '1', 'VERL_DEVICE': 'cuda',
                  'JITTOR_VERL_HF_ASYNC_ROLLOUT': '1', 'JITTOR_VERL_FSDP2_RESIDENT_REFERENCE': '1',
                  'JITTOR_VERL_HF_ASYNC_USE_CACHE': args.rollout_use_cache,
                  'JITTOR_VERL_RAY_CUDA_CONTEXT': '1',
                  'JITTOR_VERL_RAY_CUDA_STARTUP_MASK': args.gpus,
                  'JITTOR_VERL_RAY_CUDA_STARTUP_UUIDS': json.dumps([row['GPU_UUID'] for row in inventory]),
                  'JITTOR_VERL_RAY_CUDA_CONTEXT_DIR': str(output/'worker-CUDA-context'),
                  'JITTOR_VERL_HF_ASYNC_EVIDENCE': '1',
                  'JITTOR_TORCH_DISTRIBUTED_AUTO_INIT': '0',
                  'JITTOR_VERL_UNSCALED_FP16': '1' if args.initial_scale is None else '0',
                  'JITTOR_VERL_QWEN35_FP32_G': '1',
                  'JITTOR_VERL_JAGGED_LOSS_MASK_SUM': '1',
                  'JITTOR_VERL_JAGGED_ENGINE_FIELDS': '1',
                  'JITTOR_VERL_LOGPROB_ROW_SHAPES': '1',
                  'JITTOR_VERL_LOGPROB_FP16_VECTOR': args.vector_fp16_logprobs,
                  'JITTOR_VERL_FP32_MASTER_ADAMW': args.fp32_master_adamw,
                  'JITTOR_VERL_FSDP_GLOBAL_CLIP': args.fsdp_global_clip,
                  'JITTOR_VERL_EAGER_MASK_DEVICE': '1',
                  'JITTOR_VERL_ROPE_POSITION_INDICES': '1',
                  'JITTOR_TRANSFORMERS_MATERIALIZED_INIT': '1',
                  'JT_BUILD_USE_NCCL': '1',
                  'JITTOR_DIST_RENDEZVOUS_DIR': str(output/'nccl'),
                  'JT_BACKEND_FALLBACK': 'error', 'JT_USE_CUDA': '1',
                  'VERL_REPRO_REQUIRE_JITTOR': '1',
                  'VERL_REPRO_DIAGNOSTICS': '1',
                  'VERL_CORRECT_JAGGED_POSITIONS': '1',
                  'JITTOR_VERL_TRANSFERQUEUE_NESTED': '1',
                  'JITTOR_VERL_EXECUTION_EVIDENCE_DIR': str(output/'execution'),
                  'VERL_REPRO_OUTPUT': str(output/'updates'), 'HF_HUB_OFFLINE': '1',
                  'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
                  'PYTHONPATH': str(Path(__file__).resolve().parent)}
    if args.initial_scale is not None:
        worker_env['JITTOR_VERL_GRPO_INITIAL_SCALE'] = str(args.initial_scale)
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
    overrides += ['++ray_kwargs.ray_init.runtime_env.worker_process_setup_hook='
                  + 'jittor_verl.grpo_entry.prepare_worker']
    command = [sys.executable, '-m', 'jittor_verl.grpo_entry', *overrides]
    response_probe_output = output/'execution/response-fields-probe.json'
    if args.response_fields_check:
        # Driver-only; workers call prepare_worker, never this optional main hook.
        env['JITTOR_VERL_RESPONSE_FIELDS_PROBE_OUTPUT'] = str(response_probe_output)
    position_probe_output = output/'execution/position-indices-probe.json'
    if args.position_indices_check:
        env['JITTOR_VERL_POSITION_INDICES_PROBE_OUTPUT'] = str(position_probe_output)
    padding_probe_output = output/'execution/trainer-padding-probe.json'
    if args.trainer_padding_check:
        env['JITTOR_VERL_TRAINER_PADDING_PROBE_OUTPUT'] = str(padding_probe_output)
    canonical_probe_output = output/'execution/canonical-cpu-offsets-probe.json'
    if args.canonical_cpu_offsets_check:
        env['JITTOR_VERL_CANONICAL_CPU_OFFSETS_PROBE_OUTPUT'] = str(canonical_probe_output)
    loss_probe_output = output/'execution/ppo-loss-probe.json'
    if args.ppo_loss_check:
        env['JITTOR_VERL_PPO_LOSS_PROBE_OUTPUT'] = str(loss_probe_output)
    output.mkdir(parents=True)
    manifest = {'FSDP_global_clip': args.fsdp_global_clip == '1',
                'fp32_master_adamw': args.fp32_master_adamw == '1',
                'FP16_vector_logprobs': args.vector_fp16_logprobs == '1',
                'master_optimizer_state_placement': 'CPU FP32 master/moments; bounded CUDA chunks using public AdamW; original model/gradients FP16',
                'startup_CUDA_inventory': inventory, 'responses_per_prompt': args.responses_per_prompt,
                'max_response_length': args.max_response_length,
                'rollout_use_cache': args.rollout_use_cache == '1', 'rollout_cache_flag': args.rollout_use_cache,
                'configuration_note': 'Original six questions and reward; four stochastic responses and 512 response tokens provide the recorded representative policy-signal scope',
                'fresh_fp16_initial_scale': args.initial_scale, 'FP16_scaling_scope': 'Explicit UNSCALED_FP16: original engine loss.backward and finite-norm conditional optimizer.step; no dynamic AMP or AMP restoration claim', 'command': command, 'worker_env': worker_env, 'gpus': args.gpus, 'ray_tmp': ray_tmp,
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
                            for name in ('jittor', 'jittor-compat', 'jittor-verl', 'jittor-tensordict', 'jittor-transformers',
                                         'verl', 'tensordict', 'TransferQueue', 'transformers',
                                         'peft', 'datasets', 'ray')}
    manifest['installed_versions'] = {d.metadata['Name']: d.version
                                      for d in importlib.metadata.distributions() if d.metadata['Name']}
    manifest['affected_response_fields_check'] = dict(requested=args.response_fields_check,
        report_path=str(response_probe_output) if args.response_fields_check else None,
        execution='same normal driver PID after prepare_worker and before original main',
        separate_GPU_process=False, passed=None,
        inherited_evidence_baseline_note='Historical component CUDA evidence is official4102; new frozen official1779 runtime qualification is only the actual current probe/full results, never transferred by configuration',
        scope='two response consumers plus source-qualified native metrics offset expressions; no model/training update credit')
    manifest['affected_position_indices_check'] = dict(requested=args.position_indices_check,
        report_path=str(position_probe_output) if args.position_indices_check else None,
        execution='same normal driver PID after prepare_worker and before original main',
        separate_GPU_process=False, passed=None,
        scope='original HF position method and exact caller tuple-index expression; no model/training update credit')
    manifest['affected_trainer_padding_check'] = dict(requested=args.trainer_padding_check,
        report_path=str(padding_probe_output) if args.trainer_padding_check else None,
        execution='same normal driver PID after prepare_worker and before original main',
        separate_GPU_process=False, passed=None,
        scope='private trainer three source-qualified consumers, actual TensorDict/DataProto, scalar-field padding and ordinary VJP; no model/training update credit')
    manifest['affected_canonical_cpu_offsets_check'] = dict(requested=args.canonical_cpu_offsets_check,
        report_path=str(canonical_probe_output) if args.canonical_cpu_offsets_check else None,
        execution='same normal driver after prepare_worker and before original main',
        separate_GPU_process=False, passed=None,
        scope='original CPU canonical token/4channel iterator metadata and explicit TD CUDA transfer only; no whole trainer/model/update credit')
    manifest['affected_ppo_loss_check'] = dict(requested=args.ppo_loss_check,
        report_path=str(loss_probe_output) if args.ppo_loss_check else None,
        execution='same normal driver after prepare_worker and before original main',
        separate_GPU_process=False, passed=None,
        scope='original PPO loss actual Worker module/partial binding, complete tiny loss and four-input VJPs only; no model or training update credit')
    manifest['component_preflight'] = dict(selected_mode=args.component_preflight, executed=False,
        scope='auxiliary component probes only; full actual allocation/worker CUDA and training evidence are always required',
        inherited_scope=(['R37 actual shape tuple/deepcopy/TQ codec/BatchMeta Ray and original input consumer',
                          'historical unchanged component gates; product/core/source qualified separately'] if args.component_preflight == 'inherit' else []),
        uncompleted_toy_checks=(['transport_marker observer equality', 'toy explicit TensorDict.to and final source-buffer assertions'] if args.component_preflight == 'inherit' else []),
        no_new_micro_pass_claim=True)
    (output/'launch.json').write_text(json.dumps(manifest, indent=2)+'\n')
    if args.dry_run:
        print(output/'launch.json')
        return 0
    # Exercise the real Worker constructor and two distinct physical GPUs before
    # paying the full model's cold-start cost. This owns a separate local Ray
    # cluster and evidence directory; the original training cluster starts next.
    if args.component_preflight == 'run':
        smoke_env = dict(worker_env,
            JITTOR_VERL_ENGINE_FIELDS_MODEL=str(args.model.resolve()),
            JITTOR_VERL_RAY_CUDA_CONTEXT_DIR=str(output/'preflight-worker-CUDA-context'),
            JITTOR_VERL_EXECUTION_EVIDENCE_DIR=str(output/'preflight-execution'),
            JITTOR_DIST_RENDEZVOUS_DIR=str(output/'preflight-nccl'))
        smoke_env_file = output/'ray-preflight-env.json'
        smoke_env_file.write_text(json.dumps(smoke_env, indent=2)+'\n')
        smoke_command = [sys.executable, str(Path(__file__).with_name('ray_cuda_smoke.py')),
                         '--env-json', str(smoke_env_file), '--output', str(output/'ray-preflight.json')]
        with (output/'ray-preflight.log').open('w') as log:
            micro = subprocess.run(smoke_command, env=env, cwd=output, stdout=log, stderr=subprocess.STDOUT)
        manifest['component_preflight'].update(executed=True, exit_code=micro.returncode)
        (output/'launch.json').write_text(json.dumps(manifest, indent=2)+'\n')
        if micro.returncode != 0:
            (output/'proof.json').write_text(json.dumps(dict(
                driver_started=False, driver_exit_code=None, ray_preflight_exit_code=micro.returncode,
                bounded_training_passed=False, effective_updates_by_rank={0:0,1:0},
                scope='Original Worker / actual UUID / NCCL preflight failed before model training'), indent=2)+'\n')
            return 1
    else:
        # Explicit inherited-component route: no ray-preflight result is made.
        # The unchanged original training is the current allocation's validation.
        (output/'component-preflight-inherited.json').write_text(json.dumps(manifest['component_preflight'], indent=2)+'\n')
    with (output/'driver.log').open('w') as log:
        result = subprocess.run(command, env=env, cwd=output, stdout=log, stderr=subprocess.STDOUT)
    records = []
    for path in (output/'updates').glob('*.jsonl'):
        records += [json.loads(line) for line in path.read_text().splitlines()]
    updates = {rank: max((r['step'] for r in records if r['rank'] == rank), default=0) for rank in (0, 1)}
    observations_valid = bool(records) and all(
        r.get('backend') == 'jittor' and r.get('all_gradients_parameters_finite') is True
        and r.get('changed_parameters', 0) > 0 and r.get('gradients', 0) > 0
        and r.get('nonzero_gradients', 0) > 0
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
    from grpo_update_audit import update_chain
    chain = update_chain(records)
    numerics = training_numerics(output/'execution')
    policy_signal = training_policy_signal(output/'execution')
    passed = (result.returncode == 0 and all(n >= 3 for n in updates.values())
              and observations_valid and distinct_devices and rollout_valid and numerics['passed']
              and policy_signal['passed'] and chain['passed'])
    proof = dict(component_preflight_mode=args.component_preflight, component_micro_executed=(args.component_preflight == 'run'),
                 driver_exit_code=result.returncode, effective_updates_by_rank=updates,
                 optimizer_calls_by_rank={rank: sum(r['rank'] == rank for r in records) for rank in (0, 1)},
                 bounded_training_passed=passed, functional_training_passed=False,
                 functional_acceptance_limitation='Whole-flow zero fallback is not yet audited',
                 historical_replay=False,
                 training_numerics=numerics, policy_signal=policy_signal, parameter_update_chain=chain,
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
