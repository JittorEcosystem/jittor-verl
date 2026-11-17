"""Initialize the public frontend before the upstream GRPO entry imports verl.

Ray invokes prepare_worker through its public worker_process_setup_hook.  No
upstream files or imported module versions are rewritten by this entrypoint.
"""
import functools
import importlib
import os
import runpy
import sys

_PREPARED = False


def _prime_frontend(register_bridge):
    """Register through the public API before optional Torch auto activation."""
    existing = sys.modules.get('torch')
    if existing is not None:
        if 'jittor' not in sys.modules:
            raise RuntimeError('GRPO entry refuses an already loaded external Torch')
        from jittor.compat.torch import namespace_owner
        if namespace_owner(existing) is None:
            raise RuntimeError('GRPO entry refuses an unowned preloaded Torch')
        register_bridge()
        return existing
    # Plain native import is an officially supported optional-domain boundary.
    # Preserve CUDA/backend configuration; only defer these activation requests
    # until the public adapter registry and its exact-owner hook are ready.
    keys = ('JITTOR_TORCH_SHIM', 'JITTOR_TORCH_PROJECT_ROOT', 'JITTOR_TORCH_RUNTIME_ROOT')
    previous = {key: os.environ.pop(key) for key in keys if key in os.environ}
    try:
        importlib.import_module('jittor')
        register_bridge()
    finally:
        for key in keys:
            os.environ.pop(key, None)
        os.environ.update(previous)
    return importlib.import_module('torch')


def prepare_worker():
    global _PREPARED
    if _PREPARED:
        return
    # An import-time NCCL rendezvous may hold the frontend compiler lock while
    # waiting for a rank that needs that same lock. Only the explicit upstream
    # init_process_group boundary may enable distributed initialization.
    os.environ['JITTOR_TORCH_DISTRIBUTED_AUTO_INIT'] = '0'
    from .transformers_registration import register as register_tf_owner_bridge
    torch = _prime_frontend(register_tf_owner_bridge)
    from jittor.compat.module_patcher import install_module_patches, patch_method
    from jittor.compat.torch import namespace_owner
    if namespace_owner(torch) is None:
        raise RuntimeError('GRPO entry requires the real Jittor Torch frontend')
    torch.compat_report_torch_api_version(True)
    names = ('jittor_tensordict', 'jittor_transformers', 'jittor_verl')
    report = install_module_patches(expected_entry_points=names, entry_point_names=names)
    if not report.ok:
        raise RuntimeError('GRPO public adapter registration failed: ' + repr(report))
    original = torch.distributed.init_process_group
    if getattr(original, '_jittor_verl_explicit_pg_boundary', False):
        return
    @functools.wraps(original)
    def initialize(*args, **kwargs):
        os.environ['JITTOR_TORCH_DISTRIBUTED_AUTO_INIT'] = '1'
        from .ray_cuda_context import verify_worker_contexts
        verify_worker_contexts()
        return original(*args, **kwargs)
    initialize._jittor_verl_explicit_pg_boundary = True
    patch_method(torch.distributed, 'init_process_group', initialize, expected=original)
    _PREPARED = True


def main():
    prepare_worker()
    # Explicit affected-only check shares this normal driver's existing JIT home.
    # Ray workers only call prepare_worker and never execute this driver hook.
    probe_output = os.environ.pop('JITTOR_VERL_RESPONSE_FIELDS_PROBE_OUTPUT', None)
    if probe_output:
        from response_fields_probe import run_probe
        run_probe(probe_output)
    position_output = os.environ.pop('JITTOR_VERL_POSITION_INDICES_PROBE_OUTPUT', None)
    if position_output:
        from position_indices_probe import run_probe
        run_probe(position_output)
    padding_output = os.environ.pop('JITTOR_VERL_TRAINER_PADDING_PROBE_OUTPUT', None)
    if padding_output:
        from trainer_padding_probe import run_probe
        run_probe(padding_output)
    canonical_output = os.environ.pop('JITTOR_VERL_CANONICAL_CPU_OFFSETS_PROBE_OUTPUT', None)
    if canonical_output:
        from position_indices_probe import run_canonical_cpu_offsets_probe
        run_canonical_cpu_offsets_probe(canonical_output)
    loss_output = os.environ.pop('JITTOR_VERL_PPO_LOSS_PROBE_OUTPUT', None)
    if loss_output:
        from response_fields_probe import run_ppo_loss_probe
        run_ppo_loss_probe(loss_output)
    runpy.run_module('verl.trainer.main_ppo', run_name='__main__', alter_sys=True)


if __name__ == '__main__':
    main()
