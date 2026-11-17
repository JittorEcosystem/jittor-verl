"""Observe real AdamW updates without changing optimizer arithmetic."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from grpo_update_audit import parameter_digest
from grpo_diagnostics import install as install_diagnostics
install_diagnostics()


def local_tensor(value):
    return value.to_local() if hasattr(value, 'to_local') else value


def snapshot(value):
    return local_tensor(value).detach().cpu().numpy().copy()


def fallback_count():
    jt = sys.modules.get('jittor')
    return int(jt.core.backend_fallback_count()) if jt is not None else None


if os.environ.get('JITTOR_VERL_FP32_MASTER_ADAMW') == '1':
    from jittor_verl.fp32_master_optimizer import OffloadedFP32MasterAdamW as _AdamWBase
else:
    _AdamWBase = torch.optim.AdamW


class ObservedAdamW(_AdamWBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.attempted_steps = 0
        self.observed_steps = 0
        self.previous_parameter_digest = None
        jt = sys.modules.get('jittor')
        if os.environ.get('VERL_REPRO_REQUIRE_JITTOR') == '1' and (
                jt is None or not issubclass(torch.Tensor, jt.Var)):
            raise RuntimeError('The candidate optimizer must use actual Jittor tensors')
        if jt is not None and jt.introspection.policy.runtime.backend_fallback != 'error':
            raise RuntimeError('Training worker must reject backend fallback')

    def step(self, *args, **kwargs):
        # Original checkpoint state initialization temporarily sets LR to zero.
        # It is state materialization, not a training optimizer observation.
        if all(float(group['lr']) == 0.0 for group in self.param_groups):
            return super().step(*args, **kwargs)
        # Copies are diagnostics only; super().step owns every parameter update.
        from jittor_verl.cuda_evidence import tensor_cuda_evidence, write_execution_evidence
        parameters = [p for group in self.param_groups for p in group['params']]
        jt = sys.modules.get('jittor')
        if os.environ.get('VERL_REPRO_REQUIRE_JITTOR') == '1' and (
                jt is None or not all(isinstance(local_tensor(p), jt.Var) for p in parameters)):
            raise RuntimeError('Optimizer parameters must be actual Jittor tensors')
        before = [snapshot(p) for p in parameters]
        if not all(np.isfinite(value).all() for value in before):
            raise RuntimeError('Nonfinite parameter before optimizer step')
        before_digest = parameter_digest(parameters, before)
        chain_continuous = (self.previous_parameter_digest is None
                            or self.previous_parameter_digest == before_digest['sha256'])
        from jittor_verl.fp32_master_optimizer import local_gradient
        gradient_count = 0
        nonzero_gradients = 0
        gradient_max_abs = 0.0
        gradient_devices = []
        bad_gradients = []
        for index, p in enumerate(parameters):
            if p.grad is not None:
                gradient_count += 1
                value = local_gradient(p.grad)
                if value.numel():
                    gradient_devices.append(tensor_cuda_evidence(value))
                gradient = snapshot(value)
                if not np.isfinite(gradient).all():
                    finite = gradient[np.isfinite(gradient)]
                    bad_gradients.append(dict(parameter_index=index, shape=list(value.shape),
                        dtype=str(value.dtype), device=str(value.device),
                        nan_count=int(np.isnan(gradient).sum()),
                        positive_inf_count=int(np.isposinf(gradient).sum()),
                        negative_inf_count=int(np.isneginf(gradient).sum()),
                        finite_max_abs=float(np.abs(finite).max()) if finite.size else None))
                    continue
                nonzero_gradients += int(np.any(gradient != 0))
                if gradient.size:
                    gradient_max_abs = max(gradient_max_abs, float(np.abs(gradient).max()))
        if bad_gradients:
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            write_execution_evidence('optimizer-failure', dict(
                rank=rank, stage='before optimizer update, after upstream gradient clipping',
                gradients=gradient_count, bad_gradients=bad_gradients,
                fallback_count=fallback_count()))
            raise RuntimeError('Nonfinite gradient before optimizer step')
        fallback_before = fallback_count()
        result = super().step(*args, **kwargs)
        changed = 0
        device_records = []
        after = []
        for p, previous in zip(parameters, before):
            current = snapshot(p)
            after.append(current)
            if not np.isfinite(current).all():
                raise RuntimeError('Nonfinite parameter after optimizer step')
            changed += int(not np.array_equal(previous, current))
            value = local_tensor(p)
            if value.numel():
                device_records.append(tensor_cuda_evidence(value))
        fallback_after = fallback_count()
        if fallback_before is not None and (fallback_before != 0 or fallback_after != 0):
            raise RuntimeError('Fallback observed in training worker')
        self.attempted_steps += 1
        after_digest = parameter_digest(parameters, after)
        effective = bool(changed and nonzero_gradients and chain_continuous)
        self.previous_parameter_digest = after_digest['sha256']
        self.observed_steps += int(effective)
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        record = dict(rank=rank, pid=os.getpid(), step=self.observed_steps,
                      optimizer_call=self.attempted_steps, effective_update=effective,
                      backend='jittor' if sys.modules.get('jittor') is not None else 'torch',
                      changed_parameters=changed, parameters=len(parameters), gradients=gradient_count,
                      parameters_before=before_digest, parameters_after=after_digest,
                      parameter_chain_continuous=chain_continuous,
                      nonzero_gradients=nonzero_gradients, gradient_max_abs=gradient_max_abs,
                      all_gradients_parameters_finite=True, fallback_before=fallback_before,
                      fallback_after=fallback_after, cuda=device_records,
                      gradient_cuda=gradient_devices)
        write_execution_evidence('optimizer', {'rank': rank, 'step': self.observed_steps,
                                              'optimizer_call': self.attempted_steps,
                                              'effective_update': effective,
                                              'fallback_before': fallback_before,
                                              'fallback_after': fallback_after})
        output = Path(os.environ['VERL_REPRO_OUTPUT'])
        output.mkdir(parents=True, exist_ok=True)
        with (output / ('updates-rank%d-pid%d.jsonl' % (rank, os.getpid()))).open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        print('GRPO_OPTIMIZER_OBSERVATION ' + json.dumps({k: v for k, v in record.items()
                                                   if k not in ('cuda', 'gradient_cuda', 'parameters_before', 'parameters_after')}), flush=True)
        return result
