"""Opt-in CPU-resident FP32 AdamW state with bounded CUDA update chunks.

The model and its original clipped gradients remain FP16. Public AdamW owns
all optimizer mathematics; only state placement and model copy-back are owned
here. FSDP users must select reshard_after_forward=True so the public parameter
 gradient is the gradient clipped by the original engine.
"""
from collections.abc import MutableMapping
import copy
import ctypes
from functools import lru_cache
import math

import torch


def _local(value):
    return value.to_local() if callable(getattr(value, 'to_local', None)) else value


def local_gradient(value):
    """Read the actual accumulated/clipped holder on the Jittor frontend.

    A bound FSDP gradient.to_local can resolve the latest micro-batch holder,
    rather than the accumulated parameter.grad. Public unbound detach reads
    the incoming storage without that distributed proxy resolution. Parameter
    writes must still resolve their current shard through _local.
    """
    if callable(getattr(torch, "compat_report_torch_api_version", None)):
        return torch.Tensor.detach(value)
    return _local(value)


def _copy(destination, source):
    # Bypass a stale DTensor-bound method; current local basic views use the
    # public Tensor physical-storage write-back contract.
    torch.Tensor.copy_(destination, source)


def _cpu(value):
    # A fresh public allocation cannot inherit DTensor metadata from a shard.
    result = torch.empty(tuple(value.shape), dtype=torch.float32, device=torch.device('cpu'))
    with torch.no_grad():
        _copy(result, value.detach().to(device=torch.device('cpu'), dtype=torch.float32))
    return result


@lru_cache(maxsize=1)
def _device_to_host():
    copy = ctypes.CDLL('libcuda.so.1').cuMemcpyDtoH_v2
    copy.argtypes = (ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t)
    copy.restype = ctypes.c_int
    return copy


def _store_chunk(host, value):
    """Copy one FP32 result back into its existing CPU state slice."""
    # Jittor cross-device copy_ stages a second full host buffer. The
    # optimizer owns these contiguous CPU slots. data_ptr materializes the
    # actual slice (including its offset) before this synchronous transfer.
    if (callable(getattr(torch, 'compat_report_torch_api_version', None))
            and host.device.type == 'cpu' and value.device.type == 'cuda'
            and host.dtype == value.dtype == torch.float32
            and host.shape == value.shape and host.is_contiguous() and value.is_contiguous()):
        status = _device_to_host()(host.data_ptr(), value.data_ptr(), value.numel() * 4)
        if status:
            raise RuntimeError(f'CUDA optimizer state copy failed with driver status {status}')
        return
    _copy(host, value.detach())


def update_shard(parameter, gradient, slot, group, chunk_elements):
    """Run public AdamW on bounded chunks of one current, clipped shard."""
    local = _local(parameter)
    count = local.numel()
    if not count:
        return
    previous_step = int(slot['step'])
    gradient = gradient.reshape(-1)
    master_cpu, first_cpu, second_cpu = (
        slot[key].reshape(-1) for key in ('fp32_master', 'exp_avg', 'exp_avg_sq')
    )
    with torch.autocast(device_type='cuda', enabled=False):
        for start in range(0, count, chunk_elements):
            part = slice(start, min(start + chunk_elements, count))
            # CPU master state is ordinary FP32 storage. Moving to CUDA
            # already gives the optimizer a fresh, independent allocation.
            master = master_cpu[part].to(local.device).detach().requires_grad_(True)
            master.grad = gradient[part].detach().to(dtype=torch.float32)
            inner = torch.optim.AdamW([master], lr=group['lr'], betas=group['betas'],
                                      eps=group['eps'], weight_decay=group['weight_decay'],
                                      foreach=False)
            inner.state[master] = dict(
                step=torch.tensor(float(previous_step), dtype=torch.float32, device='cpu'),
                exp_avg=first_cpu[part].to(local.device),
                exp_avg_sq=second_cpu[part].to(local.device),
            )
            inner.step()
            current = inner.state[master]
            step = current['step']
            if int(step.item() if hasattr(step, 'item') else step) != previous_step + 1:
                raise RuntimeError('Public AdamW chunk step counters disagree')
            destination = _local(parameter)
            if tuple(destination.shape) != tuple(local.shape):
                raise RuntimeError('Model shard shape changed within one update')
            _copy(destination.reshape(-1)[part], master.detach())
            _store_chunk(master_cpu[part], master)
            _store_chunk(first_cpu[part], current['exp_avg'])
            _store_chunk(second_cpu[part], current['exp_avg_sq'])
            del inner, current, master
    slot['step'] = previous_step + 1


class _CurrentParameterState(MutableMapping):
    """Map current public parameters onto stable group/index state slots."""
    def __init__(self, optimizer):
        self.optimizer = optimizer

    def _slot(self, parameter):
        for gi, group in enumerate(self.optimizer.param_groups):
            for pi, current in enumerate(group['params']):
                if current is parameter:
                    return (gi, pi)
        raise KeyError(parameter)

    def __getitem__(self, parameter):
        return self.optimizer._slot_state.setdefault(self._slot(parameter), {})

    def __setitem__(self, parameter, value):
        if not isinstance(value, dict):
            raise TypeError('Optimizer parameter state must be a dictionary')
        self.optimizer._slot_state[self._slot(parameter)] = value

    def __delitem__(self, parameter):
        del self.optimizer._slot_state[self._slot(parameter)]

    def __iter__(self):
        for gi, group in enumerate(self.optimizer.param_groups):
            for pi, parameter in enumerate(group['params']):
                if (gi, pi) in self.optimizer._slot_state:
                    yield parameter

    def __len__(self):
        return sum(1 for _ in self)


class OffloadedFP32MasterAdamW(torch.optim.Optimizer):
    """Original public AdamW on fresh FP32 chunks, CPU state between steps.

    The public param_groups always contain model parameters. No private FSDP
    state, extra collective, model dtype change, or hand-written Adam formula
    is used. Saved masters are mandatory on restore, preserving sub-half-ULP
    accumulation instead of reconstructing it from rounded model weights.
    """
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.01, amsgrad=False, *, foreach=None,
                 maximize=False, capturable=False, differentiable=False,
                 fused=None, chunk_elements=262144):
        if amsgrad or maximize or capturable or differentiable or fused:
            raise NotImplementedError('Only ordinary nonfused AdamW is qualified')
        if foreach not in (None, False):
            raise NotImplementedError('foreach is not used by the chunked optimizer')
        if type(chunk_elements) is not int or chunk_elements < 1:
            raise ValueError('chunk_elements must be a positive integer')
        if not math.isfinite(float(lr)) or lr < 0 or not eps > 0:
            raise ValueError('Invalid AdamW learning rate or epsilon')
        if len(betas) != 2 or not all(0 <= beta < 1 for beta in betas):
            raise ValueError('Invalid AdamW beta values')
        self._slot_state = {}
        self.chunk_elements = chunk_elements
        super().__init__(params, dict(lr=lr, betas=tuple(betas), eps=eps,
                                    weight_decay=weight_decay, amsgrad=False,
                                    foreach=False, maximize=False,
                                    capturable=False, differentiable=False,
                                    fused=False))
        self._state_view = _CurrentParameterState(self)

    @property
    def state(self):
        # Native Torch initializes this public attribute in Optimizer.__init__;
        # the installed frontend dispatches this subclass property normally.
        if not hasattr(self, '_state_view'):
            self._state_view = _CurrentParameterState(self)
        return self._state_view

    @state.setter
    def state(self, value):
        if value:
            raise RuntimeError('Use load_state_dict to restore FP32 master state')
        self._slot_state = {}

    def _initialize(self, parameter):
        local = _local(parameter)
        if local.device.type != 'cuda' or local.dtype != torch.float16:
            raise RuntimeError('This opt-in optimizer requires actual CUDA FP16 model shards')
        if not local.is_contiguous():
            raise RuntimeError('Model shards must be contiguous for chunk copy-back')
        shape = tuple(local.shape)
        return dict(step=0, fp32_master=_cpu(local),
                    exp_avg=torch.zeros(shape, dtype=torch.float32, device='cpu'),
                    exp_avg_sq=torch.zeros(shape, dtype=torch.float32, device='cpu'))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for gi, group in enumerate(self.param_groups):
            for pi, parameter in enumerate(group['params']):
                gradient = parameter.grad
                if gradient is None:
                    continue
                local, gradient = _local(parameter), local_gradient(gradient)
                if gradient.is_sparse:
                    raise RuntimeError('Sparse gradients are not supported')
                if tuple(gradient.shape) != tuple(local.shape) or gradient.device != local.device:
                    raise RuntimeError('Current clipped gradient must match the current model shard')
                if gradient.dtype != torch.float16:
                    raise RuntimeError('Expected the original FP16 clipped gradient')
                slot = self._slot_state.setdefault((gi, pi), {})
                if not slot:
                    slot.update(self._initialize(parameter))
                self._validate_slot(slot, tuple(local.shape))
                update_shard(parameter, gradient, slot, group, self.chunk_elements)
        return loss

    @staticmethod
    def _validate_slot(slot, shape):
        if set(slot) != {'step', 'fp32_master', 'exp_avg', 'exp_avg_sq'}:
            raise ValueError('Missing FP32 master or unknown optimizer state fields')
        step = slot['step'].item() if hasattr(slot['step'], 'item') else slot['step']
        if int(step) != step or step < 0:
            raise ValueError('Invalid optimizer step')
        for name in ('fp32_master', 'exp_avg', 'exp_avg_sq'):
            value = slot[name]
            if (not isinstance(value, torch.Tensor) or tuple(value.shape) != shape
                    or value.dtype != torch.float32 or value.device.type != 'cpu'):
                raise ValueError('Saved optimizer state must have the current shard shape and CPU FP32 dtype')

    def state_dict(self):
        groups, states, index = [], {}, 0
        for gi, group in enumerate(self.param_groups):
            result = {key: copy.deepcopy(value) for key, value in group.items()
                      if key not in ('params', 'grads') and not key.startswith('_')}
            result['params'] = []
            for pi, parameter in enumerate(group['params']):
                result['params'].append(index)
                slot = self._slot_state.get((gi, pi))
                if slot:
                    states[index] = {name: value.detach().clone() if isinstance(value, torch.Tensor)
                                     else copy.deepcopy(value) for name, value in slot.items()}
                index += 1
            groups.append(result)
        return dict(state=states, param_groups=groups)

    def load_state_dict(self, state_dict):
        incoming = state_dict['param_groups']
        if len(incoming) != len(self.param_groups):
            raise ValueError('Optimizer parameter group count differs')
        prepared, hyperparameters = {}, []
        seen = set()
        for gi, (group, saved) in enumerate(zip(self.param_groups, incoming)):
            if len(saved['params']) != len(group['params']):
                raise ValueError('Optimizer parameter group size differs')
            hyperparameters.append({key: copy.deepcopy(value) for key, value in saved.items()
                                    if key != 'params'})
            for pi, (parameter, index) in enumerate(zip(group['params'], saved['params'])):
                if index in seen:
                    raise ValueError('Repeated optimizer state parameter ID')
                seen.add(index)
                source = state_dict['state'].get(index)
                if source:
                    shape = tuple(_local(parameter).shape)
                    candidate = {name: _cpu(value) if isinstance(value, torch.Tensor)
                                 else copy.deepcopy(value) for name, value in source.items()}
                    self._validate_slot(candidate, shape)
                    prepared[(gi, pi)] = candidate
        if not set(state_dict['state']).issubset(seen):
            raise ValueError('Optimizer state contains unknown parameter IDs')
        self._slot_state = prepared
        for group, values in zip(self.param_groups, hyperparameters):
            group.update(values)
