"""Explicit experiment config: fresh FP16 scaler initial scale via public API.

No loss/gradient/optimizer formula is replaced. The maintained original model+
optimizer builder runs once. Apply before first forward and before any original
checkpoint load; subsequent checkpoint sidecar restoration stays authoritative.
"""
from pathlib import Path
import functools,hashlib,inspect,json,math,os,time,types
ENGINE='verl.workers.engine.fsdp.transformer_impl'
ENGINE_SHA='79d8779fb2a0b8a1ac7b3ec85fba2521ac8cae079925a497c4366fd77f8abfbe'
POLICY='experiment_public_fresh_fp16_initial_scale_v1'

def configure(scaler,initial_scale):
    """Public metadata/state API only; no private scaler tensor/field writes."""
    before=scaler.state_dict()
    if not before:raise ValueError('enabled FP16 public scaler required')
    if set(before)!={'scale','growth_factor','backoff_factor','growth_interval','_growth_tracker'}:
        raise ValueError('public scaler state schema changed')
    if before['_growth_tracker']!=0:raise ValueError('do not overwrite an already-used/restored scaler')
    desired=dict(before,scale=initial_scale)
    scaler.load_state_dict(desired)
    after=scaler.state_dict()
    if after!=desired or scaler.get_scale()!=initial_scale:raise ValueError('public initial scale readback mismatch')
    return dict(before=before,after=after,public_load_state_dict_called_once=True,only_scale_changed=True)

def emit(**fields):
    root=Path(os.environ['JITTOR_VERL_EXECUTION_EVIDENCE_DIR']);root.mkdir(parents=True,exist_ok=True)
    with(root/('initial-scale-'+str(os.getpid())+'.jsonl')).open('a')as stream:
        stream.write(json.dumps(dict(event='explicit_public_initial_scale_configured',time=time.time(),pid=os.getpid(),policy=POLICY,**fields),allow_nan=False)+'\n')

def patch_engine(module):
    text=os.environ.get('JITTOR_VERL_GRPO_INITIAL_SCALE')
    if text is None:return False
    scale=float(text)
    if not math.isfinite(scale) or scale<=0:raise ValueError('initial scale must be positive and finite')
    critic_scale = float(os.environ.get('JITTOR_VERL_CRITIC_INITIAL_SCALE', text))
    if not math.isfinite(critic_scale) or critic_scale <= 0:
        raise ValueError('critic initial scale must be positive and finite')
    from ._common import require_version, UnsupportedAdapterVersion
    require_version('verl', frozenset(('0.9.1',)))
    if module.__name__!=ENGINE or hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()!=ENGINE_SHA:
        raise UnsupportedAdapterVersion('verl GRPO initial-scale engine source changed')
    owner=module.FSDPEngine;original=vars(owner)['_build_model_optimizer']
    if getattr(original,'_jittor_verl_grpo_initial_scale_policy',None)==POLICY:return False
    if not isinstance(original,types.FunctionType) or original.__globals__ is not vars(module) or hasattr(original,'__wrapped__'):
        raise UnsupportedAdapterVersion('verl GRPO model optimizer builder ownership changed')
    @functools.wraps(original)
    def builder(self,*args,**kwargs):
        result=original(self,*args,**kwargs) # original builder exactly once
        if self.optimizer is not None:
            scaler=getattr(self,'scaler',None)
            if scaler is None:raise ValueError('pure FP16 experiment requires the original real scaler')
            requested = critic_scale if type(self).__name__ == 'FSDPEngineWithValueHead' else scale
            proof=configure(scaler,requested)
            emit(role=type(self).__name__,rank=module.torch.distributed.get_rank(),scaler_type=type(scaler).__module__+'.'+type(scaler).__qualname__,requested_initial_scale=requested,applied_after_original_builder_before_original_checkpoint_load=True,source_file=str(Path(__file__).resolve()),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),**proof)
        return result
    builder._jittor_verl_grpo_initial_scale_policy=POLICY
    if hasattr(module.torch,'_torch_compat_install_context'):
        from jittor.compat.module_patcher import patch_method
        patch_method(owner,'_build_model_optimizer',builder,expected=original)
    else:setattr(owner,'_build_model_optimizer',builder)
    return True


def register(register_module_patch):
    if os.environ.get('JITTOR_VERL_GRPO_INITIAL_SCALE') is not None:
        from ._common import required_patch
        register_module_patch(ENGINE, required_patch(patch_engine))
