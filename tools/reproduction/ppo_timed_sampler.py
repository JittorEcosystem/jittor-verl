"""Official verl V1 custom sampler. Keep the pinned synchronous sampler and measure its waits."""
import json, os, time, inspect
from pathlib import Path
from hashlib import sha256
import torch
from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer

class TimedSyncSampler(ReplayBuffer):
    def __init__(self, **kwargs):
        if kwargs['trainer_mode']!='sync':raise RuntimeError('This case expects synchronous PPO')
        trainer=kwargs['refill_fn'].__self__
        cfg=trainer.config
        # These options are supplied to the built-in sampler but omitted by verl
        # on the external path. Reconstruct the same values or fail closed.
        batch=cfg.data.train_batch_size
        gen=cfg.data.get('gen_batch_size',None) or batch
        refill=bool(cfg.trainer.v1.sampler.get('sync_refill_failed_groups',False))
        metric=trainer._resolve_filter_groups_metric()
        if metric is not None or refill or batch!=2 or gen!=2:
            raise RuntimeError(('Unexpected original sampler options',metric,refill,batch,gen))
        source=Path(inspect.getsourcefile(ReplayBuffer))
        assert sha256(source.read_bytes()).hexdigest()=='7c3552c5149fda3f923bab9b80f26ab010cc6a21b6e513dd7d0d428084fe37b5'
        assert inspect.signature(ReplayBuffer.__init__).parameters['poll_interval'].default==2.0
        super().__init__(**kwargs,train_batch_size=batch,gen_batch_size=gen,filter_groups_metric=metric,
                         sync_refill_failed_groups=refill,max_inflight_gen_batches=1,poll_interval=0.05)
        self._backend='jittor' if hasattr(torch,'_torch_compat_install_context') else 'pytorch'
        self._evidence=Path(__file__).resolve().parents[1]/('sampler-wait-'+self._backend+'.jsonl')
        self._waits=[]
    def _wait_for_next_poll(self,partition_id,last_debug_time):
        begin=time.perf_counter()
        result=super()._wait_for_next_poll(partition_id,last_debug_time)
        self._waits.append(time.perf_counter()-begin)
        return result
    def sample(self,global_steps,partition_id,batch_size):
        self._waits.clear()
        start=time.time()
        result=super().sample(global_steps,partition_id,batch_size)
        end=time.time()
        row=dict(framework=self._backend,step=int(global_steps),partition=partition_id,requested=int(batch_size),
                 start=start,end=end,waits=len(self._waits),wait_s=sum(self._waits),interval=self.poll_interval,
                 train=self.train_batch_size,gen=self.gen_batch_size,mode=self.trainer_mode,pid=os.getpid())
        with self._evidence.open('a') as f:f.write(json.dumps(row)+'\n')
        return result
