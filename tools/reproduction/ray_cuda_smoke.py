"""Real two-Ray-actor CUDA/Worker/NCCL preflight, no model or source mutation."""
from pathlib import Path
import argparse, hashlib, json, os, socket, time, traceback

WORKER_SHA = '385af797001667d4b812db85dac709b7150dd21243ec8493c5f92210f6d795df'
UUID_KEY = 'JITTOR_VERL_RAY_CUDA_STARTUP_UUIDS'
HOOK = 'jittor_verl.grpo_entry.prepare_worker'


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


class ActualWorkerActor:
    def __init__(self, rank):
        import inspect
        import ray
        from verl.single_controller.base.worker import Worker
        source = Path(inspect.getsourcefile(Worker))
        actual_sha = hashlib.sha256(source.read_bytes()).hexdigest()
        if actual_sha != WORKER_SHA:
            raise RuntimeError('unexpected original Worker source SHA: ' + actual_sha)
        # This executes the unchanged original constructor and its real setup.
        self.worker = Worker()
        self.rank = rank
        self.worker_source = dict(path=str(source), SHA=actual_sha)
        if int(os.environ['RANK']) != rank or int(os.environ['WORLD_SIZE']) != 2:
            raise RuntimeError('incorrect actor rank environment')
        if len(ray.get_runtime_context().get_accelerator_ids().get('GPU', [])) != 1:
            raise RuntimeError('actor lacks one real Ray GPU assignment')
        self.initial = None

    def context(self):
        import ray
        import torch
        import jittor as jt
        from jittor_verl.cuda_evidence import tensor_cuda_evidence, visible_cuda_devices
        current = torch.cuda.current_device()
        marker = torch.tensor([float(self.rank + 1)], device='cuda:' + str(current))
        evidence = tensor_cuda_evidence(marker)
        if jt.core.backend_fallback_count() != 0:
            raise RuntimeError('nonzero CUDA fallback count')
        if evidence['pointer_memory_type'] != 2:
            raise RuntimeError('marker is not actual device memory')
        result = dict(rank=self.rank, pid=os.getpid(), RayIDs=ray.get_runtime_context().get_accelerator_ids(),
                      CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),
                      LOCAL_RANK=os.environ.get('LOCAL_RANK'), current_device=current,
                      visible_cuda_devices=visible_cuda_devices(), marker=evidence,
                      fallback_count=jt.core.backend_fallback_count(), Worker_source=self.worker_source)
        from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
        scaler = ShardedGradScaler(enabled=True)
        scaler_api = dict(type=type(scaler).__module__ + '.' + type(scaler).__qualname__,
                          enabled=True, scope='actual public API inspection, not AMP training qualification')
        for name in ('is_enabled', 'get_scale', 'state_dict'):
            function = getattr(scaler, name, None)
            scaler_api[name] = function() if callable(function) else {'missing': True}
        result['actual_public_sharded_scaler'] = scaler_api
        from jittor_verl.grpo_initial_scale import configure
        try:
            configured = configure(scaler, 1.0)
        except ValueError as error:
            result['actual_scale1_policy'] = dict(passed=False, error=repr(error),
                                                 traceback=traceback.format_exc())
        else:
            result['actual_scale1_policy'] = dict(passed=True, configuration=configured)
        self.initial = result
        return result

    def transport_initialize(self, creator):
        from tq_output_probe import initialize_transport
        self.transport_creator = creator
        return initialize_transport(creator)

    def transport_close(self):
        if not getattr(self, 'transport_creator', False):
            raise RuntimeError('only this micro TQ creator may close its own services')
        from tq_output_probe import close_transport
        return close_transport()

    def collective(self, address, port, store_path):
        import datetime
        import torch
        import torch.distributed as dist
        import jittor as jt
        from jittor_verl.cuda_evidence import tensor_cuda_evidence
        from jittor_verl.ray_cuda_context import verify_worker_contexts
        if self.initial is None:
            raise RuntimeError('context must be admitted before collective')
        verify_worker_contexts()
        if dist.is_initialized():
            raise RuntimeError('unexpected preexisting process group')
        os.environ.update(MASTER_ADDR=address, MASTER_PORT=str(port))
        def boundary(name, **metadata):
            path = Path(os.environ['JITTOR_VERL_EXECUTION_EVIDENCE_DIR']) / ('collective-boundaries-rank%d-pid%d.jsonl' % (self.rank, os.getpid()))
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('a') as handle:
                handle.write(json.dumps(dict(stage=name, rank=self.rank, pid=os.getpid(), time=time.time(), **metadata)) + '\n')
                handle.flush()
        initialized = False
        store = None
        try:
            # Public FileStore avoids a Python TCP server hosted by a rank that
            # may hold the GIL in a native collective. Each case uses a fresh
            # shared absolute file; the original NCCL implementation is unchanged.
            boundary('before_public_FileStore', path=store_path)
            store = dist.FileStore(store_path, 2, timeout=datetime.timedelta(minutes=15))
            boundary('before_init_process_group', store_type=type(store).__module__ + '.' + type(store).__qualname__)
            dist.init_process_group('nccl', store=store,
                                    rank=self.rank, world_size=2, timeout=datetime.timedelta(minutes=15))
            initialized = True
            boundary('after_init_process_group')
            current = torch.cuda.current_device()
            value = torch.tensor([float(self.rank + 1)], device='cuda:' + str(current))
            before = tensor_cuda_evidence(value)
            boundary('before_all_reduce')
            dist.all_reduce(value)
            torch.cuda.synchronize()
            actual = value.item()
            after = tensor_cuda_evidence(value)
            boundary('after_all_reduce', actual=actual)
            if actual != 3.0:
                raise AssertionError(('all_reduce', self.rank, actual))
            if before['GPU_UUID'] != after['GPU_UUID'] or before['GPU_UUID'] != self.initial['marker']['GPU_UUID']:
                raise RuntimeError('actual CUDA placement changed')
            if before['pointer'] != after['pointer']:
                raise RuntimeError('all_reduce did not preserve its tensor allocation')
            if jt.core.backend_fallback_count() != 0:
                raise RuntimeError('nonzero fallback after NCCL')
            boundary('before_affected_output_network_probe')
            from jagged_engine_fields_probe import run_network_probe
            engine_fields_contract = run_network_probe(Path(os.environ['JITTOR_VERL_EXECUTION_EVIDENCE_DIR']) / ('engine-fields-rank%d-pid%d.json' % (self.rank, os.getpid())),
                        'cuda:' + str(current), self.rank, self.initial['marker']['GPU_UUID'])
            boundary('after_affected_output_network_probe')
            return dict(rank=self.rank, value=actual, CUDA_before=before, CUDA_after=after,
                        actual_jagged_engine_fields_contract=engine_fields_contract,
                        fallback_count=jt.core.backend_fallback_count(), backend=str(dist.get_backend()))
        finally:
            if initialized:
                boundary('before_destroy_process_group')
                dist.destroy_process_group()
                boundary('after_destroy_process_group')
            if store is not None:
                store.close()


    def parameter_updates(self):
        import numpy as np
        import torch
        import jittor as jt
        from jittor_verl.cuda_evidence import tensor_cuda_evidence
        current = torch.cuda.current_device()
        p = torch.nn.Parameter(torch.tensor([1., -2.], dtype=torch.float16, device='cuda:' + str(current)))
        x = torch.tensor([0.5, -0.25], dtype=torch.float16, device='cuda:' + str(current))
        optimizer = torch.optim.AdamW([p], lr=0.01, eps=1e-4, weight_decay=0.)
        rows = []
        for index in range(3):
            optimizer.zero_grad()
            before_cuda = tensor_cuda_evidence(p)
            before = p.detach().cpu().numpy().copy()
            loss = (p*x).sum()
            loss.backward()
            if p.grad is None:
                raise RuntimeError('actual small Parameter gradient is absent')
            gradient_cuda = tensor_cuda_evidence(p.grad)
            gradient = p.grad.detach().cpu().numpy().copy()
            if not np.isfinite(gradient).all() or not np.count_nonzero(gradient):
                raise AssertionError('actual small Parameter gradient must be finite and nonzero')
            optimizer.step()
            torch.cuda.synchronize()
            after_cuda = tensor_cuda_evidence(p)
            after = p.detach().cpu().numpy().copy()
            changed = int(np.count_nonzero(before != after))
            row = dict(step=index+1, before=before.tolist(), after=after.tolist(),
                       gradient=gradient.tolist(), changed_parameters=changed,
                       CUDA_before=before_cuda, CUDA_gradient=gradient_cuda, CUDA_after=after_cuda,
                       fallback_count=int(jt.core.backend_fallback_count()))
            rows.append(row)
            if (not changed or not np.isfinite(after).all() or row['fallback_count'] != 0
                    or before_cuda['GPU_UUID'] != after_cuda['GPU_UUID']
                    or before_cuda['GPU_UUID'] != gradient_cuda['GPU_UUID']):
                raise AssertionError(('small actual AdamW update failed', rows))
        from tq_notification_probe import validate_notification_roundtrip
        tq_contract = validate_notification_roundtrip(p, self.initial['marker']['GPU_UUID'], self.rank)
        from tq_position_probe import run_probe
        position_root = Path(os.environ['JITTOR_VERL_EXECUTION_EVIDENCE_DIR'])
        position_device = 'cuda:' + str(current)
        position_cuda = run_probe(position_root / ('TQ-position-CUDA-rank%d-pid%d.json' % (self.rank, os.getpid())), position_device)
        position_cpu = run_probe(position_root / ('TQ-position-CPU-transport-rank%d-pid%d.json' % (self.rank, os.getpid())),
                                 'cpu', wire_roundtrip=True, move_to=position_device)
        if not np.array_equal(p.detach().cpu().numpy(), after):
            raise AssertionError('TQ metadata qualification modified actual Parameter values')
        if tensor_cuda_evidence(p)['GPU_UUID'] != self.initial['marker']['GPU_UUID']:
            raise AssertionError('TQ metadata qualification changed the actual Parameter CUDA placement')
        return dict(rank=self.rank, actual_fp16_AdamW_steps=rows,
                    actual_TQ_notification_contract=tq_contract,
                    actual_TQ_position_CUDA_contract=position_cuda,
                    actual_TQ_position_CPU_transport_contract=position_cpu,
                    scope='fixed small Parameter only; not whole-model GRPO acceptance')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--env-json', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--timeout', type=int, default=1800)
    args = parser.parse_args()
    out = Path(args.output)
    stages = []
    actors = []
    own_cluster = False
    result = dict(passed=False, scope='two real Ray actors, original Worker ctor, actual CUDA placement and NCCL all_reduce; no model training',
                  source_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), stages=stages)
    def stage(name, **fields):
        stages.append(dict(stage=name, time=time.time(), **fields))
        write_json(out, result)
    try:
        env = json.loads(Path(args.env_json).read_text())
        if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
            raise TypeError('env JSON must contain string keys and values')
        allowed = json.loads(env[UUID_KEY])
        if len(allowed) != 2 or len(set(allowed)) != 2:
            raise ValueError('exactly two distinct allocation UUIDs are required')
        # Ray appends session/socket suffixes; use a short owned path even
        # when an external Slurm TMPDIR is a long evidence directory.
        import tempfile
        os.environ['RAY_TMPDIR'] = tempfile.mkdtemp(prefix='jv-rm-', dir='/tmp')
        import ray
        if ray.is_initialized():
            raise RuntimeError('microtest must own an independent Ray cluster')
        # Ray may import setup-hook dependencies in the owner process as well.
        os.environ.update(env)
        ray.init(address='local', num_cpus=8, num_gpus=2, include_dashboard=False,
                 runtime_env=dict(env_vars=env, worker_process_setup_hook=HOOK))
        own_cluster = True
        stage('own_ray_cluster_initialized')
        remote = ray.remote(num_cpus=1, num_gpus=1)(ActualWorkerActor)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        for rank in range(2):
            worker_env = dict(env, RANK=str(rank), WORLD_SIZE='2', LOCAL_RANK=str(rank),
                              LOCAL_WORLD_SIZE='2', MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
            actors.append(remote.options(runtime_env=dict(env_vars=worker_env, worker_process_setup_hook=HOOK)).remote(rank))
        contexts = ray.get([actor.context.remote() for actor in actors], timeout=args.timeout)
        uuids = [row['marker']['GPU_UUID'] for row in contexts]
        if len(set(uuids)) != 2 or set(uuids) != set(allowed):
            raise RuntimeError(('real Ray actor physical device mismatch', uuids, allowed))
        if {row['rank'] for row in contexts} != {0, 1}:
            raise RuntimeError('missing actor rank')
        stage('two_real_worker_contexts_admitted', contexts=contexts)
        # Start the real CPU controller/storage before PG initialization:
        # their first imports must not consume an already-live NCCL timeout.
        transport_owner = ray.get(actors[0].transport_initialize.remote(True), timeout=max(args.timeout, 3600))
        transport_peer = ray.get(actors[1].transport_initialize.remote(False), timeout=max(args.timeout, 3600))
        result['actual_TQ_public_initialization'] = [transport_owner, transport_peer]
        store_path = Path(os.environ['JITTOR_VERL_RAY_CUDA_CONTEXT_DIR']).parent / 'preflight-public-FileStore.sqlite'
        if store_path.exists():
            raise RuntimeError('public FileStore path must be fresh for this isolated case')
        result['actual_public_PG_store'] = dict(type='torch.distributed.FileStore', path=str(store_path), scope='micro public FileStore; full original source separately configured by public DIST_INIT_METHOD to distinct FileStore')
        collectives = ray.get([actor.collective.remote('127.0.0.1', port, str(store_path)) for actor in actors], timeout=args.timeout)
        result['actual_TQ_public_cleanup'] = ray.get(actors[0].transport_close.remote(), timeout=120)
        stage('two_real_nccl_allreduce_passed', collectives=collectives)
        if not all(row['actual_jagged_engine_fields_contract']['passed'] for row in collectives):
            raise AssertionError('affected actual original Engine output TQ network contract failed')
        stage('two_real_original_Engine_FP16_output_TQ_network_passed',
              contracts=[row['actual_jagged_engine_fields_contract'] for row in collectives])
        result['historical_unmodified_gates_inherited_not_rerun'] = ['six original Engine VJP cases', 'CPUposition/RoPE', 'jaggedLossMask', 'eagerMask', 'tinyAdamW', 'positionTransport']
        result['scale1_override_supported'] = all(row['actual_scale1_policy']['passed'] for row in contexts)
        result['dynamic_AMP_qualified'] = False
        result['scaler_API_scope'] = 'Known public API gap retained; this gate uses unscaled FP16 and does not assert dynamic AMP support'
        result['passed'] = True
    except BaseException as error:
        result.update(error=repr(error), traceback=traceback.format_exc())
        stage('failed')
        raise
    finally:
        if own_cluster:
            import ray
            for actor in actors:
                ray.kill(actor, no_restart=True)
            ray.shutdown()
        result['own_ray_cluster_closed'] = own_cluster
        write_json(out, result)


if __name__ == '__main__':
    main()
