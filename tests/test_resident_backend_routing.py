"""Host control-plane fixtures only; real NCCL evidence is a separate CUDA run."""
import sys
import types
import unittest
from unittest.mock import patch
from jittor_verl import fsdp2_resident_reference as adapter

class RoutingContracts(unittest.TestCase):
    def fixture(self, default='cpu:gloo,cuda:nccl', subgroup='nccl'):
        group=types.SimpleNamespace(size=lambda:2, rank=lambda:0)
        ranks=types.SimpleNamespace(reshape=lambda *a:types.SimpleNamespace(tolist=lambda:[0,1]))
        mesh=types.SimpleNamespace(device_type='cuda',ndim=1,size=lambda:2,get_rank=lambda:0,mesh=ranks,get_group=lambda:group)
        dist=types.SimpleNamespace(is_initialized=lambda:True,get_world_size=lambda group=None:2,get_rank=lambda group=None:0,get_process_group_ranks=lambda group:[0,1],get_backend=lambda group=None:subgroup if group else default)
        return dist, types.SimpleNamespace(device_mesh=mesh),group
    def check(self, dist,engine):
        with patch.dict(sys.modules,{'torch':types.SimpleNamespace(distributed=dist)}):adapter._require_cuda_mesh_rank(engine)
    def test_default_and_mesh_route_combinations(self):
        for default in ['nccl','cuda:nccl','cpu:gloo,cuda:nccl','cuda:nccl,cpu:gloo']:
            for subgroup in ['nccl','cuda:nccl','cpu:gloo,cuda:nccl']:
                with self.subTest(default=default,subgroup=subgroup):d,e,g=self.fixture(default,subgroup);self.check(d,e)
    def test_invalid_routes_rejected_in_both_groups(self):
        bad=['gloo','cuda:gloo','cpu:nccl','cpu:nccl,cuda:gloo','cpu:nccl,cuda:nccl','cuda:nccl,cuda:gloo','cuda:nccl,cuda:nccl','cuda:nccl,','cuda','undefined','xccl','cpu:gloo','cuda:nccl:extra']
        for route in bad:
            for where in [0,1]:
                with self.subTest(route=route,where=where):
                    d,e,g=self.fixture(route if where==0 else'nccl',route if where==1 else'nccl')
                    with self.assertRaises(adapter.UnsupportedAdapterVersion):self.check(d,e)
    def test_public_backend_config_takes_precedence(self):
        d,e,g=self.fixture('undefined','undefined');seen=[]
        d.get_backend_config=lambda group=None:seen.append(group)or'cpu:gloo,cuda:nccl';self.check(d,e);self.assertEqual(seen,[None,g])
        d.get_backend=lambda group=None:'nccl';d.get_backend_config=lambda group=None:'cuda:gloo'
        with self.assertRaises(adapter.UnsupportedAdapterVersion):self.check(d,e)
    def test_backend_query_errors_propagate(self):
        d,e,g=self.fixture();d.get_backend_config=lambda group=None:(_ for _ in ()).throw(RuntimeError('group destroyed'))
        with self.assertRaisesRegex(RuntimeError,'group destroyed'):self.check(d,e)
    def test_initialization_rank_and_mesh_checks_preserved(self):
        for failure in ['uninitialized','rank','world','cpu_mesh','mesh_ndim','mesh_size','mesh_rank','mesh_ranks','group_none','group_size','group_rank','group_ranks']:
            with self.subTest(failure=failure):
                d,e,g=self.fixture()
                if failure=='uninitialized':d.is_initialized=lambda:False
                elif failure=='rank':d.get_rank=lambda group=None:2
                elif failure=='world':d.get_world_size=lambda group=None:3
                elif failure=='cpu_mesh':e.device_mesh.device_type='cpu'
                elif failure=='mesh_ndim':e.device_mesh.ndim=2
                elif failure=='mesh_size':e.device_mesh.size=lambda:1
                elif failure=='mesh_rank':e.device_mesh.get_rank=lambda:1
                elif failure=='mesh_ranks':e.device_mesh.mesh.reshape=lambda *a:types.SimpleNamespace(tolist=lambda:[1,0])
                elif failure=='group_none':e.device_mesh.get_group=lambda:None
                elif failure=='group_size':g.size=lambda:1
                elif failure=='group_rank':g.rank=lambda:1
                elif failure=='group_ranks':d.get_process_group_ranks=lambda group:[1,0]
                with self.assertRaises(adapter.UnsupportedAdapterVersion):self.check(d,e)

if __name__=='__main__':unittest.main()
