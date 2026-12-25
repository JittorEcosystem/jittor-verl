"""Owned protocol contracts only: no framework, model, device, or fake trace."""
import ast
import asyncio
from collections.abc import Sequence
from dataclasses import make_dataclass
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

SOURCE = Path(sys.argv.pop(1)) if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1].endswith('.py') else Path(__file__).resolve().parents[1]/'jittor_verl/hf_async_rollout.py'
TREE = ast.parse(SOURCE.read_text())
FUNCTIONS = {'_profile_option', '_profile_primitive', '_rollout_profiler_payload', '_server_init_payload', '_build_rollout_profiler'}
ENV = {'Sequence': Sequence, 'os': os}
exec(compile(ast.fix_missing_locations(ast.Module(body=[n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in FUNCTIONS], type_ignores=[])), str(SOURCE), 'exec'), ENV)
SERVER = next(n for n in ast.walk(TREE) if isinstance(n, ast.ClassDef) and n.name == '_HFAsyncServer')
METHODS = {n.name: n for n in SERVER.body if isinstance(n, ast.AsyncFunctionDef)}
for name in ('start_profile', 'stop_profile'):
    exec(compile(ast.fix_missing_locations(ast.Module(body=[METHODS[name]], type_ignores=[])), str(SOURCE), 'exec'), ENV)

def config(profiler=None):
    return SimpleNamespace(tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
                           dtype='float16', response_length=512, profiler=profiler)

def enabled(**changes):
    p = dict(enable=True, tool='torch', all_ranks=False, ranks=[1], save_path='/owned/profiles',
             tool_config={'torch': dict(contents=['cuda', 'shapes'], discrete=True,
                         profile_token_start=None, profile_token_end=None)},
             finish_hook_cmd='owned-finish-command', finish_hook_ranks=[1])
    p.update(changes)
    return p

class TestHFAsyncProfilerHost(unittest.TestCase):
    def test_disabled_payload_retains_original_structure_and_json_bytes(self):
        expected = {'config': {'tensor_model_parallel_size': 1, 'pipeline_model_parallel_size': 1,
                              'dtype': 'float16', 'response_length': 512},
                    'model': {'local_path': '/offline', 'path': '', 'trust_remote_code': False},
                    'rollout_mode': 'async', 'replica_rank': 1, 'visible_device': '2', 'backend': 'cuda'}
        for profiler in (None, {'enable': False}, {'enable': 1}, {'enable': 'true'}):
            actual = ENV['_server_init_payload'](config(profiler), SimpleNamespace(local_path='/offline'), 'async', 1, '2', 'cuda')
            self.assertEqual(json.dumps(actual), json.dumps(expected))

    def test_enabled_dict_and_dataclass_like_payload_are_json_only(self):
        for profiler in (enabled(), SimpleNamespace(**enabled())):
            p = ENV['_server_init_payload'](config(profiler), SimpleNamespace(local_path='/offline'), 'async', 1, '2', 'cuda')
            self.assertEqual(json.loads(json.dumps(p)), p)
            self.assertEqual(p['config']['profiler']['tool_config']['discrete'], True)
            self.assertEqual(p['config']['profiler']['ranks'], [1])
            self.assertEqual(p['config']['profiler']['finish_hook_cmd'], 'owned-finish-command')

    def test_schedule_and_sequence_values_preserved(self):
        p = enabled();p['ranks']=(0,2);p['tool_config']['torch']['contents']=('cuda', 'memory')
        p['tool_config']['torch']['schedule']={'skip_first':2,'wait':1,'warmup':1,'active':3,'repeat':2}
        result=ENV['_rollout_profiler_payload'](config(p),'cuda')
        self.assertEqual(result['ranks'],[0,2]);self.assertEqual(result['tool_config']['contents'],['cuda','memory'])
        self.assertEqual(result['tool_config']['schedule'],p['tool_config']['torch']['schedule'])

    def test_unsupported_backend_or_tool_is_explicit(self):
        for backend, tool in [('npu','torch'),('cuda','nsys'),('cuda',None)]:
            with self.assertRaises(NotImplementedError):ENV['_rollout_profiler_payload'](config(enabled(tool=tool)),backend)

    def test_nondefault_token_window_is_explicitly_rejected(self):
        for key in ('profile_token_start','profile_token_end'):
            p=enabled();p['tool_config']['torch'][key]=0
            with self.assertRaises(NotImplementedError):ENV['_rollout_profiler_payload'](config(p),'cuda')

    def test_missing_tool_or_save_path_and_nonprimitive_fields_fail(self):
        for p, exception in [(enabled(tool_config={}),ValueError),(enabled(save_path=''),ValueError),
                             (enabled(ranks=[object()]),TypeError),(enabled(finish_hook_cmd=object()),TypeError)]:
            with self.assertRaises(exception):ENV['_rollout_profiler_payload'](config(p),'cuda')

    def test_actor_builder_uses_public_dist_profiler_selected_config(self):
        calls=[]
        def values(**kwargs):return SimpleNamespace(**kwargs)
        def dist(**kwargs):calls.append(kwargs);return SimpleNamespace(**kwargs)
        public=ModuleType('verl.utils.profiler');public.DistProfiler=dist;public.ProfilerConfig=values
        tools=ModuleType('verl.utils.profiler.config');tools.TorchProfilerToolConfig=values;tools.TorchProfilerScheduleConfig=values
        p=ENV['_rollout_profiler_payload'](config(enabled()),'cuda')
        with patch.dict(sys.modules,{'verl.utils.profiler':public,'verl.utils.profiler.config':tools}):
            profiler=ENV['_build_rollout_profiler'](p,1,'cuda')
        self.assertEqual(len(calls),1);self.assertEqual(profiler.rank,1)
        self.assertEqual(profiler.save_file_prefix,'rollout-replica1')
        self.assertEqual(profiler.config.ranks,[1]);self.assertTrue(profiler.tool_config.discrete)
        self.assertIs(profiler.config.tool_config,profiler.tool_config)

    def test_disabled_actor_builder_does_not_import_profiler(self):
        self.assertIsNone(ENV['_build_rollout_profiler'](None,0,'cuda'))

    def test_start_forwards_all_kwargs_and_stop_suppresses_finish_command(self):
        calls=[]
        server=SimpleNamespace(profiler=SimpleNamespace(
            start=lambda **kw:calls.append(('start',kw)) or 'start-result',
            stop=lambda **kw:calls.append(('stop',kw)) or 'stop-result'))
        self.assertEqual(asyncio.run(ENV['start_profile'](server,role='rollout',profile_step=3,custom_option='exact')),'start-result')
        self.assertEqual(asyncio.run(ENV['stop_profile'](server)),'stop-result')
        self.assertEqual(calls,[('start',{'role':'rollout','profile_step':3,'custom_option':'exact'}),('stop',{'run_command':False})])
        server.profiler=None;self.assertIsNone(asyncio.run(ENV['start_profile'](server,role='ignored')))
        self.assertIsNone(asyncio.run(ENV['stop_profile'](server)))

    def test_rank_gate_and_enable_are_not_overridden_by_adapter(self):
        p=ENV['_rollout_profiler_payload'](config(enabled(ranks=[5],all_ranks=False)),'cuda')
        self.assertEqual(p['ranks'],[5]);self.assertFalse(p['all_ranks']);self.assertIs(p['enable'],True)
        # Selection remains the original public DistProfiler's responsibility.
        self.assertNotIn('check_this_rank',ast.unparse(METHODS['start_profile']))

    def test_profiler_is_initialized_only_after_actual_device_selection(self):
        init=next(n for n in SERVER.body if isinstance(n,ast.FunctionDef)and n.name=='__init__')
        set_device=next(n for n in ast.walk(init)if isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)and n.func.attr=='set_device')
        build=next(n for n in ast.walk(init)if isinstance(n,ast.Call)and isinstance(n.func,ast.Name)and n.func.id=='_build_rollout_profiler')
        self.assertLess(set_device.lineno,build.lineno)
        self.assertIn('requires tensor_model_parallel_size=1',ast.unparse(init))

    def test_generate_keeps_async_lock_and_only_sync_compute_in_annotated_closure(self):
        generate=METHODS['generate'];lock=next(n for n in ast.walk(generate)if isinstance(n,ast.AsyncWith))
        closure=next(n for n in lock.body if isinstance(n,ast.FunctionDef)and n.name=='generate_response')
        self.assertFalse(any(isinstance(n,ast.Await)for n in ast.walk(closure)))
        text=ast.unparse(lock);self.assertIn("DistProfiler.annotate(role='rollout_generate')",text)
        self.assertIn('TokenOutput(',ast.unparse(closure))
        self.assertIn('record_completed_rollout', ast.unparse(closure))
        self.assertIn('self._model_resident',ast.unparse(lock.body[0]))

if __name__=='__main__':unittest.main(verbosity=2)
