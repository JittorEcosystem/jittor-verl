"""Pure owned wire contracts; real teacher CUDA execution is separate evidence."""
import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace
import pytest

SOURCE = Path(__file__).resolve().parents[1] / 'jittor_verl/hf_async_rollout.py'
TREE = ast.parse(SOURCE.read_text())
NAMES = {'_teacher_prompt_scores', '_server_actor_name'}
ENV = {'hashlib': hashlib}
exec(compile(ast.Module(body=[n for n in TREE.body if isinstance(n, ast.FunctionDef)
                             and n.name in NAMES], type_ignores=[]), str(SOURCE), 'exec'), ENV)


def test_teacher_actor_names_are_distinct_and_student_name_unchanged():
    name = ENV['_server_actor_name']
    assert name(2) == 'hf_async_server_2_0'
    assert name(2, True, 'teacher-A') != name(2, True, 'teacher-B')
    assert name(2, True, 'teacher-A') == name(2, True, 'teacher-A')
    with pytest.raises(ValueError): name(2, True, '')


@pytest.mark.parametrize('width,error', [(True, TypeError), (-1, NotImplementedError),
                                         (1.5, TypeError)])
def test_prompt_score_width_rejects_invalid_protocol_requests(width, error):
    with pytest.raises(error):
        ENV['_teacher_prompt_scores'](None, None, None, width)


@pytest.mark.parametrize('shape,ids_shape,width,error', [
    ((2, 3, 4), (1, 3), 0, ValueError), ((1, 3, 4), (1, 2), 0, ValueError),
    ((1, 0, 4), (1, 0), 0, ValueError), ((1, 3, 4), (1, 3), 5, ValueError),
])
def test_prompt_score_shape_and_vocabulary_contract(shape, ids_shape, width, error):
    logits = SimpleNamespace(shape=shape, ndim=len(shape), device='cuda:0')
    ids = SimpleNamespace(shape=ids_shape, ndim=len(ids_shape), device='cuda:0')
    with pytest.raises(error): ENV['_teacher_prompt_scores'](None, logits, ids, width)


def test_teacher_scoring_keeps_shift_padding_and_device_computation():
    text = ast.unparse(next(n for n in TREE.body if isinstance(n, ast.FunctionDef)
                           and n.name == '_teacher_prompt_scores'))
    assert 'logits[0, :-1].detach().float()' in text
    assert 'input_ids[0, 1:]' in text
    assert 'log_softmax' in text and 'gather' in text and 'topk' in text
    assert 'cpu(' not in text and 'numpy(' not in text
    assert 'torch_api.cat((token_ids, ids_pad), dim=0)' in text


def test_teacher_update_rejection_is_in_all_three_existing_weight_methods():
    server = next(n for n in ast.walk(TREE) if isinstance(n, ast.ClassDef)
                  and n.name == '_HFAsyncServer')
    for name in ('begin_weight_update', 'update_weight', 'finish_weight_update'):
        method = next(n for n in server.body if isinstance(n, ast.AsyncFunctionDef)
                      and n.name == name)
        first = method.body[0]
        assert isinstance(first, ast.If) and ast.unparse(first.test) == 'self.is_teacher_model'
        assert isinstance(first.body[0], ast.Raise)
