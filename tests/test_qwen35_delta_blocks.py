"""Opt-in boundary for the packed Qwen3.5 path. Accelerator checks run separately."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from jittor_verl import qwen35_delta_blocks as blocks


ROOT = Path(__file__).resolve().parents[1] / "tools" / "reproduction"


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


@pytest.mark.parametrize("backend", ["cuda", "acl"])
def test_backend_opt_in(monkeypatch, backend):
    active = {}
    monkeypatch.setenv("JT_BACKEND", backend)
    for key, flag in blocks.FLAGS.items():
        monkeypatch.setenv(flag, "0" if key == backend else "1")
    blocks.register(active.__setitem__)
    assert not active
    monkeypatch.setenv(blocks.FLAGS[backend], "1")
    blocks.register(active.__setitem__)
    assert active == {blocks.MODULE: blocks.patch}


def test_changed_source_rejected(monkeypatch):
    monkeypatch.setenv("JT_BACKEND", "cuda")
    monkeypatch.setenv(blocks.FLAGS["cuda"], "1")
    module = SimpleNamespace(__file__=__file__, _packed_chunk_gated_delta_rule=lambda: None)
    with pytest.raises(blocks.UnsupportedAdapterVersion, match="unverified verl"):
        blocks.patch(module)


def test_packed_ownership_and_fallback(monkeypatch):
    monkeypatch.setenv("JT_BACKEND", "cuda")
    monkeypatch.setenv(blocks.FLAGS["cuda"], "1")
    monkeypatch.setattr(blocks, "VERL_SHA", blocks.sha256(Path(__file__).read_bytes()).hexdigest())
    monkeypatch.setattr(blocks, "replace", lambda obj, name, new, old: setattr(obj, name, new))
    monkeypatch.setattr(blocks, "_specialize", lambda fn: "selected")
    fn = SimpleNamespace(__module__=blocks.ORIGINAL, __name__="torch_chunk_gated_delta_rule")
    model = SimpleNamespace(chunk_gated_delta_rule=fn)
    module = SimpleNamespace(__file__=__file__, _packed_chunk_gated_delta_rule=lambda self, *a: self.chunk_gated_delta_rule)
    assert blocks.patch(module)
    assert not blocks.patch(module)

    def call(device, cp=None):
        query = SimpleNamespace(device=SimpleNamespace(type=device))
        return module._packed_chunk_gated_delta_rule(model, query, None, None, None, None, None, None, cp)

    assert call("cuda") == "selected" and model.chunk_gated_delta_rule is fn
    assert call("cuda", object()) is fn and call("cpu") is fn and call("npu") is fn
    fn.__module__ = "other"
    assert call("cuda") is fn


def test_invalid_cuda_sampler_rejected_before_profile_creation(tmp_path):
    source, dest = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    for name in ("cuda-profiles.json", "reproduce_cuda.py"):
        (source / name).write_bytes((ROOT / name).read_bytes())
    tool = load_tool("prepare_delta_blocks")
    with pytest.raises(FileNotFoundError):
        tool.prepare("cuda-ppo", source, dest)
    assert not dest.exists()
    (source / "ppo_timed_sampler.py").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="timed sampler"):
        tool.prepare("cuda-ppo", source, dest)
    assert not dest.exists()


@pytest.mark.parametrize("case", ["cuda-ppo", "npu-ppo", "npu-gdpo"])
def test_reproduce_exact_worker_flags(tmp_path, case):
    tool = load_tool("prepare_delta_blocks")
    source, dest = tmp_path / "base", tmp_path / "target"
    backend, alg = case.split("-")
    if case == "cuda-ppo":
        source = ROOT
    elif case == "npu-ppo":
        load_tool("prepare_ascend16").prepare(ROOT.parents[1], source, pwrite=True, both_backoff=True)
    else:
        load_tool("prepare_ascend43").prepare(ROOT.parents[1], source, private_states=True, pwrite=True, fixed_256=True)
    tool.prepare(case, source, dest)
    runner = f"reproduce_{backend}.py"
    config = f"{backend}-profiles.json"
    assert (source / runner).read_bytes() == (dest / runner).read_bytes()
    sampler = "ppo_timed_sampler.py"
    if case == "cuda-ppo":
        assert (dest / sampler).read_bytes() == (source / sampler).read_bytes()
    else:
        assert not (dest / sampler).exists()
    expected = json.loads((source / config).read_bytes())
    if backend == "cuda":
        assert expected[alg]["env"][blocks.FLAGS["cuda"]] == "1"
        assert expected[alg]["env"]["JT_AUTO_FLUSH_OPS"] == "0"
        assert expected[alg]["env"]["JT_ASYNC_FLUSH_OPS"] == "0"
        assert (source / config).read_bytes() == (dest / config).read_bytes()
    else:
        expected[alg]["env"][blocks.FLAGS["acl"]] = "1"
    assert json.loads((dest / config).read_bytes()) == expected
    measured = {
        "cuda-ppo": "fbb8ae6bd3226e84777c57b6be76510ca9ebefc7ae6949c5044dad556c4d74e4",
        "npu-gdpo": "5189e40b603d9d32b731c96d1e4308303be7fb2263a7559c1464d898cb124efa",
    }
    if case in measured:
        assert blocks.sha256((dest / config).read_bytes()).hexdigest() == measured[case]
    with pytest.raises(FileExistsError):
        tool.prepare(case, source, dest)
    # The CUDA default is itself a valid source. A modified profile must fail.
    (dest / config).write_bytes((dest / config).read_bytes() + b" ")
    with pytest.raises(ValueError, match="baseline"):
        tool.prepare(case, dest, tmp_path / "extra")


@pytest.mark.parametrize("mode, digest", [
    ("auto", "b380948a64361455fca4223bb012dd42f7afdc4d7dd113025782ae5b6a30bc72"),
    ("auto-blocks", "44be7f7fbff3c7756427f93a2d6af41ea397e5da6698bd72161baa1c9b754431"),
    ("lazy", "32fa3a5dbd73b2d8884dac0c2d94ab0799caf3d292628e6ef9ab21bdbfa4d88a"),
    ("lazy-blocks", "fbb8ae6bd3226e84777c57b6be76510ca9ebefc7ae6949c5044dad556c4d74e4"),
])
def test_cuda_ppo_profile_variants(tmp_path, mode, digest):
    dest = tmp_path / mode
    tool = load_tool("prepare_delta_blocks")
    tool.prepare("cuda-ppo", ROOT, dest, cuda_mode=mode)
    cfg = (dest / "cuda-profiles.json").read_bytes()
    expected = json.loads((ROOT / "cuda-profiles.json").read_bytes())
    env = expected["ppo"]["env"]
    if mode.startswith("auto"):
        del env["JT_AUTO_FLUSH_OPS"], env["JT_ASYNC_FLUSH_OPS"]
    if not mode.endswith("-blocks"):
        del env["JITTOR_VERL_CUDA_DELTA_BLOCKS"]
    assert json.loads(cfg) == expected
    assert blocks.sha256(cfg).hexdigest() == digest
    for file in ("reproduce_cuda.py", "ppo_timed_sampler.py"):
        assert (dest / file).read_bytes() == (ROOT / file).read_bytes()


@pytest.mark.parametrize("case, mode", [("npu-ppo", "lazy"), ("npu-gdpo", "lazy-blocks"), ("cuda-ppo", "invalid")])
def test_deferred_profile_rejects_other_cases(tmp_path, case, mode):
    dest = tmp_path / "out"
    with pytest.raises(ValueError, match="cuda_mode"):
        load_tool("prepare_delta_blocks").prepare(case, ROOT, dest, cuda_mode=mode)
    assert not dest.exists()
