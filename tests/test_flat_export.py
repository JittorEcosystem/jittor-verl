from types import SimpleNamespace

import pytest

from jittor_verl import flat_export as export


class _Shard:
    device = SimpleNamespace(type="cuda")


def test_public_stream_is_lazy_and_checked_at_exhaustion(monkeypatch, capsys):
    calls = []
    params = dict.fromkeys(["z", "b"])

    def stream(values, device):
        assert values is params and device == 1
        for key in values:
            calls.append(key)
            yield key, SimpleNamespace(device=SimpleNamespace(type="cuda"))

    monkeypatch.setenv("JITTOR_VERL_EXECUTION_EVIDENCE_DIR", "1")
    it = export._checked_weights(params, 1, _Shard, stream)
    assert not calls
    assert next(it)[0] == "z" and calls == ["z"]
    assert not capsys.readouterr().out
    assert list(dict(it)) == ["b"]
    assert capsys.readouterr().out.count("JITTOR_VERL_FULL_EXPORT tensors=2") == 1


@pytest.mark.parametrize("keys", [(), ("a",), ("b", "a"), ("a", "a"), ("a", "b", "c")])
def test_rejects_broken_exports(keys, monkeypatch, capsys):
    monkeypatch.setenv("JITTOR_VERL_EXECUTION_EVIDENCE_DIR", "1")
    t = SimpleNamespace(device=SimpleNamespace(type="cuda"))
    with pytest.raises(RuntimeError, match="CUDA rollout weights"):
        list(export._checked_weights({"a": t, "b": t}, 1, _Shard,
                                     lambda *_: ((key, t) for key in keys)))
    assert not capsys.readouterr().out


@pytest.mark.parametrize("value", [_Shard(), SimpleNamespace(device=SimpleNamespace(type="cpu"))])
def test_rejects_shards_and_host_weights(value):
    with pytest.raises(RuntimeError, match="unsharded CUDA"):
        list(export._checked_weights({"x": value}, 0, _Shard, lambda *_: [("x", value)]))


def test_flat_export_requires_opt_in_and_cuda(monkeypatch):
    registered = []
    monkeypatch.delenv(export.OPT_IN, raising=False)
    export.register(lambda *args: registered.append(args))
    assert not registered
    monkeypatch.setenv(export.OPT_IN, "1")
    monkeypatch.setenv("VERL_DEVICE", "npu")
    with pytest.raises(export.UnsupportedAdapterVersion):
        export.register(lambda *args: registered.append(args))
    monkeypatch.setenv("VERL_DEVICE", "cuda")
    export.register(lambda *args: registered.append(args))
    assert registered == [(export.MODULE, export.patch_engine)]
