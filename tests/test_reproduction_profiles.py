"""Offline contracts for the published performance runners."""
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1] / "tools" / "reproduction"


@pytest.mark.parametrize("backend,algorithm,count,start,cards", [
    ("cuda", "ppo", 5, 3, 2),
    ("cuda", "gdpo", 15, 10, 2),
    ("npu", "ppo", 5, 3, 2),
    ("npu", "gdpo", 5, 3, 1),
])
def test_profile_window_and_incomplete_run(tmp_path, backend, algorithm, count, start, cards):
    spec = importlib.util.spec_from_file_location("runner", ROOT / f"reproduce_{backend}.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    profile = json.loads((ROOT / f"{backend}-profiles.json").read_text())[algorithm]
    assert f"trainer.total_training_steps={count}" in profile["flags"]
    assert f"trainer.n_gpus_per_node={cards}" in profile["flags"]
    if backend == "cuda" and algorithm == "ppo":
        runner.check_file(ROOT / "ppo_timed_sampler.py", runner.SAMPLER_SHA)
    body = ("timing_s/save_checkpoint:1 timing_s/gen:0.1 timing_s/update_actor:0.2 "
            "timing_s/update_critic:0.1 timing_s/update_weights:0.1 actor/grad_norm:1 "
            "critic/grad_norm:2 perf/total_num_tokens:155 response_length/mean:16 "
            "response_length/max:16")
    path = tmp_path / "train.log"
    rows = [f"step:{i} timing_s/step:{i + 1} {body}\n" for i in range(1, count + 1)]
    path.write_text("".join(rows))
    report = runner.report(path, algorithm)
    assert report["timed_steps"] == [start, start + 1, start + 2]
    assert report["seconds_per_step"] == start + 2
    assert report["seconds_excluding_save"] == start + 1
    assert report["tokens_per_second"] == pytest.approx(155 / (start + 2))
    for bad in [rows[:-1], rows + [rows[-1]],
                [rows[0].replace("actor/grad_norm:1", "actor/grad_norm:nan"), *rows[1:]]]:
        path.write_text("".join(bad))
        with pytest.raises(ValueError):
            runner.report(path, algorithm)


def test_cuda_profile_rejects_unreported_overrides():
    spec = importlib.util.spec_from_file_location("runner", ROOT / "reproduce_cuda.py")
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)

    profile = {"flags": ["data.train_batch_size=2"], "env": {}, "sha256": {}}
    argv = ["python", "-B", "-u", "-m", "jittor_verl.grpo_entry", *profile["flags"],
            "data.train_files=train", "data.val_files=test", "actor_rollout_ref.model.path=model",
            "critic.model.path=model", "trainer.default_local_dir=save", "trainer.rollout_data_dir=rollout",
            "hydra.run.dir=hydra"]
    argv.extend(replay.PREFIX + key + '="path"' for key in (
        "JITTOR_HOME", "TMPDIR", "DIST_INIT_METHOD", "JITTOR_VERL_RAY_CUDA_CONTEXT_DIR",
        "JITTOR_VERL_EXECUTION_EVIDENCE_DIR", "JITTOR_VERL_RAY_CUDA_STARTUP_MASK",
        "JITTOR_VERL_RAY_CUDA_STARTUP_UUIDS"))
    assert replay.archive_options(argv, profile, False)["critic.model.path"] == "model"
    for override in (replay.PREFIX + 'JITTOR_VERL_CUDA_IPC_GROUP="1"',
                     "++actor_rollout_ref.actor.fsdp_config.param_offload=true", "data.train_batch_size=2"):
        with pytest.raises(ValueError):
            replay.archive_options([*argv, override], profile, False)
    with pytest.raises(ValueError, match="entry point"):
        replay.archive_options([*argv[:4], "other.module", *argv[5:]], profile, False)
    with pytest.raises(ValueError, match="same model"):
        replay.archive_options([s.replace("critic.model.path=model", "critic.model.path=other") for s in argv],
                               profile, False)


def test_cuda_flat_export_requires_explicit_ppo_request_and_complete_state(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("runner", ROOT / "reproduce_cuda.py")
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    flag = "JITTOR_VERL_CUDA_FLAT_EXPORT"
    checked = []
    monkeypatch.setattr(replay, "check_archive", lambda profile, *a, **kw: checked.append(profile["env"].get(flag)))
    for extra in ([], ["--flat-export"], []):
        monkeypatch.setattr("sys.argv", ["runner", "ppo", "--check-archive", "launch.json", *extra])
        replay.main()
    assert checked == [None, "1", None]
    for alg, mode in (("gdpo", "--check-archive"), ("ppo", "--report-log")):
        monkeypatch.setattr("sys.argv", ["runner", alg, "--flat-export", mode, str(tmp_path / "run")])
        with pytest.raises(SystemExit) as exc:
            replay.main()
        assert exc.value.code == 2
    marker = "JITTOR_VERL_FULL_EXPORT tensors=474"
    replay.check_flat_export(marker)
    for bad in ("", marker.replace("474", "0"), marker + "\n" + marker.replace("474", "473")):
        with pytest.raises(ValueError, match="export evidence"):
            replay.check_flat_export(bad)


def test_scaled_ppo_profile_and_archived_inputs(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("runner", ROOT / "reproduce_npu.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    cfg = json.loads((ROOT / "npu-profiles.json").read_text())["ppo"]
    legacy = dict(cfg["env"])
    active = runner.scaled_ppo(cfg)
    assert cfg["env"] == legacy
    assert legacy.pop("JITTOR_VERL_UNSCALED_FP16") == "1"
    assert active["env"] == dict(legacy, JITTOR_VERL_GRPO_INITIAL_SCALE="0.03125",
                                  JITTOR_VERL_CRITIC_INITIAL_SCALE="0.03125",
                                  JITTOR_VERL_AMP_CHECKPOINT="1",
                                  JITTOR_VERL_CHECKPOINT_PROTOCOL5="1",
                                  JITTOR_VERL_SPARSE_CHECKPOINT="1")
    assert active["sha256"] == cfg["sha256"] and active["flags"] == cfg["flags"]
    with pytest.raises(ValueError, match="Unexpected"):
        runner.scaled_ppo(active)
    model = tmp_path / "model"
    argv, _ = runner.command(active, "ppo", model, tmp_path, tmp_path, tmp_path, tmp_path, "1,2")
    monkeypatch.setattr(runner, "check_file", lambda path, digest: None)
    assert runner.verify(argv, active, "ppo")["environment"] == len(active["env"])
    with pytest.raises(ValueError):
        runner.verify(argv, cfg, "ppo")
    archive = tmp_path / "launch.json"
    archive.write_text(json.dumps({"command": argv}))
    monkeypatch.setattr("sys.argv", ["runner", "ppo", "--scaled-ppo", "--check-archive", str(archive)])
    runner.main()
    for alg, action in (("gdpo", "--check-archive"), ("ppo", "--report-log")):
        monkeypatch.setattr("sys.argv", ["runner", alg, "--scaled-ppo", action, str(archive)])
        with pytest.raises(SystemExit) as exc:
            runner.main()
        assert exc.value.code == 2


def test_ascend_gdpo_uses_measured_rollout_seed_only(tmp_path):
    spec = importlib.util.spec_from_file_location("seed43", ROOT / "prepare_ascend43.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    repo = tmp_path / "source"
    src = repo / "tools" / "reproduction"
    src.mkdir(parents=True)
    for name in ("npu-profiles.json", "reproduce_npu.py"):
        (src / name).write_bytes((ROOT / name).read_bytes())
    out = tmp_path / "output"
    tool.prepare(repo, out)
    assert (out / "reproduce_npu.py").read_bytes() == (ROOT / "reproduce_npu.py").read_bytes()
    expected = json.loads((ROOT / "npu-profiles.json").read_bytes())
    flags = expected["gdpo"]["flags"]
    assert "data.seed=42" in flags and "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1" in flags
    flags[flags.index("actor_rollout_ref.rollout.seed=42")] = "actor_rollout_ref.rollout.seed=43"
    assert json.loads((out / "npu-profiles.json").read_bytes()) == expected
    with pytest.raises(FileExistsError):
        tool.prepare(repo, out)
    (src / "npu-profiles.json").write_text(json.dumps(expected))
    with pytest.raises(ValueError, match="rollout seed"):
        tool.prepare(repo, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_ascend_ppo_fixed_response_budget(tmp_path):
    spec = importlib.util.spec_from_file_location("fixed16", ROOT / "prepare_ascend16.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    repo = tmp_path / "repo"
    src = repo / "tools" / "reproduction"
    src.mkdir(parents=True)
    for name in ("npu-profiles.json", "reproduce_npu.py"):
        (src / name).write_bytes((ROOT / name).read_bytes())
    out = tmp_path / "profile"
    tool.prepare(repo, out)
    expected = json.loads((ROOT / "npu-profiles.json").read_bytes())
    flags = expected["ppo"]["flags"]
    flags[flags.index("data.max_response_length=128")] = "data.max_response_length=16"
    flags.append("actor_rollout_ref.rollout.ignore_eos=true")
    assert json.loads((out / "npu-profiles.json").read_bytes()) == expected
    assert (out / "reproduce_npu.py").read_bytes() == (ROOT / "reproduce_npu.py").read_bytes()
    with pytest.raises(FileExistsError):
        tool.prepare(repo, out)
    (src / "npu-profiles.json").write_text(json.dumps(expected))
    with pytest.raises(ValueError, match="changed source"):
        tool.prepare(repo, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


@pytest.mark.parametrize("number,alg,flag,key,value", [
    ("16", "ppo", "pwrite", "JITTOR_VERL_CHECKPOINT_IO", "pwrite"),
    ("43", "gdpo", "private_states", "JITTOR_VERL_NPU_PRIVATE_STATES", "1"),
])
def test_ascend_optional_optimizations(tmp_path, number, alg, flag, key, value):
    spec = importlib.util.spec_from_file_location("prep", ROOT / f"prepare_ascend{number}.py")
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    base, active = tmp_path / "baseline", tmp_path / "active"
    prep.prepare(ROOT.parents[1], base)
    prep.prepare(ROOT.parents[1], active, **{flag: True})
    assert (base / "reproduce_npu.py").read_bytes() == (active / "reproduce_npu.py").read_bytes()
    expected = json.loads((base / "npu-profiles.json").read_bytes())
    assert key not in expected[alg]["env"]
    expected[alg]["env"][key] = value
    assert json.loads((active / "npu-profiles.json").read_bytes()) == expected
    alt = tmp_path / "controlled"
    invalid = tmp_path / "invalid"
    if alg == "ppo":
        with pytest.raises(ValueError, match="pwrite"):
            prep.prepare(ROOT.parents[1], invalid, critic_backoff=True)
        with pytest.raises(ValueError, match="pwrite"):
            prep.prepare(ROOT.parents[1], invalid, both_backoff=True)
        with pytest.raises(ValueError, match="only one"):
            prep.prepare(ROOT.parents[1], invalid, pwrite=True, critic_backoff=True, both_backoff=True)
        prep.prepare(ROOT.parents[1], alt, pwrite=True, critic_backoff=True)
        paired = tmp_path / "paired"
        prep.prepare(ROOT.parents[1], paired, pwrite=True, both_backoff=True)
        paired_cfg = json.loads((paired / "npu-profiles.json").read_bytes())
        assert paired_cfg["ppo"]["env"]["JITTOR_VERL_GRPO_INITIAL_SCALE"] == "0.015625"
        paired_cfg["ppo"]["env"]["JITTOR_VERL_GRPO_INITIAL_SCALE"] = "0.03125"
        assert paired_cfg == json.loads((alt / "npu-profiles.json").read_bytes())
        assert (paired / "reproduce_npu.py").read_bytes() == (base / "reproduce_npu.py").read_bytes()
        env = expected[alg]["env"]
        assert env.pop("JITTOR_VERL_UNSCALED_FP16") == "1"
        env.update(JITTOR_VERL_GRPO_INITIAL_SCALE="0.03125",
                   JITTOR_VERL_CRITIC_INITIAL_SCALE="0.015625",
                   JITTOR_VERL_AMP_CHECKPOINT="1",
                   JITTOR_VERL_CHECKPOINT_PROTOCOL5="1",
                   JITTOR_VERL_SPARSE_CHECKPOINT="1")
    else:
        with pytest.raises(ValueError, match="private-states"):
            prep.prepare(ROOT.parents[1], invalid, pwrite=True)
        with pytest.raises(ValueError, match="pwrite"):
            prep.prepare(ROOT.parents[1], invalid, private_states=True, fixed_256=True)
        io = tmp_path / "io"
        prep.prepare(ROOT.parents[1], io, private_states=True, pwrite=True)
        expected[alg]["env"].update(JITTOR_VERL_CHECKPOINT_PROTOCOL5="1",
                                    JITTOR_VERL_SPARSE_CHECKPOINT="1",
                                    JITTOR_VERL_CHECKPOINT_IO="pwrite")
        assert json.loads((io / "npu-profiles.json").read_bytes()) == expected
        prep.prepare(ROOT.parents[1], alt, private_states=True, pwrite=True, fixed_256=True)
        flags = expected[alg]["flags"]
        for name in ("data.max_response_length", "actor_rollout_ref.rollout.response_length"):
            flags[flags.index(name + "=512")] = name + "=256"
        flags.append("actor_rollout_ref.rollout.ignore_eos=true")
    assert not invalid.exists()
    assert (alt / "reproduce_npu.py").read_bytes() == (ROOT / "reproduce_npu.py").read_bytes()
    assert json.loads((alt / "npu-profiles.json").read_bytes()) == expected
