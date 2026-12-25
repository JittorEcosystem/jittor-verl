"""Replay the five-step Ascend PPO or GDPO profile with installed packages.

Source the CANN environment. Supply the model and a directory containing
train.parquet, test.parquet and (for GDPO only) the original rlla.py.
Use an explicitly allocated ASCEND_RT_VISIBLE_DEVICES mask. The runner
requires two idle devices for PPO, one for GDPO, and a fresh output path.
--check-archive and --report-log never launch a training process.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time


PREFIX = "++ray_kwargs.ray_init.runtime_env.env_vars."
FILES = {"data.train_files": "train.parquet", "data.val_files": "test.parquet",
         "reward.custom_reward_function.path": "rlla.py"}
RUNTIME = {"JITTOR_HOME", "ASCEND_RT_VISIBLE_DEVICES", "JT_HCCL_ROOTINFO_FILE",
           "TMPDIR", "JITTOR_VERL_EXECUTION_EVIDENCE_DIR"}
OUTPUT = {"trainer.default_local_dir", "trainer.rollout_data_dir", "hydra.run.dir"}


def check_file(path, digest):
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"Input differs from recorded profile: {path.name}")


def mask(value, alg):
    items = value.split(",")
    if (len(items) != (2 if alg == "ppo" else 1) or len(set(items)) != len(items)
            or not all(re.fullmatch(r"0|[1-9]\d*", x) for x in items)):
        raise ValueError(f"Invalid Ascend device mask for {alg}")
    return items


def idle(devices):
    for i in range(10):
        info = subprocess.check_output(["npu-smi", "info"], text=True)
        free = re.findall(r"No running processes found in NPU (\d+)", info)
        if not set(devices).issubset(free):
            raise RuntimeError("Selected NPU is busy or its idle state is unknown")
        if i < 9:
            time.sleep(5)


def parse(argv):
    fields = {}
    for item in argv:
        key, value = item.split("=", 1)
        if key in fields:
            raise ValueError(f"Duplicate argument: {key}")
        fields[key] = value
    return fields


def verify(argv, cfg, alg, prepare=None):
    if argv[1:5] != ["-B", "-u", "-m", "jittor_verl.grpo_entry"]:
        raise ValueError("Unexpected training entry point")
    actual = parse(argv[5:])
    known = parse(cfg["flags"])
    known.update({PREFIX + k: json.dumps(v) for k, v in cfg["env"].items()})
    inputs = {k: n for k, n in FILES.items() if k in cfg["sha256"]}
    paths = set(inputs) | {"actor_rollout_ref.model.path"} | OUTPUT
    if alg == "ppo":
        paths.add("critic.model.path")
    expected = set(known) | paths | {PREFIX + k for k in RUNTIME}
    if set(actual) != expected:
        raise ValueError(f"Unexpected or missing arguments: {sorted(set(actual) ^ expected)}")
    for key, value in known.items():
        if actual[key] != value:
            raise ValueError(f"Option differs: {key}")
    mask(json.loads(actual[PREFIX + "ASCEND_RT_VISIBLE_DEVICES"]), alg)
    model = Path(actual["actor_rollout_ref.model.path"]).resolve()
    if alg == "ppo" and Path(actual["critic.model.path"]).resolve() != model:
        raise ValueError("Actor and Critic must start from the same model")
    for filename, digest in cfg["sha256"]["model"].items():
        check_file(model / filename, digest)
    for key in inputs:
        check_file(Path(actual[key]), cfg["sha256"][key])
    if prepare:
        prepare.mkdir(parents=True, exist_ok=False)
        for key, name in inputs.items():
            (prepare / name).symlink_to(Path(actual[key]).resolve(strict=True))
    return {"options": len(cfg["flags"]), "environment": len(cfg["env"]),
            "inputs": len(inputs), "model_files": len(cfg["sha256"]["model"])}


def command(cfg, alg, model, inputs, out, cache, tmp, visible):
    env = dict(cfg["env"], ASCEND_RT_VISIBLE_DEVICES=visible, JITTOR_HOME=str(cache),
               JT_HCCL_ROOTINFO_FILE=str(tmp / "hccl"), TMPDIR=str(tmp),
               JITTOR_VERL_EXECUTION_EVIDENCE_DIR=str(out / "evidence"))
    args = list(cfg["flags"])
    args.extend(f"{k}={inputs / n}" for k, n in FILES.items() if k in cfg["sha256"])
    args.append(f"actor_rollout_ref.model.path={model}")
    if alg == "ppo":
        args.append(f"critic.model.path={model}")
    args.extend([f"trainer.default_local_dir={out / 'checkpoints'}",
                 f"trainer.rollout_data_dir={out / 'rollouts'}", f"hydra.run.dir={out / 'hydra'}"])
    args.extend(PREFIX + k + "=" + json.dumps(v) for k, v in env.items())
    return [sys.executable, "-B", "-u", "-m", "jittor_verl.grpo_entry", *args], env


def report(log, alg):
    steps = {}
    for line in log.read_text(errors="replace").splitlines():
        if "timing_s/step:" not in line:
            continue
        line = re.sub(r"\x1b\[[0-9;]*m", "", line)
        line = re.sub(r"np\.(?:float|int)(?:16|32|64)\(([-+eE0-9.]+|nan|[+-]?inf)\)", r"\1", line)
        fields = dict(re.findall(r"(?:^|\s)([a-zA-Z0-9_/]+):([-+0-9.eE]+|nan|[+-]?inf)(?=\s|$)", line))
        step = int(fields["step"])
        if step in steps:
            raise ValueError("duplicate step")
        fields = {k: float(v) for k, v in fields.items() if k in (
            "timing_s/step", "timing_s/save_checkpoint", "timing_s/gen",
            "timing_s/update_actor", "timing_s/update_critic", "timing_s/update_weights",
            "actor/grad_norm", "critic/grad_norm", "perf/total_num_tokens", "timing_s/old_log_prob",
            "response_length/max", "response_length/mean", "critic/rewards/mean")}
        required = {"timing_s/step", "timing_s/save_checkpoint", "timing_s/gen", "actor/grad_norm",
                    "timing_s/update_actor", "timing_s/update_weights", "perf/total_num_tokens"}
        if alg == "ppo":
            required.update({"critic/grad_norm", "timing_s/update_critic"})
        if not required.issubset(fields):
            raise ValueError(f"Missing measurements at step {step}: {sorted(required - fields.keys())}")
        if not all(map(math.isfinite, fields.values())):
            raise ValueError(f"non-finite measurement at step {step}")
        steps[step] = fields
    last, start = 5, 3
    if set(steps) != set(range(1, last + 1)):
        raise ValueError("incomplete execution")
    if any(z["timing_s/step"] <= 0 or z["perf/total_num_tokens"] <= 0 for z in steps.values()):
        raise ValueError("Invalid timing or token count")
    rows = [steps[i] for i in range(start, start + 3)]
    seconds = sum(r["timing_s/step"] for r in rows)
    return {"timed_steps": list(range(start, start + 3)), "seconds_per_step": seconds / 3,
            "seconds_excluding_save": statistics.mean(r["timing_s/step"] - r["timing_s/save_checkpoint"] for r in rows),
            "tokens_per_second": sum(r["perf/total_num_tokens"] for r in rows) / seconds, "steps": steps}


def scaled_ppo(cfg):
    """Use the two-rank FP16 profile with per-role scalers and protocol 5."""
    env = cfg["env"].copy()
    options = dict(JITTOR_VERL_GRPO_INITIAL_SCALE="0.03125",
                   JITTOR_VERL_CRITIC_INITIAL_SCALE="0.03125",
                   JITTOR_VERL_AMP_CHECKPOINT="1",
                   JITTOR_VERL_CHECKPOINT_PROTOCOL5="1",
                   JITTOR_VERL_SPARSE_CHECKPOINT="1")
    if env.pop("JITTOR_VERL_UNSCALED_FP16", None) != "1" or options.keys() & env.keys():
        raise ValueError("Unexpected FP16 or checkpoint configuration")
    return dict(cfg, env={**env, **options})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("algorithm", choices=("ppo", "gdpo"))
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--check-archive", type=Path)
    actions.add_argument("--report-log", type=Path)
    for name in ("inputs", "model", "out", "prepare-inputs", "jit-home"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--scaled-ppo", action="store_true",
                        help="Enable PPO loss scaling, scaler state and sparse protocol 5 saves")
    opts = parser.parse_args()
    alg = opts.algorithm
    cfg = json.loads(Path(__file__).with_name("npu-profiles.json").read_text())[alg]
    if opts.scaled_ppo:
        if alg != "ppo" or opts.report_log:
            parser.error("--scaled-ppo requires PPO training or --check-archive")
        cfg = scaled_ppo(cfg)
    if opts.prepare_inputs and not opts.check_archive:
        parser.error("--prepare-inputs requires --check-archive")
    if opts.check_archive:
        argv = json.loads(opts.check_archive.read_text())["command"]
        print(json.dumps(verify(argv, cfg, alg, opts.prepare_inputs)))
        return
    if opts.report_log:
        print(json.dumps(report(opts.report_log, alg)))
        return
    if not (opts.inputs and opts.model and opts.out):
        parser.error("training requires --inputs, --model and --out")
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    devices = mask(visible, alg)
    model, inputs, out = (p.resolve() for p in (opts.model, opts.inputs, opts.out))
    cache = opts.jit_home.resolve() if opts.jit_home else out / "jit"
    if any(re.search(r"[\s,={}\[\]]", str(p)) for p in (model, inputs, out, cache)):
        parser.error("Hydra paths must be free of whitespace and special characters")
    if out.exists():
        parser.error("output must not exist")
    with tempfile.TemporaryDirectory(prefix="jv-npu-", dir="/tmp") as tmp:
        cmd, worker = command(cfg, alg, model, inputs, out, cache, Path(tmp), visible)
        verify(cmd, cfg, alg)
        idle(devices)
        out.mkdir(parents=True, exist_ok=False)
        for sub in ("home", "evidence", "context"):
            (out / sub).mkdir()
        cache.mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("JT_", "JITTOR", "PYTHON", "VERL_", "RAY_", "TORCH_"))}
        env.update(worker)
        env.update(HOME=str(out / "home"), RAY_TMPDIR=tmp, RAY_USAGE_STATS_ENABLED="0",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                   PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", PIP_NO_INDEX="1",
                   HYDRA_FULL_ERROR="1", RAY_worker_register_timeout_seconds="7200")
        (out / "launch.json").write_text(json.dumps({"dev": "npu", "alg": alg, "command": cmd}, indent=2))
        with (out / "train.log").open("x") as log:
            proc = subprocess.run(cmd, env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT)
        (out / "result.json").write_text(json.dumps({"rc": proc.returncode}))
        proc.check_returncode()
    result = report(out / "train.log", alg)
    (out / "timings.json").write_text(json.dumps(result, indent=2))
    print(result["seconds_per_step"])


if __name__ == "__main__":
    main()
