"""Recreate the audited CUDA measurements in an installed, isolated environment.

python reproduce_cuda.py ppo --inputs /path/to/inputs --model /path/to/model --out /path/to/fresh_run
The scheduler must assign two GPUs. Use --check-archive RUN/launch.json to
compare the settings to an existing run. Add --prepare-inputs PATH to export
a checked set of input links and the exact GDPO chat template.
For the optional CUDA PPO residency comparison use --resident-rollout with
the same PPO inputs, model and --jit-home and a separate output directory.
Add --poll-50ms and --resident-reference for the historical sync PPO profile.
Add --flat-export to export full CUDA FSDP2 parameters for PPO.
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


PREFIX = "++ray_kwargs.ray_init.runtime_env.env_vars."
TOOLS = ("JT_BUILD_CC_PATH", "JT_BUILD_NVCC_PATH", "JT_BUILD_NCCL_INCLUDE_PATH", "JT_BUILD_NCCL_LIB_PATH")


def check_file(path, digest):
    with path.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected SHA256 for {path.name}")


SAMPLER = "trainer.v1.sampler.custom_sampler."
SAMPLER_SHA = "d0ad06d07190214ba829a4e5bccbb83d619e7fd0fb2e367e9f2728257e3ba4c7"


def archive_options(argv, profile, poll_50ms):
    """Check the exact training entry point and option set before reading inputs."""
    if argv[1:5] != ["-B", "-u", "-m", "jittor_verl.grpo_entry"]:
        raise ValueError("Unexpected training entry point")
    actual = {}
    for item in argv[5:]:
        key, value = item.split("=", 1)
        if key in actual:
            raise ValueError(f"Duplicate argument: {key}")
        actual[key] = value
    expected = {flag.split("=", 1)[0] for flag in profile["flags"]}
    expected.update(PREFIX + name for name in profile["env"])
    expected.update(PREFIX + name for name in (
        "JITTOR_HOME", "TMPDIR", "DIST_INIT_METHOD", "JITTOR_VERL_RAY_CUDA_CONTEXT_DIR",
        "JITTOR_VERL_EXECUTION_EVIDENCE_DIR", "JITTOR_VERL_RAY_CUDA_STARTUP_MASK",
        "JITTOR_VERL_RAY_CUDA_STARTUP_UUIDS"))
    expected.update({"data.train_files", "data.val_files", "actor_rollout_ref.model.path",
                     "trainer.default_local_dir", "trainer.rollout_data_dir", "hydra.run.dir"})
    if "template_sha" in profile["sha256"]:
        expected.update({"reward.custom_reward_function.path", "actor_rollout_ref.model.custom_chat_template",
                         PREFIX + "JITTOR_VERL_REQUEST_SCHEDULE"})
    else:
        expected.add("critic.model.path")
    if poll_50ms:
        expected.update({SAMPLER + "name", SAMPLER + "path"})
    mismatch = set(actual).symmetric_difference(expected) - {PREFIX + name for name in TOOLS}
    if mismatch:
        raise ValueError(f"Unexpected or missing arguments: {sorted(mismatch)}")
    if "critic.model.path" in actual and actual["critic.model.path"] != actual["actor_rollout_ref.model.path"]:
        raise ValueError("Actor and Critic must use the same model")
    return actual


def check_archive(profile, path, prepare=None, *, poll_50ms=False):
    actual = archive_options(json.loads(path.read_text())["command"], profile, poll_50ms)
    if poll_50ms:
        if actual[SAMPLER + "name"] != "TimedSyncSampler":
            raise ValueError("Expected the audited 50 ms PPO sampler")
        sampler_path = Path(actual[SAMPLER + "path"])
        if not sampler_path.is_file() and sampler_path.parts[-3:] == ("evidence", "source", "ppo_timed_sampler.py"):
            sampler_path = path.parent / "evidence" / "source" / "ppo_timed_sampler.py"
        check_file(sampler_path, SAMPLER_SHA)
    for flag in profile["flags"]:
        key, value = flag.split("=", 1)
        if actual.get(key) != value:
            raise ValueError(f"Option differs: {key}")
    for key, value in profile["env"].items():
        if json.loads(actual[PREFIX + key]) != value:
            raise ValueError(f"Worker environment differs: {key}")
    for key in ("data.train_files", "data.val_files", "reward.custom_reward_function.path"):
        if key in profile["sha256"]:
            check_file(Path(actual[key]), profile["sha256"][key])
    if "template_sha" in profile["sha256"]:
        data = actual["actor_rollout_ref.model.custom_chat_template"].encode()
        if hashlib.sha256(data).hexdigest() != profile["sha256"]["template_sha"]:
            raise ValueError("Chat template differs")
        check_file(Path(json.loads(actual[PREFIX + "JITTOR_VERL_REQUEST_SCHEDULE"])),
                   profile["sha256"]["schedule_sha"])
    if prepare is not None:
        prepare.mkdir(parents=True, exist_ok=False)
        for key, name in (("data.train_files", "train.parquet"), ("data.val_files", "test.parquet"),
                          ("reward.custom_reward_function.path", "rlla.py")):
            if key in profile["sha256"]:
                (prepare / name).symlink_to(Path(actual[key]).resolve(strict=True))
        if "template_sha" in profile["sha256"]:
            (prepare / "chat-template.hydra").write_bytes(data)
            schedule = Path(json.loads(actual[PREFIX + "JITTOR_VERL_REQUEST_SCHEDULE"]))
            (prepare / "request-schedule.json").symlink_to(schedule.resolve(strict=True))
    print(f"Matched {len(profile['flags'])} options, {len(profile['env'])} worker settings and input checksums")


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
    last, start = (5, 3) if alg == "ppo" else (15, 10)
    if set(steps) != set(range(1, last + 1)):
        raise ValueError("incomplete execution")
    if alg == "ppo":
        for step, row in steps.items():
            if (row["perf/total_num_tokens"] != 155 or row.get("response_length/mean") != 16
                    or row.get("response_length/max") != 16):
                raise ValueError(f"PPO response budget mismatch at step {step}")
    rows = [steps[i] for i in range(start, start + 3)]
    seconds = sum(r["timing_s/step"] for r in rows)
    return {"timed_steps": list(range(start, start + 3)), "seconds_per_step": seconds / 3,
            "seconds_excluding_save": statistics.mean(r["timing_s/step"] - r["timing_s/save_checkpoint"] for r in rows),
            "tokens_per_second": sum(r["perf/total_num_tokens"] for r in rows) / seconds, "steps": steps}


def check_flat_export(log_text):
    counts = re.findall(r"JITTOR_VERL_FULL_EXPORT tensors=(\d+)\b", log_text)
    if not counts or any(int(n) != 474 for n in counts):
        raise ValueError("Missing CUDA weight export evidence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("algorithm", choices=("ppo", "gdpo"))
    for opt in ("inputs", "model", "out", "check-archive", "report-log", "prepare-inputs"):
        parser.add_argument("--" + opt, type=Path)
    parser.add_argument("--jit-home", type=Path, help="Dedicated trusted benchmark cache for sequential runs of this build only")
    parser.add_argument("--resident-rollout", action="store_true",
                        help="CUDA PPO only: retain HF rollout weights on device during updates")
    parser.add_argument("--poll-50ms", action="store_true",
                        help="PPO only: use the original 50 ms synchronous replay buffer poll interval")
    parser.add_argument("--resident-reference", action="store_true",
                        help="PPO only: keep the forward-only FSDP2 reference on CUDA")
    parser.add_argument("--flat-export", action="store_true",
                        help="CUDA PPO only: stream full weights through Jittor's FSDP2 iterator")
    args = parser.parse_args()
    if args.poll_50ms and (args.algorithm != "ppo" or args.report_log):
        parser.error("--poll-50ms is for PPO launches and archive checks only")
    alg = args.algorithm
    profile = json.loads(Path(__file__).with_name("cuda-profiles.json").read_text())[alg]
    if "JITTOR_VERL_CUDA_FLAT_EXPORT" in profile["env"]:
        raise ValueError("Unexpected default flat export policy")
    if args.flat_export:
        if alg != "ppo" or args.report_log:
            parser.error("--flat-export is for PPO launches and archive checks only")
        profile["env"]["JITTOR_VERL_CUDA_FLAT_EXPORT"] = "1"
    if args.resident_reference:
        if alg != "ppo" or args.report_log:
            parser.error("--resident-reference is for PPO launches and archive checks only")
        if "JITTOR_VERL_FSDP2_RESIDENT_REFERENCE" in profile["env"]:
            raise ValueError("Unexpected default Reference residency")
        profile["env"]["JITTOR_VERL_FSDP2_RESIDENT_REFERENCE"] = "1"
    if args.resident_rollout:
        if alg != "ppo" or args.report_log:
            parser.error("--resident-rollout is for PPO launches and archive checks only")
        flag = "actor_rollout_ref.rollout.free_cache_engine="
        if [s for s in profile["flags"] if s.startswith(flag)] != [flag + "true"]:
            raise ValueError("Unexpected default HF rollout policy")
        profile["flags"][profile["flags"].index(flag + "true")] = flag + "false"
    if args.prepare_inputs and not args.check_archive:
        parser.error("--prepare-inputs requires --check-archive")
    if args.check_archive:
        check_archive(profile, args.check_archive, args.prepare_inputs, poll_50ms=args.poll_50ms)
        return
    if args.report_log:
        print(json.dumps(report(args.report_log, alg)))
        return
    if not (args.inputs and args.model and args.out):
        parser.error("training requires --inputs, --model and --out")
    inputs, model, out = (p.resolve() for p in (args.inputs, args.model, args.out))
    if any(re.search(r"[\s,={}\[\]]", str(p)) for p in (inputs, model, out)):
        parser.error("use paths without Hydra special characters")
    checks = profile["sha256"]
    flags = profile["flags"].copy()
    env_vars = profile["env"].copy()
    for name, sha in checks["model"].items():
        check_file(model / name, sha)
    for k, name in (("data.train_files", "train.parquet"), ("data.val_files", "test.parquet"),
                    ("reward.custom_reward_function.path", "rlla.py")):
        if k in checks:
            check_file(inputs / name, checks[k])
            flags.append(f"{k}={inputs / name}")
    flags += [f"actor_rollout_ref.model.path={model}",
              f"trainer.default_local_dir={out}/checkpoints", f"trainer.rollout_data_dir={out}/rollouts",
              f"hydra.run.dir={out}/hydra"]
    if alg == "ppo":
        flags.append(f"critic.model.path={model}")
    else:
        template = inputs / "chat-template.hydra"
        schedule = inputs / "request-schedule.json"
        check_file(template, checks["template_sha"])
        check_file(schedule, checks["schedule_sha"])
        flags.append("actor_rollout_ref.model.custom_chat_template=" + template.read_bytes().decode())
        env_vars["JITTOR_VERL_REQUEST_SCHEDULE"] = str(schedule)
    from jittor_verl.cuda_evidence import visible_cuda_devices
    devices = visible_cuda_devices()
    if len(devices) != 2 or len({v["GPU_UUID"] for v in devices}) != 2:
        raise RuntimeError("expected two distinct CUDA GPUs")
    out.mkdir(parents=True, exist_ok=False)
    jit = args.jit_home.resolve() if args.jit_home else out / "jit"
    jit.mkdir(parents=True, exist_ok=True)
    for sub in ("home", "evidence", "context"):
        (out / sub).mkdir()
    if args.poll_50ms:
        sampler = out / "evidence" / "source" / "ppo_timed_sampler.py"
        sampler.parent.mkdir()
        sampler.write_bytes(Path(__file__).with_name(sampler.name).read_bytes())
        check_file(sampler, SAMPLER_SHA)
        flags.extend([SAMPLER + "path=" + str(sampler), SAMPLER + "name=TimedSyncSampler"])
    with tempfile.TemporaryDirectory(prefix="jv-perf-") as tmp:
        env_vars.update({k: os.environ[k] for k in TOOLS if k in os.environ})
        env_vars.update(JITTOR_HOME=str(jit), TMPDIR=tmp,
                        DIST_INIT_METHOD=f"file://{tmp}/store.sqlite",
                        JITTOR_VERL_RAY_CUDA_CONTEXT_DIR=str(out / "context"),
                        JITTOR_VERL_EXECUTION_EVIDENCE_DIR=str(out / "evidence"),
                        JITTOR_VERL_RAY_CUDA_STARTUP_MASK=os.environ["CUDA_VISIBLE_DEVICES"],
                        JITTOR_VERL_RAY_CUDA_STARTUP_UUIDS=json.dumps([v["GPU_UUID"] for v in devices]))
        flags.extend(PREFIX + k + "=" + json.dumps(v) for k, v in env_vars.items())
        env = {k: v for k, v in os.environ.items() if not k.startswith(("JITTOR", "JT_", "RAY_", "TORCH_", "PYTHON"))}
        env.update(env_vars)
        env.update(HOME=str(out / "home"), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PIP_NO_INDEX="1")
        cmd = [sys.executable, "-B", "-u", "-m", "jittor_verl.grpo_entry", *flags]
        (out / "launch.json").write_text(json.dumps({"command": cmd}, indent=2))
        with (out / "train.log").open("x") as log:
            subprocess.run(cmd, env=env, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
    result = report(out / "train.log", alg)
    if args.flat_export:
        check_flat_export((out / "train.log").read_text(errors="replace"))
    if args.resident_reference:
        evidence = (out / "train.log").read_text(errors="replace")
        if "JITTOR_VERL_REFERENCE_RESIDENT_OK backend=cuda policy=world1_or2_fsdp2_reference_resident_on_cuda_v2 forward_only=true offload_policy=none" not in evidence:
            raise ValueError("Missing CUDA forward-only Reference placement evidence")
    if args.poll_50ms:
        history = out / "evidence" / "sampler-wait-jittor.jsonl"
        polls = [json.loads(line) for line in history.read_text().splitlines()]
        if ([row["step"] for row in polls] != [1, 2, 3, 4, 5]
                or any(row["interval"] != 0.05 or row["mode"] != "sync"
                       or row["partition"] != "train" or row["requested"] != 2
                       or row["train"] != 2 or row["gen"] != 2 for row in polls)):
            raise ValueError("Unexpected synchronous sampler evidence")
        result["sampler_poll_seconds"] = 0.05
    (out / "timings.json").write_text(json.dumps(result, indent=2))
    print(result["seconds_per_step"])


if __name__ == "__main__":
    main()
