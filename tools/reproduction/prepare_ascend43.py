"""Recreate the measured Ascend GDPO profile in an isolated directory.

Default mode changes only the rollout seed. Keep the default data order and micro-batch.
"""
import argparse
import hashlib
import json
from pathlib import Path

RUNNER = "6ac0da506e3f3fbbc5cb6675c8929a986033ab67d698c211480d071585b861f7"
PROFILE = "0d79ab762c02a3e36d2f174ca2dc67da51beec980b212f1ed188592d31411bc4"


def prepare(repo, out, *, private_states=False, pwrite=False, fixed_256=False):
    source = repo / "tools" / "reproduction"
    runner = (source / "reproduce_npu.py").read_bytes()
    if hashlib.sha256(runner).hexdigest() != RUNNER:
        raise ValueError("The reviewed Ascend entry point changed")
    profile = json.loads((source / "npu-profiles.json").read_bytes())
    flags = profile["gdpo"]["flags"]
    key = "actor_rollout_ref.rollout.seed="
    if [arg for arg in flags if arg.startswith(key)] != [key + "42"]:
        raise ValueError("Unexpected GDPO rollout seed")
    flags[flags.index(key + "42")] = key + "43"
    data = json.dumps(profile, indent=2, ensure_ascii=False).encode()
    if hashlib.sha256(data).hexdigest() != PROFILE:
        raise ValueError("The profile differs from the measured configuration")
    if private_states:
        profile["gdpo"]["env"]["JITTOR_VERL_NPU_PRIVATE_STATES"] = "1"
        data = json.dumps(profile, indent=2).encode()
        if hashlib.sha256(data).hexdigest() != "4daad6eb056b6385b3b21815eb0e9cf563ed79440ad96edab86a743e05ad6efd":
            raise ValueError("Optimized profile differs from the device trial")
    if pwrite:
        if not private_states:
            raise ValueError("The GDPO I/O profile requires --private-states")
        profile["gdpo"]["env"].update(JITTOR_VERL_CHECKPOINT_PROTOCOL5="1",
                                      JITTOR_VERL_SPARSE_CHECKPOINT="1",
                                      JITTOR_VERL_CHECKPOINT_IO="pwrite")
        data = json.dumps(profile, indent=2, ensure_ascii=False).encode()
        if hashlib.sha256(data).hexdigest() != "2b5af70ab0878be5f632908d3265453507a383ebb064fdb8c5c47111eea9c0fb":
            raise ValueError("Unexpected GDPO I/O profile")
    if fixed_256:
        if not pwrite:
            raise ValueError("The fixed GDPO profile requires --private-states and --pwrite")
        for name in ("data.max_response_length", "actor_rollout_ref.rollout.response_length"):
            flags[flags.index(name + "=512")] = name + "=256"
        flags.append("actor_rollout_ref.rollout.ignore_eos=true")
        data = json.dumps(profile, indent=2, ensure_ascii=False).encode()
        if hashlib.sha256(data).hexdigest() != "e56a1d77477db39304e5faf6b54c49cd9062e7ff5619b4e4cebb110d013c520a":
            raise ValueError("Unexpected fixed GDPO profile")
    out.mkdir(parents=True, exist_ok=False)
    (out / "npu-profiles.json").write_bytes(data)
    (out / "reproduce_npu.py").write_bytes(runner)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--private-states", action="store_true", help="Enable private states for paired Qwen3.5 NPU decode")
    parser.add_argument("--pwrite", action="store_true", help="Use the protocol 5 GDPO I/O profile")
    parser.add_argument("--fixed-256", action="store_true", help="Time 256 tokens per response with early EOS disabled")
    args = parser.parse_args()
    prepare(args.repo, args.out, private_states=args.private_states,
            pwrite=args.pwrite, fixed_256=args.fixed_256)
