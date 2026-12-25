"""Generate the isolated 16-token PPO profile for a paired Ascend trial.

This is a timing experiment. Keep natural response generation for acceptance.
Use the same model, prompt files, actor/critic initial loss scale, and two
physical devices in each framework. Validate every generated response length.
"""
import argparse
import hashlib
import json
from pathlib import Path


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Review changed source {path.name}")
    return data


def prepare(repo, out, *, pwrite=False, critic_backoff=False, both_backoff=False):
    base = repo / "tools" / "reproduction"
    runner = checked(base / "reproduce_npu.py",
                     "6ac0da506e3f3fbbc5cb6675c8929a986033ab67d698c211480d071585b861f7")
    config = json.loads(checked(base / "npu-profiles.json",
                        "90b6774f861cba0366099550064b19b6a47d9d4aad0b2a0b02e021ec2f7ba8e7"))
    flags = config["ppo"]["flags"]
    flags[flags.index("data.max_response_length=128")] = "data.max_response_length=16"
    flags.append("actor_rollout_ref.rollout.ignore_eos=true")
    data = json.dumps(config, indent=2).encode()
    if hashlib.sha256(data).hexdigest() != "95678de9f917316a5a48fe67b511df41f1ba8a97b9496112607b4fe95afd4325":
        raise ValueError("Profile differs from the staged comparison.")
    if pwrite:
        config["ppo"]["env"]["JITTOR_VERL_CHECKPOINT_IO"] = "pwrite"
        data = json.dumps(config, indent=2).encode()
        if hashlib.sha256(data).hexdigest() != "a407a1969edb887470cc6c633696e3754e3b708649da491ea10390be61fffa25":
            raise ValueError("Optimized profile differs from the device trial")
    if critic_backoff and both_backoff:
        raise ValueError("Select only one backoff profile")
    if critic_backoff or both_backoff:
        if not pwrite:
            raise ValueError("The dual-rank backoff profile requires --pwrite")
        env = config["ppo"]["env"]
        if env.pop("JITTOR_VERL_UNSCALED_FP16") != "1":
            raise ValueError("Expected the unscaled base profile")
        env.update(JITTOR_VERL_GRPO_INITIAL_SCALE="0.015625" if both_backoff else "0.03125",
                   JITTOR_VERL_CRITIC_INITIAL_SCALE="0.015625",
                   JITTOR_VERL_AMP_CHECKPOINT="1",
                   JITTOR_VERL_CHECKPOINT_PROTOCOL5="1",
                   JITTOR_VERL_SPARSE_CHECKPOINT="1")
        data = json.dumps(config, indent=2).encode()
        expected = ("bb93a6fd356f9e69699fc6346ab74923bb5990aa3dc90c6c79f96c3d0b592c2c"
                    if both_backoff else
                    "7d8672cfd7918cce52467844b1f2a34f676f5eb260ce4b6bf1180d36d93c1fe8")
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Unexpected reduced PPO scale profile")
    out.mkdir(parents=True, exist_ok=False)
    (out / "npu-profiles.json").write_bytes(data)
    (out / "reproduce_npu.py").write_bytes(runner)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("repo", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--pwrite", action="store_true", help="Use the pwrite checkpoint writer with --scaled-ppo")
    scales = ap.add_mutually_exclusive_group()
    scales.add_argument("--critic-backoff", action="store_true",
                        help="Halve the Critic scale with --pwrite. Omit --scaled-ppo.")
    scales.add_argument("--both-backoff", action="store_true",
                        help="Set both scales to 0.015625 with --pwrite. Omit --scaled-ppo.")
    args = ap.parse_args()
    prepare(args.repo, args.out, pwrite=args.pwrite, critic_backoff=args.critic_backoff,
            both_backoff=args.both_backoff)
