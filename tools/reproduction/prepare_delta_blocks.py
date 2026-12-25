"""Prepare a separate Qwen3.5 benchmark profile from the reviewed source files."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

# Each source directory must already use the corresponding equal-token settings.
SOURCES = {
    "cuda-ppo": ("b9c126c1ecf68bc8333ebfa452ee42cc68fa1fc3802d0f1fd0d4bcf5e9eb2764",
                 "fbb8ae6bd3226e84777c57b6be76510ca9ebefc7ae6949c5044dad556c4d74e4"),
    "npu-gdpo": ("6ac0da506e3f3fbbc5cb6675c8929a986033ab67d698c211480d071585b861f7",
                 "e56a1d77477db39304e5faf6b54c49cd9062e7ff5619b4e4cebb110d013c520a"),
    "npu-ppo": ("6ac0da506e3f3fbbc5cb6675c8929a986033ab67d698c211480d071585b861f7",
                "bb93a6fd356f9e69699fc6346ab74923bb5990aa3dc90c6c79f96c3d0b592c2c"),
}

CUDA_MODES = ("lazy-blocks", "lazy", "auto-blocks", "auto")


def prepare(case, source, dest, *, cuda_mode=None):
    if cuda_mode is not None and (case != "cuda-ppo" or cuda_mode not in CUDA_MODES):
        raise ValueError("cuda_mode is only available for CUDA PPO")
    device, algorithm = case.split("-")
    script, config = f"reproduce_{device}.py", f"{device}-profiles.json"
    runner, data = (source / script).read_bytes(), (source / config).read_bytes()
    if (sha256(runner).hexdigest(), sha256(data).hexdigest()) != SOURCES[case]:
        raise ValueError("Review the runner and baseline profile before enabling delta blocks")
    sampler = None
    if case == "cuda-ppo":
        sampler = (source / "ppo_timed_sampler.py").read_bytes()
        if sha256(sampler).hexdigest() != "d0ad06d07190214ba829a4e5bccbb83d619e7fd0fb2e367e9f2728257e3ba4c7":
            raise ValueError("Unexpected CUDA PPO timed sampler")
    flag = "JITTOR_VERL_CUDA_DELTA_BLOCKS" if device == "cuda" else "JITTOR_VERL_NPU_DELTA_SERIES"
    profile = json.loads(data)
    env = profile[algorithm]["env"]
    if device == "cuda":
        # The checked-in CUDA PPO profile matches the measured two-GPU run.
        mode = cuda_mode or "lazy-blocks"
        if mode in ("lazy", "auto"):
            del env[flag]
        if mode in ("auto", "auto-blocks"):
            del env["JT_AUTO_FLUSH_OPS"], env["JT_ASYNC_FLUSH_OPS"]
        # Preserve the exact bytes of historical archive profiles.
        encoded = json.dumps(profile, indent=2).encode()
        if mode in ("auto", "auto-blocks"):
            encoded += b"\n"
    else:
        env[flag] = "1"
        encoded = json.dumps(profile, indent=2, ensure_ascii=False).encode()
    dest.mkdir(parents=True, exist_ok=False)
    (dest / config).write_bytes(encoded)
    (dest / script).write_bytes(runner)
    if sampler is not None:
        (dest / "ppo_timed_sampler.py").write_bytes(sampler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=SOURCES)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--cuda-mode", choices=CUDA_MODES,
                        help="CUDA PPO defaults to lazy-blocks. Use auto modes for historical archive checks.")
    args = parser.parse_args()
    prepare(args.case, args.source, args.dest, cuda_mode=args.cuda_mode)
