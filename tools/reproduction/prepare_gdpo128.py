"""Create the isolated 128-token GDPO profile used by the paired CUDA test.

Run with Python 3.10+ and pass a reviewed jittor-verl checkout and a new
output directory. This does not launch a GPU job or change the checkout.
The native Torch baseline must also use 128 tokens and ignore EOS.
"""
import argparse
import hashlib
import json
from pathlib import Path

RUNNER = "b9c126c1ecf68bc8333ebfa452ee42cc68fa1fc3802d0f1fd0d4bcf5e9eb2764"
PROFILE = "6f8c97dc071b91fe1adec355ad16a2c7e46c1459b62e09fba4397c4d11eb6503"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    src = args.repo / "tools" / "reproduction"
    runner = (src / "reproduce_cuda.py").read_bytes()
    if hashlib.sha256(runner).hexdigest() != RUNNER:
        raise SystemExit("The reviewed CUDA entry point changed")
    profile = json.loads((src / "cuda-profiles.json").read_bytes())["gdpo"]
    flags = profile["flags"]
    flags[flags.index("data.max_response_length=512")] = "data.max_response_length=128"
    flags.append("actor_rollout_ref.rollout.ignore_eos=true")
    encoded = json.dumps({"gdpo": profile}, indent=2).encode()
    if hashlib.sha256(encoded).hexdigest() != PROFILE:
        raise SystemExit("The configuration differs from the paired run")
    args.dst.mkdir(parents=True)
    (args.dst / "reproduce_cuda.py").write_bytes(runner)
    (args.dst / "cuda-profiles.json").write_bytes(encoded)
    print("Matched both measured files.")


if __name__ == "__main__":
    main()
