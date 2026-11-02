# Install and first execution

[中文](quickstart.md) · [README](../README.en.md)

Use the original APIs with pinned `verl==0.9.1`. Python 3.11, an isolated environment and Jittor's host compiler prerequisites are required; install the platform SDK separately for GPU execution. Install dependencies before deploying the Torch frontend so dependency installation cannot overwrite the shim.

```bash
export STATE="${STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/jittor-verl}"
python3.11 -m venv "$STATE/venv"
source "$STATE/venv/bin/activate"
python -m pip install '.[upstream,test]'
python -m pip check
# Deploy the torch frontend only inside this dedicated Jittor environment.
jittor-torch-shim
jittor-torch-shim --check
python tools/benchmark.py --backend jittor --device cpu --task grpo --output "$STATE/grpo-jittor.json"
```

The last command attempts real execution, which is not yet accepted on any device and may compile on first use. CPU is the default; request `--device cuda` explicitly. The scheduler or `CUDA_VISIBLE_DEVICES` selects GPUs; no device ordinal is hardcoded. State and reports live outside the repository under `$STATE`; a separate `JITTOR_HOME` override is unnecessary. Use a new output filename per run.

`jittor.module_patches` discovers `jittor_verl:register`; upstream APIs and commands remain unchanged. Private source fingerprints fail closed on incompatible builds. Run the PyTorch oracle in another environment without a deployed shim and select `--backend torch`.

Read [support](support.en.md), [official guides](upstream-guide.en.md), and [validation](testing.en.md) before treating a local run as acceptance.
