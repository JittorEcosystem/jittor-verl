# Install and first execution

[中文](quickstart.md) · [README](../README.en.md)

Use the original APIs with pinned `verl==0.9.1`. Python 3.11, an isolated environment and Jittor's host compiler prerequisites are required; install the platform SDK separately for GPU execution. Install dependencies, then deploy the Torch frontend.

```bash
export STATE="${STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/jittor-verl}"
python3.11 -m venv "$STATE/venv"
source "$STATE/venv/bin/activate"
git clone https://github.com/JittorEcosystem/jittor-tensordict.git "$STATE/jittor-tensordict"
git -C "$STATE/jittor-tensordict" checkout 9aac1e305c537fbdf472b02834aedd02e3d70dc3
python -m pip install --no-deps "$STATE/jittor-tensordict"
python -m pip install '.[upstream,test]'
python -m pip check
# Deploy the torch frontend only inside this dedicated Jittor environment.
jittor-torch-shim
jittor-torch-shim --check
python tools/benchmark.py --backend jittor --device cpu --task grpo --output "$STATE/grpo-jittor.json"
```

The first run may trigger compilation. CPU is the default; request `--device cuda` explicitly. Select GPUs through the scheduler or `CUDA_VISIBLE_DEVICES`. State and reports live under `$STATE`. Use a new output filename per run.

`jittor.module_patches` discovers `jittor_verl:register`; upstream APIs and commands remain unchanged. Private source fingerprints fail closed on incompatible builds. Run the PyTorch oracle in another environment without a deployed shim and select `--backend torch`.

Read [support](support.en.md), [official guides](upstream-guide.en.md), and the [testing guide](testing.en.md).

The `upstream` extra includes nested TensorDict integration. The clone above requires access to that repository; offline hosts can receive a wheel built from the same commit. See [reproduction](reproduction.en.md) for full GRPO configuration and the current local core fixes.
