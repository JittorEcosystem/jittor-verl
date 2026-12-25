# Common-task benchmarks

[中文](benchmarks.md) · [README](../README.en.md)

Tasks cover GRPO grouped advantage and GAE advantage/return computation. See `python tools/benchmark.py --help` for task names. They measure these operations through official APIs.

```bash
python tools/benchmark.py --backend jittor --device cpu --task grpo --batch 32 --width 128 --warmup 5 --iterations 20 --output "$STATE/grpo-candidate.json"
# In the separate PyTorch oracle environment, with matching parameters:
python tools/benchmark.py --backend torch --device cpu --task grpo --batch 32 --width 128 --warmup 5 --iterations 20 --output "$STATE/grpo-oracle.json"
```

Reports include verified backend identity, real device probe, synchronization each iteration, warmup, seed, input shape, pinned version and raw timings. GRPO uses four responses per prompt and requires batch divisibility by four. Throughput means input rows/s. Timing covers the operation through completion synchronization. Output placement is checked each iteration. CUDA rejects ROCm ambiguity. Reports use new external files and include execution status.

Match shapes, threads/hardware, versions and iteration counts, establish numerical agreement first, then compare medians and raw samples. Device benchmark results are pending.

Use the [fixed training protocol](testing.en.md) for complete gradients and three-step numerical acceptance.

## Full-step PPO and GDPO measurements

Use Python 3.11 with matching Jittor, jittor-compat, jittor-verl and training dependencies. Allocate two GPUs for CUDA. For Ascend, load CANN and set `ASCEND_RT_VISIBLE_DEVICES` to the allocated idle devices before each run. PPO uses two NPUs and GDPO uses one.

### Training environment check

In a fresh Jittor environment install the matching core, compatibility layer and this package. Deploy the Torch shim and install the training dependencies including verl 0.9.1, transformers 5.9.0, tensordict 0.10.0, transferqueue 0.1.9 and ray 2.58.0. Add the two adapters below. Use `--no-deps` only for this step to preserve the core pin. Run the native PyTorch control in a separate environment.

```bash
python -m pip install --no-deps \
  "jittor-transformers @ https://codeload.github.com/JittorEcosystem/jittor-transformers/tar.gz/18c0597d133fe030d377396df78ebf90de0979e3" \
  "jittor-tensordict @ https://codeload.github.com/JittorEcosystem/jittor-tensordict/tar.gz/f293d92581ac938ce06c95a71680933e50f01cc3"
python -m pip check
jittor-torch-shim --check
python -IB tools/reproduction/check_training_env.py
```

The check verifies versions, registered hooks and Python files in the two external adapters. Verify training and parameter updates separately on hardware. Select the following commands for matched-length, full-step comparisons.

| Device | PPO | GDPO |
|---|---|---|
| CUDA | Both runs below with `--flat-export` | The `prepare_gdpo128.py` example below |
| Ascend | Final example with `--pwrite --both-backoff`, omit `--scaled-ppo` at runtime | Final example with `--private-states --pwrite --fixed-256` |

For the measured Ascend profiles, apply the block recurrence step below to both directories before launching. CUDA PPO already enables it in the benchmark profile.

### Inputs and base profiles

Point `QWEN35` to Qwen3.5-0.8B and `QWEN25` to Qwen2.5-0.5B-Instruct. Each input directory needs its own `train.parquet` and `test.parquet`. GDPO also requires `rlla.py`. CUDA GDPO additionally needs `chat-template.hydra` and `request-schedule.json`. The runners verify file digests against the adjacent profiles. Supply the weights and data separately. Where the original files are available, use the same algorithm and switches with `--check-archive RUN/launch.json --prepare-inputs NEW_DIR` to recreate the input links.

Run CUDA PPO twice on the same pair of GPUs. The first run populates a dedicated compilation cache. The second run reuses it and measures steps 3–5. For the control, omit `--flat-export` and use fresh output directories. Sampled responses can differ even when their lengths match.

Repeat CUDA GDPO on the same two GPUs using a separate cache. Compare steps 10–12 of the second run. Report actual generated tokens alongside step times when the two runs stop at different lengths.

On an allocated NPU with CANN loaded, run `python tools/reproduction/npu_flops_probe.py` to check that verl recognizes the device. The probe reports theoretical capacity. Use training timings for measured throughput.

Ascend PPO uses FP16 with initial Actor and Critic loss scales of 0.03125. It saves both scales and writes sparse protocol 5 checkpoints. Omit `--scaled-ppo` to check an earlier unscaled PPO archive.

```bash
python tools/reproduction/reproduce_cuda.py ppo --resident-rollout --poll-50ms --resident-reference --flat-export --jit-home "$STATE/ppo_cuda_jit" --inputs "$PPO_CUDA_INPUTS" --model "$QWEN35" --out "$STATE/ppo_cuda_warmup"
python tools/reproduction/reproduce_cuda.py ppo --resident-rollout --poll-50ms --resident-reference --flat-export --jit-home "$STATE/ppo_cuda_jit" --inputs "$PPO_CUDA_INPUTS" --model "$QWEN35" --out "$STATE/ppo_cuda"
python tools/reproduction/reproduce_cuda.py gdpo --jit-home "$STATE/gdpo_cuda_jit" --inputs "$GDPO_CUDA_INPUTS" --model "$QWEN25" --out "$STATE/gdpo_cuda_warmup"
python tools/reproduction/reproduce_cuda.py gdpo --jit-home "$STATE/gdpo_cuda_jit" --inputs "$GDPO_CUDA_INPUTS" --model "$QWEN25" --out "$STATE/gdpo_cuda"
python tools/reproduction/reproduce_npu.py ppo --scaled-ppo --inputs "$PPO_NPU_INPUTS" --model "$QWEN35" --out "$STATE/ppo_npu"
python tools/reproduction/reproduce_npu.py gdpo --inputs "$GDPO_NPU_INPUTS" --model "$QWEN35" --out "$STATE/gdpo_npu"
```

Set `STATE` outside the repository and choose a new output path per run. To reuse a compilation cache for the same configuration, pass a dedicated directory with `--jit-home`. CUDA GDPO runs 15 steps and measures steps 10–12. The other profiles run five steps and measure steps 3–5. See `timings.json` for mean step time with and without checkpoint saving and throughput across all tokens. Check generated lengths, parameter updates and fallback evidence before comparing runs.

### Fixed-length CUDA GDPO comparison

Use this optional profile to compare generation at the same length. It limits each response to 128 tokens and ignores EOS. The default profile keeps natural stopping. The tool checks both the runner and the measured profile before writing to a fresh directory. For native PyTorch, set `data.max_response_length=128` and `actor_rollout_ref.rollout.ignore_eos=true` on the same two GPUs. Compare steps 10–12 of the second Jittor run. Check for eight responses and 1,024 generated tokens per step, and inspect the gradient and checkpoint changes separately.

```bash
python tools/reproduction/prepare_gdpo128.py . "$STATE/gdpo128"
python "$STATE/gdpo128/reproduce_cuda.py" gdpo --jit-home "$STATE/gdpo128_jit" --inputs "$GDPO_CUDA_INPUTS" --model "$QWEN25" --out "$STATE/gdpo128_warmup"
python "$STATE/gdpo128/reproduce_cuda.py" gdpo --jit-home "$STATE/gdpo128_jit" --inputs "$GDPO_CUDA_INPUTS" --model "$QWEN25" --out "$STATE/gdpo128_measured"
```

### Same-device Ascend GDPO comparison

Keep the data seed at 42 and the per-device micro-batch at 1. The commands below set the rollout seed to 43 in a new directory. Run native PyTorch separately on the same card with `data.seed=42` and `actor_rollout_ref.rollout.seed=43`. Run five steps per framework and compare steps 3–5. Record generated tokens, tokens per second and changes between adjacent checkpoints. Equal seeds can still produce different response lengths.

For request-private caches, add `--private-states` to the first command below. Use paired Qwen3.5 decoding on one NPU with a separate cache per inference batch. Choose fresh directories and verify one `JITTOR_VERL_NPU_PRIVATE_STATES` message per batch.

```bash
python tools/reproduction/prepare_ascend43.py . "$STATE/ascend43"
python "$STATE/ascend43/reproduce_npu.py" gdpo --inputs "$GDPO_NPU_INPUTS" --model "$QWEN35" --out "$STATE/gdpo_ascend43" --jit-home "$STATE/gdpo_npu_jit"
```

### Fixed-length dual-device Ascend PPO timing

Use two devices and generate two responses of 16 tokens per step. Keep the EOS metadata and disable early stopping. Match the prompts, physical devices and initial scale of 0.03125. Warm up for two steps and compare steps 3–5. Check for finite actor and critic gradients and actual parameter changes in successive checkpoints on both ranks. Report any use of FP32 gradient norm accumulation in the PyTorch NPU control. Keep natural termination for training validation.

On distributed filesystems, add `--pwrite` to the first command below to write protocol 5 checkpoint ranges directly. Keep `--scaled-ppo` in the second command, choose fresh output directories and report save time separately.

```bash
python tools/reproduction/prepare_ascend16.py . "$STATE/ascend16"
python "$STATE/ascend16/reproduce_npu.py" ppo --scaled-ppo --inputs "$PPO_NPU_INPUTS" --model "$QWEN35" --out "$STATE/ppo_ascend16" --jit-home "$STATE/ppo_npu_jit"
```

### Optional Ascend profiles

After nonfinite gradients, start a fresh two-device PPO run with `--both-backoff` to set both initial scales to 0.015625. To isolate the critic, use `--critic-backoff` to retain the actor scale of 0.03125. Omit `--scaled-ppo` because the generated profile includes scaling and checkpoint options. Check both shards' optimizer counters at every step. Match scales in the control or report separately.

For single-device GDPO, generate four responses of 256 tokens per step. In the PyTorch control, set both `data.max_response_length` and `actor_rollout_ref.rollout.response_length` to 256 and set `actor_rollout_ref.rollout.ignore_eos=true`. Report actual updates per framework. Omit `--fixed-256` to retain the I/O settings with natural termination.

```bash
python tools/reproduction/prepare_ascend16.py . "$STATE/ppo_backoff" --pwrite --both-backoff
python "$STATE/ppo_backoff/reproduce_npu.py" ppo --inputs "$PPO_NPU_INPUTS" --model "$QWEN35" --out "$STATE/ppo_backoff_run" --jit-home "$STATE/ppo_npu_jit"
python tools/reproduction/prepare_ascend43.py . "$STATE/gdpo256" --private-states --pwrite --fixed-256
python "$STATE/gdpo256/reproduce_npu.py" gdpo --inputs "$GDPO_NPU_INPUTS" --model "$QWEN35" --out "$STATE/gdpo256_run" --jit-home "$STATE/gdpo_npu_jit"
```

### Qwen3.5 block recurrence

The dual-GPU CUDA PPO runner uses deferred submission and block recurrence by default. This changes only the benchmark profile. Other training entry points keep their existing settings. For Ascend, prepare the two equal-length profiles above and then generate these directories.

```bash
python tools/reproduction/prepare_delta_blocks.py npu-ppo "$STATE/ppo_backoff" "$STATE/npu_ppo_blocks"
python tools/reproduction/prepare_delta_blocks.py npu-gdpo "$STATE/gdpo256" "$STATE/npu_gdpo_blocks"
```

Use the generated `reproduce_npu.py` files for both training and archive checks. Keep the training options unchanged, use fresh output and cache directories, warm up each profile once and time steps 3–5 of the next run. Check `JITTOR_VERL_CUDA_DELTA_BLOCKS block ready` or `JITTOR_VERL_NPU_DELTA_SERIES block ready` for 64-token chunks, parameter updates on each rank and fallback counts.

### Dual-GPU CUDA PPO comparison

The default `lazy-blocks` profile sets `JT_AUTO_FLUSH_OPS` and `JT_ASYNC_FLUSH_OPS` to 0 on PPO workers. For a comparison without blocks, prepare a separate directory.

```bash
python tools/reproduction/prepare_delta_blocks.py cuda-ppo tools/reproduction "$STATE/ppo_lazy" --cuda-mode lazy
```

Use the generated runner for blocks off and the repository runner for blocks on. Keep `--resident-rollout --poll-50ms --resident-reference --flat-export` on both. Use one dedicated JIT cache per comparison and a fresh output directory for each run. Warm up once with blocks off and once with blocks on, then run off, on, on, off. Compare steps 3–5 including saving and synchronization after checking Actor and Critic updates for both ranks.

For old archives, use the same preparation command with a fresh directory and `--cuda-mode auto` (blocks off) or `--cuda-mode auto-blocks` (blocks on). Automatic submission stalled near gradient unscaling during warmup on two nodes. Use those profiles for historical comparisons only.
