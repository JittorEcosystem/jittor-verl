# Tests and acceptance

[中文](testing.md) · [README](../README.en.md)

Host tests are in `tests/`; official tests are in `upstream/snapshot/`. CI runs host tests and packaging checks. Device acceptance uses separate runtime environments.

```bash
python tools/run_host_tests.py
python tools/upstream_inventory.py
python tools/check_support.py
python tools/run_upstream_tests.py --backend jittor --device cpu --suite algorithms --output "$STATE/official-jittor.json"
# In an independent PyTorch environment:
python tools/run_upstream_tests.py --backend torch --device cpu --suite algorithms --output "$STATE/official-torch.json"
```

`support/upstream-suites.json` defines selected file subsets; repeated `--node` selects exact official files/nodes. The runner uses official conftest and validates test paths, framework identity, devices and fallback. Maintainers configure third-party pytest plugin dependencies and activation explicitly.

Execution records include collected nodes, setup/call/teardown, skips, xfails, errors and versions. Acceptance requires all three phases to pass for every selected node, with device placement and fallback records for each tested node and worker, plus independent PyTorch numerical comparisons.

9 current tests remain skipped because the independent oracle bootstrap is unavailable. Set `JITTOR_VERL_ORACLE_BOOTSTRAP` to a reviewed external bootstrap for acceptance. TensorDict's CUDA rebuild test requires explicit `--runtime`. CPU/CUDA runners are provided but not executed here; ROCm/Ascend remain pending.

The support page aggregates official tests into the **Unit tests** row. Full module paths, per-device status, node mappings and limitations remain in [`scope.json` → `upstream_features` with `group=tests`](../support/scope.json); execution evidence remains in [`results.json` → `runtime_runs`](../support/results.json). Use `--node` to select a module or parameterized node.

Example rows follow task directories: `gdpo_trainer`, `sft/gsm8k`, `sft/multiturn`, `sft/vlm`, and `tuning/lora` are distinct tasks. The `sft`, `tuning` and `ascend_extras` collection folders are split one level deeper; model/backend subdirectories within a task remain variants. Full script identities and evidence remain in `scope.json.upstream_features` with `group=examples`; links pin the upstream commit.

Select a representative script/configuration suitable for the target hardware. Record the script, model/checkpoint revision and size, dtype, device, numerical tolerances and target level (L1–L4), then compare with an independent native PyTorch reference using the same configuration. Acceptance covers the selected configuration; other configurations remain unverified. Container tutorials record data shapes and operation scope, with model checkpoint marked not applicable.

## Ascend NPU adaptation scope

The selected configurations below were exercised on Ascend 910B3 with Qwen3.5-0.8B FP16 and HF Async rollout. The support matrix registers release combinations after their reproduction evidence passes the acceptance checker.

| Configuration | Observed execution |
| --- | --- |
| GRPO | Single and dual NPU. The dual run performed three effective parameter updates per rank and two per rank after checkpoint restoration |
| PPO | Single and dual NPU. The dual Actor and Critic each performed three steps in the baseline and in the resumed run |
| GSPO | Single NPU, three baseline steps and three steps after restoration |
| GDPO | Single NPU, two reward components and five steps spanning restoration from steps 1, 2 and 4 |
| DPPO | Single and dual NPU with FSDP2. Five dual-NPU steps and steps 2–4 after restoration at learning rate `1e-5` |
| Training profiling | Five training steps. Four CANN reports for training and rollout at steps 2 and 4. All 1,292 full-model profiler-on/off numerical comparisons passed |

The Jittor changes are tracked in [device names](https://github.com/Jittor/jittor/pull/18374), [CANN capture](https://github.com/Jittor/jittor/pull/18375), [memory counters](https://github.com/Jittor/jittor/pull/18376), [RNG state](https://github.com/Jittor/jittor/pull/18377), [ACL concat backward](https://github.com/Jittor/jittor/pull/18378) and [mixed Gloo/HCCL groups](https://github.com/Jittor/jittor/pull/18379). The existing [ACL upstream change](https://github.com/Jittor/jittor/pull/18291) covers triangular masks and embedding gradients with repeated indices.

## Fixed training protocol

`tools/run_training_protocol.py` calls `tools/training/` to compare identical weights, seeds 0/7/19, every requested gradient and three optimizer updates.

```bash
# From a clean integration checkout, with Python 3.11 and a C++ toolchain:
python tools/provision_training.py --state-root "$STATE/training" --run
# With independent environments already provisioned:
python tools/run_training_protocol.py --oracle-python "$ORACLE_PY" \
  --candidate-python "$SHIM_PY" --upstream "$UPSTREAM" --wheel "$WHEEL" \
  --device cpu --output "$STATE/evidence"
```

`support/training-protocol.json` pins upstream and core/compat sources. Install both `jittor` and `jittor-compat` from that Git commit; an unproven editable install is rejected. The launcher rejects identical interpreters, existing output directories, missing dependencies and source mismatches, with separate worker caches. CUDA requires an explicitly provisioned toolchain and device; ROCm/Ascend are outside this protocol. The daily CPU workflow runs the complete protocol and retains failure logs externally. Numerical acceptance is pending.

**Version separation:** this component protocol pins VERL `0.10.0.dev` (`e5a627cf…`) for GAE/vanilla PPO loss and k3 distillation only. It does not load the `0.9.1` adapter; do not install the `jittor-verl` distribution in this candidate environment. Ordinary official tests, examples and the adapter continue to use `0.9.1` in `upstream/lock.json`.

Offline collection also reopens the candidate’s installed Jittor and jittor-compat
metadata and RECORD files, checks every recorded payload hash, and matches the
framework commit pinned by the measured integration commit. Retain the candidate
environment alongside the evidence; a missing environment, empty receipt or
changed installation is rejected.

<a id="acceptance-criteria"></a>

## Acceptance criteria

**Unverified** means matching evidence is missing or insufficient. Record the tested configuration and results at the applicable level below.

| Level | Required evidence |
|---|---|
| L1: runs | The real official API completes the selected operation and returns the expected structure. |
| L2: numerical parity | Independent native PyTorch environment; same upstream version, checkpoint, all parameters and buffers, inputs, seed, dtype and device. Compare outputs/logits/loss and every relevant input and parameter gradient, including None/zero/NaN/Inf masks. Declare dtype-specific atol/rtol before execution. |
| L3: training/state parity | Multiple steps: loss, parameters and optimizer-state trajectories; checkpoint save/restore where claimed. |
| L4: performance acceptance | Synchronize execution, use realistic declared sizes, compare speed and peak memory against an independent baseline with a declared acceptance threshold. |

Every applicable level records actual tensor placement and zero fallback for each tested node and worker. CPU, CUDA, ROCm and Ascend results are independent; record the board, dtype and model for each. Inference or non-differentiable features may mark backward not applicable only with a specific reason.

Status meanings: **supported** is bounded by linked evidence; **partial** has explicit limits; **unsupported** requires a known incompatibility; **blocked** records a pending prerequisite or unresolved issue; **not applicable** requires a reason.

Current execution summaries live in [validation records](validation.en.md#execution-results). The [support table](support.en.md) contains task-level status links only.

The support table shows NVIDIA / CUDA, AMD / ROCm and Ascend. CPU remains available for internal regressions and numerical comparisons, with existing CPU evidence retained in validation records; CPU acceptance is not a prerequisite for each example. Validate CUDA directly against independent native PyTorch on the same device, and follow the same rule for ROCm and Ascend. Forward outputs, relevant parameter and input gradients, tolerances, actual device placement and zero fallback remain required.

## Original CLI example records

`kind=official-example` is separate from `official-tests`: it records the unchanged original public entry, fixed upstream source SHA, model/input identities, immutable historical runtime receipt, original return and reviewed raw-proof digests. It never manufactures pytest setup/call/teardown. The existing official-test lifecycle and independent-oracle gate remain unchanged.

Training representatives use functional acceptance: at least three finite effective parameter updates per rank, complete original flow, real CUDA and zero fallback; declared restore is linked to its own historical proof. A retained three-step run and a supplementary SFT validation/save tail are separate executions. Generation retains the independent native PyTorch CUDA full selected-output comparison; pure-data preprocessing retains rows/fields/schema/Parquet comparisons and grants no CUDA numerical support. Historical environments are not presented as one rerun of the latest checkout. Other model/device/script variants remain unverified.


## Checking effective GRPO updates

`tools/reproduction/` provides fixed-input preparation and a two-GPU, three-step check. The model and raw GSM8K files must already be on the compute server; the scripts do not download models. Select the first six questions, two per batch, preserving the original scorer and GRPO formula.

**Validated**: three Qwen3.5-0.8B FP16 GRPO steps on two CUDA GPUs, with three actual parameter updates per rank. Changed parameter groups per step were **157/158/157** and **84/88/86**. All 473 parameter/gradient groups were finite at every step, and the optimizer consumed the actual accumulated/clipped gradient. The run produced 24 fresh responses, 24 finite losses and 6 model checkpoint shards. The original training driver exited 0. Exact versions, inputs and evidence digests are in the [GRPO update validation](../support/grpo-update-validation.json).

Use unmodified official Jittor and compat commit `648e6484ef39eb90f9e5404b34706e0aca9a8818`, plus the recorded Transformers, TensorDict, TransferQueue, Ray and adapter versions. Verify adapter wheel SHA256 values before installing them with `pip install --no-deps`, explicitly retaining the shared Jittor/compat version above rather than their older dependency pins. A plain `pip install .` installs this package and its direct dependencies, not the entire training stack.

```bash
python tools/reproduction/prepare_gsm8k.py --raw-dir /path/to/gsm8k --output /tmp/grpo-data --rows 6
python tools/reproduction/run_grpo.py \
  --model /path/to/Qwen3.5-0.8B \
  --train /tmp/grpo-data/train.parquet --validation /tmp/grpo-data/test.parquet \
  --output /tmp/grpo-run --gpus 0,1 \
  --responses-per-prompt 4 --max-response-length 512 \
  --rollout-use-cache 1 --fp32-master-adamw 1 --fsdp-global-clip 1 \
  --vector-fp16-logprobs 1 --gradient-checkpointing 0 --component-preflight inherit
```

Model parameters and gradients remain FP16. FP32 master parameters and AdamW state reside on CPU; bounded CUDA FP32 chunks perform updates. Checks require finite advantages on valid responses, complete windows and three actual parameter changes per rank. Zero-advantage batches are allowed and nonzero counts remain visible. Missing ranks, empty masks, nonfinite values and incomplete evidence fail.

The original outer CLI exited 1; its old positive-advantage predicate is preserved, while the current predicate now allows zero-advantage batches. Training validation comes from an independent review of the actual run without rewriting historical exit codes. Observed generation/optimizer counters were 0; **whole-flow lifecycle zero-fallback auditing remains incomplete** and is still reported separately. This run added neither fresh resume nor full-model PyTorch comparison and does not change other tasks' historical states.
