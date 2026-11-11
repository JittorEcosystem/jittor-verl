# GRPO functional reproduction

[中文](reproduction.md) · [Acceptance criteria](testing.en.md)

`tools/reproduction/` provides fixed input preparation, an optimizer observer and a launcher for new runs. Each run uses a new external output directory, retaining failed logs and proofs. New evidence neither replaces missing historical archives nor automatically promotes support states.

<a id="run-027"></a>

## Review of run-027

**Functional training acceptance failed.** The criterion requires at least three effective parameter updates per rank. The original verl 0.9.1 CLI completed three steps on two RTX 4090s. Each rank called AdamW three times. The observer compared all 473 parameter tensors before and after each call and counted zero changes. [Acceptance criteria](testing.en.md#acceptance-criteria) · [Machine-readable results](../support/results.json) under `maintenance_validation.grpo_final_reproduction`

| Check | Measurement | Archive contents |
|---|---|---|
| Driver and parameters | Driver exit 0. Both ranks recorded 0/3 effective updates | `evidence/run-027/proof.json` and that run’s `updates/` |
| Training signal | All 12 responses scored zero and all within-group advantages were zero. All 12 microbatch losses were finite. Both ranks still had small nonzero gradients | `evidence/run-027/rollouts/` and the same run’s `execution/` and `updates/` |
| Save and restore | Each rank's serialized model shard had the same SHA256 at steps 1, 2 and 3. A fresh process restored model, optimizer, RNG and scheduler state on both ranks at step 3 | `evidence/checkpoint-manifest-027.json` and `evidence/restore-027/checked-restore.json` |
| Timing | Generation took 188.432 of 269.002 seconds (70.0%) across three instrumented steps. A controlled speedup comparison remains open | `evidence/timings-027.json` |

**Interpreting zero updates.** The run used the first two GSM8K rows per split and a 128-token response limit. Equal scores within each prompt group gave GRPO zero reward differences. A separate native PyTorch control replayed rank 0's first-step microbatches from an earlier run. After recomputing old and reference scores from the same weights, all 473 parameter gradients were zero. One actual FP16 AdamW call with the same hyperparameters changed zero of 1,705,971,840 parameter bytes. The control covers one step. The table points to the observations for run-027 itself. Full-model multi-step numerical parity and whole-flow fallback coverage remain open.

**Commits under review.** Run-027 used adapter commit `72d4cee` on baseline `ee8919f`. This branch adds the subsequent evidence and documentation. The matching framework commit is `378fe4722` in the archive's `core.bundle`. Compare it with `0a23c241`. This repository contains fixes for CLI import order, nested TensorDict transport through TransferQueue and training observation. Framework changes address mixed-precision overflow, RoPE buffer initialization, sharded gradient clipping and graph replay that ordered collectives differently across ranks. A subsequent main commit, `a810570`, changed rollout model loading. The measurements refer to the tested commits above.

The original proof archive and input manifest for historical job159415 were unavailable in the locations checked. That claim still awaits independent verification. Reviewers with access to the team SSH alias `q27` can retrieve and verify the separate archive.

```bash
scp q27:~/mzh/jittor-verl-reproduction/handoff/grpo-audit-kit.tar.gz .
echo '2ec5b640ce4b94c6607c7b762b9609e4675587ee7d44b11b4b5b1484f42af2c5  grpo-audit-kit.tar.gz' | shasum -a 256 -c -
tar -xzf grpo-audit-kit.tar.gz
(cd grpo-audit-kit && shasum -a 256 -c SHA256SUMS)
```

## Pinned sources and environment

| Component | Source |
|---|---|
| verl | 0.9.1, `1876b06d0a3e4e71e06230be10af14492ca8a75b` |
| TensorDict adapter | `JittorEcosystem/jittor-tensordict@9aac1e305c537fbdf472b02834aedd02e3d70dc3` |
| TransferQueue | `Ascend/TransferQueue@690b01afb59d3e1a28516e66152a4577dbd66102` |
| Model | `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17` |
| Data | `openai/gsm8k@740312add88f781978c0658806c59bc2815b9866`, main split |

Use a dedicated Python 3.11 environment, separate from the 0.10.0.dev component protocol. This configuration uses Transformers 5.10.4, PEFT 0.19.0, Ray 2.60.0, Datasets 5.2.0 and TensorDict 0.10.0. Build `$TD_ADAPTER_WHEEL` from an authorized checkout of the pinned TensorDict adapter first; without it, independent nested tensors take TensorDict's dense conversion path.

```bash
python -m pip install --no-deps "$TD_ADAPTER_WHEEL"
python -m pip install '.[upstream,test]'
python -m pip install 'peft==0.19.0' 'transformers==5.10.4' 'ray==2.60.0' 'datasets==5.2.0' 'tensordict==0.10.0' cachetools fastapi uvicorn mathruler qwen-vl-utils nvtx
python -m pip install 'git+https://github.com/Ascend/TransferQueue.git@690b01afb59d3e1a28516e66152a4577dbd66102'
```

The two-GPU replay uses local Jittor commit `378fe4722cb33ecc880c2694ac425cdf247962c1` on top of `0a23c241…`. The archive includes the source bundle and both matching wheels. The fixes cover nested tensors, pretrained model buffers, mixed precision, sharded gradient clipping and graph replay around collective operations. Install the two wheels after provisioning dependencies, then deploy the shim.

```bash
python -m pip install --no-deps "$JITTOR_WHEEL" "$COMPAT_WHEEL"
jittor-torch-shim
```

The CUDA toolchain must locate NCCL; set `JT_BUILD_NCCL_INCLUDE_PATH` and `JT_BUILD_NCCL_LIB_PATH` when needed. `JT_BUILD_CONV_OPT=1` selects Jittor's own convolution implementation without making a speed claim. The two-GPU launcher enables dynamic NCCL initialization with a separate rendezvous directory; do not reuse the single-process probe's NCCL-disabled settings.

## Inputs and execution

Store the pinned model in `$MODEL`. Download `main/train-00000-of-00001.parquet` and `main/test-00000-of-00001.parquet` from pinned GSM8K and save them as `$RAW/train.parquet` and `$RAW/test.parquet`. Preparation verifies raw SHA256 values, runs the unchanged official preprocessing script, selects the first two rows per split and records an input manifest.

```bash
python tools/reproduction/prepare_gsm8k.py --raw-dir "$RAW" --output "$STATE/inputs"
python tools/reproduction/run_grpo.py --model "$MODEL" \
  --train "$STATE/inputs/train.parquet" --validation "$STATE/inputs/test.parquet" \
  --gpus 0,1 --output "$STATE/grpo-run"
```

`--dry-run` writes only a launch plan, still requiring a new output directory. Real execution retains the recorded two-GPU, FP16, three-step GRPO configuration. The launcher explicitly enables the CUDA resident reference, HF async rollout, public jagged-position construction and pinned TransferQueue nested-leaf and verl asynchronous-output dispatch. The official `verl.plugins` hook handles verl-before-torch imports without starting Jittor in native PyTorch processes.

## Evidence limits

`launch.json` verifies the installed official entry hash and records commands, environment, model/input hashes, adapter source hashes including untracked files, differences against HEAD and package provenance. `execution/` preserves generation counters, logits storage evidence and hashes of loaded source files in participating processes. `ObservedAdamW` delegates directly to original AdamW while recording finite gradients/parameters, actual parameter changes, parameter and gradient CUDA pointers and fallback counters per rank. Ray uses a separate short temporary directory to respect UNIX socket limits.

Training diagnostics save model inputs and advantages for each microbatch in `batch-*.npz`. Records include the loss before backward and gradients before unscaling, after unscaling and after clipping. Rollout records include the effective sampling seed and prompt and response tokens for replay.

When the optimizer returns with unchanged parameters, the observer counts the call, preserves the effective-update count and allows training to continue.

`proof.json` records the driver return code and effective updates per rank. A successful launcher exit means `bounded_training_passed`, not complete functional acceptance. The functional check requires successful driver completion, at least three effective updates per rank, twelve generation records, real CUDA parameter/gradient storage and zero observed generation/optimizer-worker counters. These observations do not cover every Ray process throughout its lifetime: `whole_flow_zero_fallback_verified` stays false, so this check does not establish the complete acceptance standard. This does not establish convergence, full-model numerical parity, restoration or performance acceptance; those require separate evidence. Results with patched wheels must not be attributed to the original pinned dependency.

See [support records](../support/README.en.md) for historical archive integrity checks. Missing originals cannot establish independent verification of historical results.

The [maintenance validation records](../support/results.json) list effective updates, failure locations and archive hashes for individual runs.
