# GRPO functional reproduction

[中文](reproduction.md) · [Acceptance criteria](testing.en.md)

`tools/reproduction/` provides fixed input preparation, an optimizer observer and a launcher for new runs. Each run uses a new external output directory, retaining failed logs and proofs. New evidence neither replaces missing historical archives nor automatically promotes support states.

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

The default `0a23c241…` dependency lacks the core/compat fixes found during reproduction. The local fix series through `8dd304047b6bd6603b0320d4d249c4f596cecbaf` covers namespace serialization, Torch shape metadata, internal repeat/one_hot shape normalization, jagged-axis inference, offsets placement, nested sum/device padding where scalar dtype/device selection integer device argument parsing and jagged narrow views/gradients. These commits are unpushed: retain their source bundle or matching wheels rather than assuming remote availability. Install both matching wheels after dependencies, then deploy the shim:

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
