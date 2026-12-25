# Jittor verl

[中文](README.md) · [Documentation](docs/index.en.md)

Integrate a pinned **verl** release with **Jittor + jittor.compat**. After installing and activating the Jittor frontend, retain official Python APIs, training entry points and configuration.

## Versions and status

| Component | Compatible version |
|---|---|
| verl | 0.9.1 |
| Jittor / jittor-compat | 2.0.2 |
| Adapter | 2.0.0.dev1 (development release) |

22 representative configurations are verified (21 CUDA and one CPU pure-data workflow); see [support](docs/support.en.md) and [validation records](docs/validation.en.md).

## Getting started

1. Follow [installation and usage](docs/quickstart.en.md) to install dependencies and activate the Jittor frontend. Core and compat are installed as dependencies.
2. Follow the [pinned official tutorials](docs/upstream-guide.en.md), retaining upstream APIs and usage patterns.
3. Validate the intended functionality using the [testing guide](docs/testing.en.md), then measure GRPO/GAE computations with the [benchmark guide](docs/benchmarks.en.md).

## Documentation

| Task | Guide |
|---|---|
| Install and try the adapter | [Installation and usage](docs/quickstart.en.md) |
| Check a feature or chip | [Feature and hardware support](docs/support.en.md) |
| Run tests and inspect current acceptance | [Testing](docs/testing.en.md) |
| Compare latency and throughput | [Benchmarks](docs/benchmarks.en.md) |
| Maintain this adapter or start another | [Development](docs/development.en.md) |

## Repository layout

```text
jittor_verl/        verl-specific integration
upstream/           Pinned official tests and source checks
tests/              Adapter-owned tests
examples/           Minimal integration examples
support/            Feature scope, current evidence and scenario template
tools/              Test, benchmark and maintenance tools
docs/               User and maintainer documentation
```

Maintain one repository per downstream project. General computation belongs in Jittor; public Torch semantics belong in compat. This repository owns only verl-specific integration. Other adapters can reuse its layout and maintenance approach.

[License](LICENSE.txt) · [Official verl](https://github.com/verl-project/verl)

Completed representative configurations: **22/27** (21 CUDA, one CPU pure-data workflow; CUDA numerical execution not applicable to that data workflow). See the generated [support](docs/support.en.md) and [validation](docs/validation.en.md) records.


## Optional integrations

The published records retain their actual model and historical runtime: LoRA and visual SFT use Qwen3.5-0.8B; PrefixGrouper uses dense Qwen3-0.6B with SDPA/FSDP2. Enable `JITTOR_VERL_AMP_CHECKPOINT=1` for the tested local AMP checkpoint sidecar, `JITTOR_VERL_QWEN35_VLM_INPUTS=1` for opaque visual-input placement, or `JITTOR_VERL_PREFIX_GROUPER_CONSUMER=1` for the source-pinned PrefixGrouper consumer. These integrations are off by default, validate upstream source identities and retain the original training objective. HF async rollout selects the original verl model factory so dense causal models and conditional-generation models retain their complete weight streams.

This release adds on-policy distillation (OPD), OTB and training profiling to the previously published 19 workflows. Their effective commands and runtime/input digests are in `support/results.json`. Use the corresponding archived runtime and observer/case assets; this release does not claim that the default dependency pins alone reproduce every historical runtime.

The GRPO repair validates three Qwen3.5-0.8B FP16 steps and actual parameter updates on two CUDA GPUs; see [GRPO checks](docs/testing.en.md#checking-effective-grpo-updates) for the tested configuration.

OPD uses a two-GPU Qwen3.5-0.8B FP16 student and a separate one-GPU frozen Qwen3.5-2B teacher; OTB ran five dual-GPU steps. Profiling retains the original dual-GPU three-step workflow plus a separate full-model profiler-off/on output and gradient comparison. Its first step changed no parameters; steps two and three updated parameters. This is not credited as three effective training updates.

## Keeping CUDA rollout weights resident

For CUDA `hf_async` training with enough GPU memory, set `actor_rollout_ref.rollout.free_cache_engine=false` to retain rollout weights between updates. Actor weights still synchronize in full each step. Keep the default `true` when device memory is limited. Teacher models and NPU behavior are unchanged.

## Optional paired NPU decoding

Set both `JITTOR_VERL_HF_ASYNC_USE_CACHE=1` and `JITTOR_VERL_NPU_PAIR_DECODE=1` in the Ray job's `runtime_env.env_vars` for a dense Qwen3.5 `hf_async` actor. The server accepts four concurrent calls and pairs two requests of equal prompt length and token limit. An unmatched request runs alone after 150 ms. Sampling and stopping are independent. Batching can change FP16 rounding and sampled output, so the feature defaults to off. Teacher scoring, profiling and non-default sampling retain the original path.

For single requests, set `JITTOR_VERL_HF_ASYNC_USE_CACHE=1` and `JITTOR_VERL_NPU_LAST_LOGIT=1` to project only the last token to the vocabulary. Prompt scoring still computes all positions.
