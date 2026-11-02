# Jittor verl

[中文](README.md) · [Documentation](docs/index.en.md)

Integrate a pinned **verl** release with **Jittor + jittor.compat**. After installing and activating the Jittor frontend, retain official Python APIs, training entry points and configuration.

## Versions and status

| Component | Compatible version |
|---|---|
| verl | 0.9.1 |
| Jittor / jittor-compat | 2.0.2 |
| Adapter | 2.0.0.dev1 (development release) |

Current validation covers **host contracts** for the adapter and maintenance tools, including source checks, registration and controlled fixture behavior. Jittor numerical execution, CPU/CUDA/ROCm/Ascend hardware acceptance, and complete training and performance require separate validation. Skipped checks are not passes. See [feature and hardware support](docs/support.en.md).

## Getting started

1. Follow [installation and usage](docs/quickstart.en.md) to install dependencies and activate the Jittor frontend. Core and compat arrive through dependencies without manual patches.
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

Maintain one repository per downstream project. General computation belongs in Jittor; public Torch semantics belong in compat. This repository owns only verl-specific integration. Other adapters can reuse its layout and maintenance approach, but must earn their own support claims through testing.

[License](LICENSE.txt) · [Official verl](https://github.com/verl-project/verl)
