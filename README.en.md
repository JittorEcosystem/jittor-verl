# Jittor verl

[中文](README.md)

Version-pinned verl integration for Jittor + jittor-compat. The plugin adapts downstream-private control flow through public framework interfaces. Use the original downstream APIs.

| Component | Version |
|---|---|
| verl | 0.9.1, private source hashes checked at activation |
| Jittor / jittor-compat | 2.0.2, source pinned in packaging |
| Integration | 2.0.0.dev1 |

Host tests validate source guards, registration, ownership and fixture behavior. Device execution, numerical parity, full training and performance are separate, currently unverified scopes.

- [Installation](docs/quickstart.en.md)
- [Feature and chip support](docs/support.en.md)
- [Tests and maintenance](docs/development.en.md)
- [Pinned upstream documentation and examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b)

`jittor_verl/` owns runtime integration; `tests/` owns fixtures and contracts; `support/` owns current machine-readable support records; `tools/` owns test/package checks. Raw logs, caches and models stay outside the repository.

## Validation and maintenance

[Documentation index](docs/index.en.md)

- [Official guides and capability discovery](docs/upstream-guide.en.md)
- [Official tests and acceptance](docs/testing.en.md)
- [Common-task benchmarks](docs/benchmarks.en.md)

`upstream/` stores licensed, hash-locked official test inputs. `support/upstream-catalog.json` is regenerated discovery data, `scope.json` defines acceptance scope, `results.json` records executed host evidence, and `case.template.json` starts new cases. These have distinct roles. `examples/` contains minimal API integration examples; full tutorials link upstream.
