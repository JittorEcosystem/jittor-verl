# Tests and acceptance

[中文](testing.md) · [README](../README.en.md)

Three layers: `tests/` contains adapter contracts and tool negative controls without JIT; `upstream/snapshot/` contains unchanged official tests; complete tasks and hardware acceptance require separate device environments. CI runs only host contracts and packaging.

```bash
python tools/run_host_tests.py
python tools/upstream_inventory.py
python tools/check_support.py
python tools/run_upstream_tests.py --backend jittor --device cpu --suite algorithms --output "$STATE/official-jittor.json"
# In an independent PyTorch environment:
python tools/run_upstream_tests.py --backend torch --device cpu --suite algorithms --output "$STATE/official-torch.json"
```

`support/upstream-suites.json` defines selected file subsets; repeated `--node` selects exact official files/nodes. The runner isolates this repository's pytest configuration while retaining official conftest, rejects escaping paths, wrong framework identity, failed device probes and Jittor fallback. Third-party plugin autoload is disabled; tests requiring plugins need an explicitly maintained dependency/enablement policy. Missing dependencies and collection failures remain failures.

External evidence captures collected nodes, setup/call/teardown, skips, xfails, errors and versions. Exit zero without a real passed call still fails. A probe and parent-process fallback counter cannot establish placement for every parametrized test or worker. Promote support only after each required node has a real passed call, no setup/teardown failure, independent PyTorch numerical comparisons and corresponding hardware evidence.

9 current tests remain skipped because the independent oracle bootstrap is unavailable. Set `JITTOR_VERL_ORACLE_BOOTSTRAP` to a reviewed external bootstrap for acceptance; never count skips as passes. TensorDict's CUDA rebuild test requires explicit `--runtime`. CPU/CUDA runners are provided but not executed here; ROCm/Ascend remain pending with no misleading CUDA alias.

The support page aggregates official tests into the **Unit tests** row. Full module paths, per-device status, node mappings and limitations remain in [`scope.json` → `upstream_features` with `group=tests`](../support/scope.json); execution evidence remains in [`results.json` → `runtime_runs`](../support/results.json). Use `--node` to select a module or parameterized node. A module row with accepted nodes is not proof that its entire collection passed.

Example rows follow task directories: `gdpo_trainer`, `sft/gsm8k`, `sft/multiturn`, `sft/vlm`, and `tuning/lora` are distinct tasks. The `sft`, `tuning` and `ascend_extras` collection folders are split one level deeper; model/backend subdirectories within a task remain variants. Full script identities and evidence remain in `scope.json.upstream_features` with `group=examples`; links pin the upstream commit.

Before validation, select a runnable representative script/configuration for each task. Record the script, model/checkpoint revision and size, dtype, actual device, numerical tolerances and target level (L1–L4); compare against an independent native PyTorch reference with matching configuration. Record only the measured scope and relevant outputs/gradients/state. The task does not require every script or model variant to run: unselected variants and models beyond available hardware (such as DeepSeek V4) remain unverified and are not failures. A partial task cell denotes coverage limits, not failure of the accepted representative configuration; do not extend its result to other models, scripts or chips. Container-only tutorials need no model checkpoint: explicitly record that it is not applicable and state their data shapes and operation scope instead.

## Fixed training protocol migrated from the core repository

`tools/training/` and `tools/run_training_protocol.py` own the full numerical protocol without importing the core repository's tests. `benchmark.py` remains the timing entry point. This protocol compares identical weights, seeds 0/7/19, every requested gradient and three optimizer updates. Host contracts do not establish numerical or device acceptance.

```bash
# From a clean integration checkout, with Python 3.11 and a C++ toolchain:
python tools/provision_training.py --state-root "$STATE/training" --run
# With independent environments already provisioned:
python tools/run_training_protocol.py --oracle-python "$ORACLE_PY" \
  --candidate-python "$SHIM_PY" --upstream "$UPSTREAM" --wheel "$WHEEL" \
  --device cpu --output "$STATE/evidence"
```

`support/training-protocol.json` pins upstream and core/compat sources. Install both `jittor` and `jittor-compat` from that Git commit; an unproven editable install is rejected. The launcher rejects identical interpreters, existing output directories, missing dependencies and source mismatches, with separate worker caches. CUDA requires an explicitly provisioned toolchain and device; ROCm/Ascend are outside this protocol. The daily CPU workflow runs the complete protocol and retains failure logs externally. Numerical acceptance has not been rerun after migration: `unverified-after-migration` does not upgrade support status.

**Version separation:** this component protocol pins VERL `0.10.0.dev` (`e5a627cf…`) for GAE/vanilla PPO loss and k3 distillation only. It does not load the `0.9.1` adapter; do not install the `jittor-verl` distribution in this candidate environment. It grants no `0.9.1` adapter, Ray, rollout or full PPO support. Ordinary official tests, examples and the adapter continue to use `0.9.1` in `upstream/lock.json`.

Offline collection also reopens the candidate’s installed Jittor and jittor-compat
metadata and RECORD files, checks every recorded payload hash, and matches the
framework commit pinned by the measured integration commit. Retain the candidate
environment alongside the evidence; a missing environment, empty receipt or
changed installation is rejected rather than accepted from JSON claims alone.
