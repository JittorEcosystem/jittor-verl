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

Example task rows group runnable scripts by the first directory beneath `examples/` (for example, `examples/gdpo_trainer`). Deeper model/device variants remain in that task. The complete script list and per-script evidence remain in `scope.json.upstream_features` where `group=examples`; the public directory link points to the pinned upstream commit.
