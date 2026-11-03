# Testing and maintenance

[中文](development.md) · [README](../README.en.md)

Run host contracts and packaging checks:

```bash
python -m pip install -e '.[test]'
python tools/run_host_tests.py
python tools/check_package.py
python -m build --outdir "$ARTIFACT_DIR"
python tools/check_package.py --artifacts "$ARTIFACT_DIR"
```

Host tests use the installed `jittor-compat`; `JITTOR_COMPAT_SOURCE` can select its package directory. `JITTOR_VERL_ORACLE_BOOTSTRAP` can select the independent reference bootstrap for the optional oracle contracts.

Device execution follows the [test guide](testing.en.md). Use separate caches per task and serialize first-time JIT compilation.

Preserve version/source guards and fixture licenses. Functional changes in generic math or Torch semantics belong in core/compat. Revalidate when upstream private source, `module_patcher`, transaction ownership or public nested APIs change. Update `support/scope.json` and `support/results.json` from actual runs; raw logs and artifacts remain outside Git.

## Maintenance workflow

See [snapshot maintenance](../support/README.en.md), [acceptance rules](testing.en.md), and [benchmarks](benchmarks.en.md). Snapshot changes require reviewed locks, catalog and licenses. Support changes require actual evidence and `python tools/check_support.py`. CI checks hashes, tool negative controls, host contracts and wheel/sdist contents.

Task order follows implementation priority: unit tests first, then the key order in `support/tasks.json` for both support and validation pages. Explicitly place new tasks by common workflows, mainstream extensions, distributed scaling, then specialist performance or integrations; do not alphabetize or sort by verification status.

The support table shows NVIDIA / CUDA, AMD / ROCm and Ascend. CPU remains available for internal regressions and numerical comparisons, with existing CPU evidence retained in validation records; CPU acceptance is not a prerequisite for each example. Validate CUDA directly against independent native PyTorch on the same device, and follow the same rule for ROCm and Ascend. Forward outputs, relevant parameter and input gradients, tolerances, actual device placement and zero fallback remain required.
