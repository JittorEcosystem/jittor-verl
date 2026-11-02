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

Tests locate an installed `jittor-compat` without importing Jittor; `JITTOR_COMPAT_SOURCE` may explicitly select its package directory. They never infer a sibling main checkout. `JITTOR_VERL_ORACLE_BOOTSTRAP` can select the independent reference bootstrap for the optional oracle contracts; skipped tests are not passing evidence.

The TensorDict CUDA contract is excluded before host collection. In a separately configured real-device environment, use `JITTOR_TEST_DEVICES=cuda python -m pytest --runtime tests/test_jagged_rebuild_cuda.py` in the TensorDict repository. Run independently against Jittor and native PyTorch; verify placement and zero fallback. Use distinct caches and serialize first JIT compilation.

Preserve version/source guards and fixture licenses. Functional changes in generic math or Torch semantics belong in core/compat. Revalidate when upstream private source, `module_patcher`, transaction ownership or public nested APIs change. Update `support/scope.json` and `support/results.json` from actual runs; raw logs and artifacts remain outside Git.

## Maintenance workflow

See [upstream inputs](upstream-guide.en.md), [acceptance rules](testing.en.md), and [benchmarks](benchmarks.en.md). Snapshot changes require reviewed locks, catalog and licenses. Support changes require actual evidence and `python tools/check_support.py`. CI checks hashes, tool negative controls, host contracts and wheel/sdist contents.
