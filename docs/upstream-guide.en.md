# Official guides and discovery

[中文](upstream-guide.md) · [README](../README.en.md)

Link to the fixed upstream commit `1876b06d0a3e4e71e06230be10af14492ca8a75b` instead of maintaining a duplicate full tutorial:

- [GRPO training examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/grpo_trainer)
- [PPO training examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/examples/ppo_trainer)
- [Algorithm implementation](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/ppo/core_algos.py)
- [Configuration entries](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b/verl/trainer/config)

This repository documents only Jittor installation, source guards and device evidence requirements. Upstream examples can require models, distributed services or other integrations; host fixtures do not establish their usability. A verl training stack may additionally require separately installed and validated TensorDict, Transformers and vLLM integrations.

`support/upstream-catalog.json` is reproducible discovery data: official test files, API modules, tutorials/examples, advantage/policy-loss registrations and Hydra configs. Discovery counts are not supported-feature counts or a coverage denominator. Actual parametrized pytest nodes are recorded only during collection.

```bash
python tools/upstream_inventory.py
python tools/upstream_inventory.py --write-catalog
```

`upstream/lock.json` pins version, commit and every snapshot file hash. The snapshot carries the complete official test directory, original example/tutorial scripts and license, not the full project source. Default suites select only a subset. Validation rejects changed, missing and added files. On upgrade, reimport a reviewed commit; do not refresh hashes merely to suppress an integrity failure.

Minimal API example: [examples/minimal.py](../examples/minimal.py). Run `python examples/minimal.py` inside the dedicated deployed frontend environment. This attempts real execution and is not a host CI acceptance result.

The [support page](support.en.md) places a single aggregated Unit tests row first, followed by example task directories in the same table; flat tutorials retain individual topics. YAML configurations, API declarations and ordinary documentation remain reference material, not separate acceptance targets. Script discovery checks entry points only; dependencies and actual runtime behavior still require validation.
