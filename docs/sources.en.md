# Source and fixture ownership

[中文](sources.md)

Runtime and adapter tests derive from [Jittor](https://github.com/Jittor/jittor/tree/0a23c2410cf3571e15200466b4caf4019f90d8cf/adapters/jittor_adapters/verl) at `0a23c2410cf3571e15200466b4caf4019f90d8cf`. Jittor's license is preserved at repository root. Files named `*_fixture.py` are retained byte-for-byte from that source, including their upstream notices; they are controlled source excerpts, not the full official test suite. Upstream runtime source hashes remain unchanged in the integration modules.

The upstream source reference is [verl 0.9.1](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b). The TensorDict/verl shared axis-2 tripwire is retained independently in both repositories. External oracle bootstrap is not available in the pinned main baseline and is not fabricated here.

`upstream/snapshot/` separately preserves the unchanged official test directory at the pinned commit. Its upstream license is at the snapshot root; every file hash is in `upstream/lock.json`. See [upstream guidance](upstream-guide.en.md) for import scope, omitted external assets and execution rules.
