# Common-task benchmarks

[中文](benchmarks.md) · [README](../README.en.md)

Tasks cover GRPO grouped advantage and GAE advantage/return computation. See `python tools/benchmark.py --help` for task names. They call official APIs and do not represent full training or end-to-end throughput.

```bash
python tools/benchmark.py --backend jittor --device cpu --task grpo --batch 32 --width 128 --warmup 5 --iterations 20 --output "$STATE/grpo-candidate.json"
# In the separate PyTorch oracle environment, with matching parameters:
python tools/benchmark.py --backend torch --device cpu --task grpo --batch 32 --width 128 --warmup 5 --iterations 20 --output "$STATE/grpo-oracle.json"
```

Reports include verified backend identity, real device probe, synchronization each iteration, warmup, seed, input shape, pinned version and raw timings. GRPO uses four responses per prompt and requires batch divisibility by four. Throughput means input rows/s. Initialization/input generation are outside timing; completion synchronization is inside. Output placement is checked each iteration. CUDA rejects ROCm ambiguity. Only new external report files are allowed; failed execution cannot produce a successful timing record.

Match shapes, threads/hardware, versions and iteration counts, establish numerical agreement first, then compare medians and raw samples. No real device benchmark score is published; CI validates parameters and negative controls only.

Use the [fixed training protocol](testing.en.md) for complete gradients and three-step numerical acceptance; timings do not replace it.
