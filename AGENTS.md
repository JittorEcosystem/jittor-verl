# Repository rules

- Own only this downstream library's private integration; core math and public Torch semantics belong in Jittor/compat.
- Sync and record the remote baseline before editing; preserve local work.
- Keep Chinese/English documentation paired, source guards and fixture licenses intact.
- Host fixture contracts do not establish numerical/device or full-library support.
- Use installed jittor-compat or explicit JITTOR_COMPAT_SOURCE; never infer a sibling checkout.
- Run host tests and wheel/sdist checks. Exclude real device tests unless explicitly configured.
- Keep raw logs, caches, models and artifacts outside the repository. Stage task files only.

- Support/validation template: read `support/README.md#validation-template`. Generate `docs/support*.md` and `docs/validation*.md` together with `tools/support_matrix.py`; do not hand-edit generated states or create dated reports. Names belong in `support/tasks.json`, evidence in scope/results. Preserve stable task anchors, bilingual pages and negative evidence. Run generation and host regression checks.

- Hardware-specific launch variants of the same example task share one support row. Preserve their source cases, old validation anchors and official variant links; device-specific evidence remains separate.

- Implementation priority: keep unit tests first; `support/tasks.json` key order is the sole manual order for the remaining tasks in both support and validation pages. Review priorities by common workflows, mainstream extensions, distributed scaling, then specialist performance/integrations. Explicitly place each new task; never sort alphabetically or by validation status. Keep states, evidence, grouping and anchors unchanged when reordering.

- Display and evidence devices are separate: support pages show CUDA, ROCm and Ascend; validation records, scopes and runners retain CPU. CPU is an internal regression/numerical reference path, not a per-example prerequisite for accelerator acceptance. Compare directly with independent native PyTorch on the same accelerator, preserving numerical, gradient, device-placement and zero-fallback criteria.

- Validation pages show a CPU row only when that task has a recorded CPU selection, state or run. Omit empty CPU placeholders; preserve recorded CPU tests and comparisons.

- Review every official example against `tools/task_sources.py`: each script has exactly one semantic task owner. A new nested script requires explicit review, even under an existing directory. Independent algorithms/workflows stay separate; model/device/launcher variants stay together. Order core training/inference before extensions, scaling and specialist benchmarks. Preserve per-source evidence when regrouping.
