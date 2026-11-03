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
