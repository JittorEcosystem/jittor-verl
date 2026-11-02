# Repository rules

- Own only this downstream library's private integration; core math and public Torch semantics belong in Jittor/compat.
- Sync and record the remote baseline before editing; preserve local work.
- Keep Chinese/English documentation paired, source guards and fixture licenses intact.
- Host fixture contracts do not establish numerical/device or full-library support.
- Use installed jittor-compat or explicit JITTOR_COMPAT_SOURCE; never infer a sibling checkout.
- Run host tests and wheel/sdist checks. Exclude real device tests unless explicitly configured.
- Keep raw logs, caches, models and artifacts outside the repository. Stage task files only.
