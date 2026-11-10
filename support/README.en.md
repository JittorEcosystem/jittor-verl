# Support records

`python tools/check_support.py` checks metadata, source identity and link consistency by default; it does not read external archives or rerun training. To review historical examples, also run `python tools/check_support.py --proof-root "$ARCHIVE_ROOT"`; optionally select GRPO with `--run-id official-example-task02-job159415`. This mode reads the actual JSON files and verifies SHA256, rejecting missing files, altered bytes and escaping paths. Matching hashes establish archive integrity, not correctness of their contents. Missing originals cannot support a claim of independent historical verification.

| File | Purpose |
|---|---|
| `scope.json` | Tests, examples and per-device status |
| `results.json` | Host results and `runtime_runs` execution evidence |
| `tasks.json` | Chinese and English task names |
| `upstream-catalog.json` | Official files and execution entry points |
| `upstream-suites.json` | Selected official test files |
| `case.template.json` | Fields for a new scenario |

## Execution evidence

A scope row selects `test_nodes` and references a stable run ID through `runtime_evidence.<device>`. Partial, failed, blocked, unsupported and not-applicable states require `limitations`.

supported/partial claims pass `tools/check_support.py`: record actual Jittor execution, chip and hardware, the device probe, zero fallback delta, and upstream/framework/compat/adapter versions and source identities. Every selected node must pass setup/call/teardown; skips and xfails are excluded. `oracle_run_id` references independent PyTorch on the same platform, hardware and upstream revision. `comparison` provides `kind=official_assertions`, `reviewed_nodes`, `description`, `atol` and `rtol`. Source identity requires traceable installation evidence. Raw logs and artifacts stay outside the repository.

Select representative configurations using the [acceptance criteria](../docs/testing.en.md#acceptance-criteria). A plan uses `selection.<device>` fields `reason`, `target_level` (Host or L1–L4), `command` and `reference_command`; optional `model`, `input`, `dtype`, `atol` and `rtol` describe the checkpoint, input, precision and tolerances. Retain run references and reasons for failed executions.

## Scope and updates

`upstream_features` holds official test modules and executable scripts, identified by full source paths; `cases` holds local adapter/tool contracts. The support table aggregates tests into Unit tests and examples by task directory; flat tutorials retain individual topics. Per-script identities and evidence remain in the scope records.

After reviewing an upstream update, run `python tools/upstream_inventory.py --write-catalog`. New targets start unverified; review linked evidence before removing a target. Maintain original snapshots, licenses and file hashes together.

<a id="validation-template"></a>

## Support and validation template

Run `python tools/check_support.py`, then `python tools/support_matrix.py --update` to generate both languages of the support and validation pages. Do not hand-edit generated pages or create dated reports. Maintain names in `tasks.json` and preserve stable task anchors. CI checks generated pages, links and evidence consistency.

The support page contains an explanation, links and the matrix. Statuses link to fixed validation headings with Device / Selected scope / Result / Evidence / Not covered columns. Example representative configurations that complete acceptance appear as verified; partial verification indicates unfinished requirements within the selected configuration. Other variants and negative configurations remain in their corresponding details. Statuses come from reviewed execution evidence.

`tasks.json` key order is the manual implementation priority for both generated pages, after the unit-test row. Place new tasks explicitly; never alphabetize or sort by verification status.

The support table shows NVIDIA / CUDA, AMD / ROCm and Ascend. CPU remains available for internal regressions and numerical comparisons, with existing CPU evidence retained in validation records; CPU acceptance is not a prerequisite for each example. Validate CUDA directly against independent native PyTorch on the same device, and follow the same rule for ROCm and Ascend. Forward outputs, relevant parameter and input gradients, tolerances, actual device placement and zero fallback remain required.

Task boundaries follow concrete workflows; model, device and launcher variants stay together. `tools/task_sources.py` records complete script ownership. Review a new script’s workflow before updating this inventory and bilingual names. `tasks.json` orders core workflows, extensions, scaling, then specialist tasks and benchmarks.

## Original CLI example records

`kind=official-example` is separate from `official-tests`: it records the unchanged original public entry, fixed upstream source SHA, model/input identities, immutable historical runtime receipt, original return and reviewed raw-proof digests. It never manufactures pytest setup/call/teardown. The existing official-test lifecycle and independent-oracle gate remain unchanged.

Training representatives use functional acceptance: at least three finite effective parameter updates per rank, complete original flow, real CUDA and zero fallback; declared restore is linked to its own historical proof. A retained three-step run and a supplementary SFT validation/save tail are separate executions. Generation retains the independent native PyTorch CUDA full selected-output comparison; pure-data preprocessing retains rows/fields/schema/Parquet comparisons and grants no CUDA numerical support. Historical environments are not presented as one rerun of the latest checkout. Other model/device/script variants remain unverified.

Example commands retain the recorded public options and parameterize paths and Ray addresses. Supply the matching frozen runtime, local model/data and archived observer/case assets before reproduction; runtime receipts include the tested Jittor/compat fix sets. No model training is repeated by the publishing checks.
