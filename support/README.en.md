# Support records

`scope.json` lists feature/device claims; `results.json` records current host verification; `case.template.json` starts new scenarios. Host passes never auto-promote hardware support. Historical changes live in Git.

`upstream-catalog.json` is generated official capability discovery; `upstream-suites.json` defines selected test files. Discovery is not support: `scope.json` alone owns scope. Run `python tools/upstream_inventory.py` and `python tools/check_support.py` for consistency. Start new cases from `case.template.json`, then supply tests and evidence before considering device promotion.

## Runtime evidence schema

`results.json.runtime_runs` maps stable run IDs to records; it is empty until execution. Each scope case declares `test_nodes` and references run IDs through `runtime_evidence.<device>`. Backend status is unverified/supported/partial/unsupported/not_applicable; qualified statuses require `limitations`.

A supported/partial claim requires kind=official-tests, backend=jittor, device/platform_family, hardware, probe_device, fallback_before/after, upstream_commit/library_version, framework_source_commit/compat_source_commit, jittor_version/integration_version/compat_version, runtime_source_sha256, collected/reports/collection_errors/exit_code. Every required node must pass setup/call/teardown; skips and xfails fail validation. `oracle_run_id` references independent torch evidence on the same platform/hardware/upstream. `comparison` supplies kind=official_assertions, reviewed_nodes, description, atol/rtol for reviewed numerical assertions. Runners provide raw records; attach oracle associations and assertion review only after review, never by inventing outcomes. Unverifiable installed source identity stays null until a traceable installation supplies evidence.

Run `python tools/check_support.py`, then `python tools/support_matrix.py --update` to regenerate the unique bilingual matrix. CI rejects drift. Keep full raw reports externally; commit only reviewed compact evidence.

## Official tests and examples

`scope.json.upstream_features` contains only official test modules and executable example/tutorial scripts. IDs retain the complete source path, so similarly named files remain distinct. Original scripts are preserved byte-for-byte in the snapshot; `runnable_examples` is derived from execution entries, not YAML/config files or declarations. Source discovery is not runtime acceptance.

`cases` retains local adapter/tool contracts for maintainers and remains subject to evidence validation, but is not rendered as duplicate user-facing support rows. Existing results are retained unchanged; this reorganization grants no device support.

Run `python tools/upstream_inventory.py --write-catalog`, then `python tools/support_matrix.py --update`. Newly discovered targets start unverified. Existing evidence is retained; removed targets require explicit review. CI rejects missing rows and stale bilingual pages. API exports, registrations and other discovery axes remain maintenance metadata, not support claims.

The public table aggregates `group=tests` into one Unit tests row; per-module status/evidence stays in this record. Examples are aggregated by upstream task directory in the same table; flat tutorials retain individual topics. Accepted subsets aggregate to partial, never whole-suite supported, and host/oracle-only successes do not count.

Choose representative configurations before execution; task acceptance does not require every directory script. Record the script, checkpoint/size (or explicit non-applicability), dtype, device, tolerances and target level in the existing reviewed evidence and limitations. Unselected or hardware-unavailable variants stay unverified rather than failed. Partial describes the task coverage boundary, not failure of an accepted representative configuration.

<a id="validation-template"></a>

## Support and validation template

`docs/support*.md` and `docs/validation*.md` are generated together from `scope.json`, `results.json` and `tasks.json` by `python tools/support_matrix.py --update`. Do not hand-edit these pages or create dated reports. Keep task names in `tasks.json`, stable source-based task anchors, and Chinese/English pages paired. The check mode rejects stale generated content; CI already runs this command without `--update`.

The support page contains a short explanation, documentation links and one matrix. Each device status links to the task's fixed validation heading. Validation records use Device / Selected scope / Result / Evidence / Not covered columns and readable execution summaries. Raw JSON and log hashes remain maintenance inputs, not the user-facing evidence view.

For an optional representative plan, add `selection.<device>` to the existing scope row with `reason`, `target_level` (Host or L1–L4), `command` and `reference_command`; record model/checkpoint, input, dtype and tolerances in the optional `model`, `input`, `dtype`, `atol`, `rtol` fields. Plans are not executions. Preserve `runtime_evidence.<device>` links even for failed runs, and explain blocked/failed/not-applicable states in `limitations`. Existing numerical/source/device gates still control supported/partial claims. Any accepted subset aggregates to partially verified; a lone negative record never makes the whole task unsupported. No execution evidence means no fabricated partial status.
