# 支持记录

`scope.json` 列出功能与设备声明；`results.json` 保存当前 host 验证；`case.template.json` 用于新增场景。host 通过不会自动提升设备支持状态。历史修改由 Git 保存。

`upstream-catalog.json` 是可再生成的官方功能发现目录；`upstream-suites.json` 声明精选测试文件。目录不代表支持；只有 `scope.json` 声明范围。执行 `python tools/upstream_inventory.py` 与 `python tools/check_support.py` 检查一致性。新增范围复制 `case.template.json`，先填测试和证据，再考虑设备状态。

## 真实执行证据结构

`results.json.runtime_runs` 用稳定 run id 索引记录；没有执行时为空。`scope.json` 每行填写 `test_nodes`，用 `runtime_evidence.<芯片>` 引用 run id，后端状态可为 unverified/supported/partial/unsupported/not_applicable。部分/不支持/不适用须填写 `limitations`。

提升 supported/partial 必须有 `kind=official-tests`、backend=jittor、device/platform_family、hardware、probe_device、fallback_before/after、upstream_commit/library_version、framework_source_commit/compat_source_commit、jittor_version/integration_version/compat_version、runtime_source_sha256、collected/reports/collection_errors/exit_code。每个要求节点必须 setup/call/teardown 全通过，skip/xfail 不接受。`oracle_run_id` 引用同芯片同硬件同上游的独立 torch 记录。`comparison` 填 kind=official_assertions、reviewed_nodes、description、atol/rtol，明确审查的数值断言和容差。运行器提供原始记录；人工审查后附加 oracle 关联与断言范围，不能凭空补结果。源码身份无法从安装元数据确认时保持空值并重新提供可追溯安装证据。

执行 `python tools/check_support.py` 后 `python tools/support_matrix.py --update` 生成唯一双语支持表；CI 检查生成表没有漂移。真实硬件证据保留原始外部报告，Git 只保留审查后的精简记录。

## 官方测试与示例

`scope.json.upstream_features` 只列官方测试模块与有执行入口的示例/教程脚本。稳定 id 包含完整源码路径，避免同名文件混淆。原始脚本逐字节保留在快照中；`runnable_examples` 根据执行入口生成，不把 YAML、配置与声明当成可执行示例。发现入口不代表运行验收。

`cases` 保留维护者需要的本仓 adapter/工具契约并继续校验证据，但不在用户支持页重复展开。现有执行记录原样保留，本次整理不提升任何设备状态。

运行 `python tools/upstream_inventory.py --write-catalog`，再运行 `python tools/support_matrix.py --update`。新目标默认未验证；既有证据保留，消失的目标须显式审查。CI 拒绝遗漏或过期的双语表。API 导出、算法注册等其它发现维度仅为维护元数据，不作为支持声明。

公开表将 `group=tests` 聚合为“单测”一行，逐模块状态与证据仍保留在记录中；示例在同一表内按上游任务目录聚合，平铺教程保留各自主题。已验收子集汇总为“部分”，不能推导整套单测已支持，host 或仅原生 PyTorch 成功不计入。

执行前选定代表配置，任务验收不要求跑完目录所有脚本。在现有审查证据及限制中写明脚本、checkpoint/规模（或明确不适用）、dtype、device、容差和目标等级。未选或硬件不可运行的变体保持未验证，不算失败；“部分”描述任务覆盖边界，不表示已验收代表配置失败。
