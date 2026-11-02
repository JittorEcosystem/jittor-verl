# 支持记录

`scope.json` 列出功能与设备声明；`results.json` 保存当前 host 验证；`case.template.json` 用于新增场景。host 通过不会自动提升设备支持状态。历史修改由 Git 保存。

`upstream-catalog.json` 是可再生成的官方功能发现目录；`upstream-suites.json` 声明精选测试文件。目录不代表支持；只有 `scope.json` 声明范围。执行 `python tools/upstream_inventory.py` 与 `python tools/check_support.py` 检查一致性。新增范围复制 `case.template.json`，先填测试和证据，再考虑设备状态。

## 真实执行证据结构

`results.json.runtime_runs` 用稳定 run id 索引记录；没有执行时为空。`scope.json` 每行填写 `test_nodes`，用 `runtime_evidence.<芯片>` 引用 run id，后端状态可为 unverified/supported/partial/unsupported/not_applicable。部分/不支持/不适用须填写 `limitations`。

提升 supported/partial 必须有 `kind=official-tests`、backend=jittor、device/platform_family、hardware、probe_device、fallback_before/after、upstream_commit/library_version、framework_source_commit/compat_source_commit、jittor_version/integration_version/compat_version、runtime_source_sha256、collected/reports/collection_errors/exit_code。每个要求节点必须 setup/call/teardown 全通过，skip/xfail 不接受。`oracle_run_id` 引用同芯片同硬件同上游的独立 torch 记录。`comparison` 填 kind=official_assertions、reviewed_nodes、description、atol/rtol，明确审查的数值断言和容差。运行器提供原始记录；人工审查后附加 oracle 关联与断言范围，不能凭空补结果。源码身份无法从安装元数据确认时保持空值并重新提供可追溯安装证据。

执行 `python tools/check_support.py` 后 `python tools/support_matrix.py --update` 生成唯一双语支持表；CI 检查生成表没有漂移。真实硬件证据保留原始外部报告，Git 只保留审查后的精简记录。

## 两种范围

`scope.json.upstream_features` 从固定的算法注册、训练/rollout 入口和官方功能指南发现用户层能力；`cases` 保留本仓 adapter 与工具契约。两者分别显示在同一张支持表，不能相互借用验收状态。新发现的能力默认待验收，沿用相同的逐芯片证据门禁。

修改固定上游后运行 `python tools/upstream_inventory.py --write-catalog`，再执行 `python tools/support_matrix.py --update`。已有证据按稳定 id 保留；删除过的入口必须显式复核。CI 拒绝漏行与过期生成页面。算法算子和完整训练流程是不同验收单元，不能合计为一个整库支持率。
