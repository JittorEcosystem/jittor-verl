# 支持记录

| 文件 | 用途 |
|---|---|
| `scope.json` | 测试、示例与逐设备状态 |
| `results.json` | 主机检查结果与 `runtime_runs` 执行证据 |
| `tasks.json` | 任务的中英文名称 |
| `upstream-catalog.json` | 官方文件与执行入口目录 |
| `upstream-suites.json` | 精选官方测试文件 |
| `case.template.json` | 新场景字段模板 |

## 执行证据

`python tools/check_support.py` 默认只检查记录格式、源码身份和链接一致性，不读取仓外原件，也不复跑训练。审阅历史示例必须另外执行 `python tools/check_support.py --proof-root "$ARCHIVE_ROOT"`；可用 `--run-id official-example-task02-job159415` 选择 GRPO 记录。此模式读取真实 JSON 文件并核对 SHA256，缺失、篡改或越界路径均失败。哈希匹配只证明归档完整性，仍须按验收标准审阅内容；找不到原件时不能声称已独立复核历史结果。

范围行通过 `test_nodes` 选择节点，用 `runtime_evidence.<device>` 引用稳定 run id。部分、失败、阻塞、不支持、不适用状态须填写 `limitations`。

supported/partial 需通过 `tools/check_support.py`：记录实际 Jittor 运行、芯片与硬件、设备探针、零 fallback 增量、上游和框架/compat/adapter 版本与源码身份；选定节点 setup/call/teardown 全通过，skip/xfail 不计通过。`oracle_run_id` 指向同平台、硬件和上游的独立 PyTorch 参考，`comparison` 填写 `kind=official_assertions`、`reviewed_nodes`、`description`、`atol`、`rtol`。源码身份须有可追溯安装证据。原始日志与产物保存在仓库外。

代表配置按[验收标准](../docs/testing.md#acceptance-criteria)选择。计划填写 `selection.<device>` 的 `reason`、`target_level`（Host 或 L1–L4）、`command`、`reference_command`；可选 `model`、`input`、`dtype`、`atol`、`rtol` 记录模型/checkpoint、输入、精度和容差。失败执行也保留 run 引用及原因。

## 范围与更新

`upstream_features` 保存官方测试模块与可运行脚本，稳定 id 使用完整源码路径；`cases` 保存本仓 adapter/工具契约。支持表将测试汇总为单测，将示例按任务目录分组；平铺教程保留各自主题。逐脚本身份和证据仍保留在范围记录中。

审查上游更新后运行 `python tools/upstream_inventory.py --write-catalog`。新目标默认未验证；删除目标须审查关联证据。快照原文、许可证与文件哈希一并维护。

<a id="validation-template"></a>

## 支持与验证模板

执行 `python tools/check_support.py`，再执行 `python tools/support_matrix.py --update`，同时生成中英文支持页和验证页。禁止手改生成页或另建日期报告；名称只维护在 `tasks.json`，保留稳定任务锚点。CI 检查生成页、链接和证据一致性。

支持页保留说明、链接与矩阵。状态链接到验证页的固定任务章节，列为“设备 / 选定范围 / 结果 / 证据 / 未覆盖范围”。已完成验收的示例代表配置显示已验证；选定配置尚有未完成要求时才显示部分验证。其他变体与负面配置保留在对应明细；状态来自审查后的执行证据。

`tasks.json` 的键顺序是两份生成页的人工实施优先级，单测固定在最前。新增任务须明确插入位置，不按名称或验证状态自动排序。

支持表仅展示 NVIDIA / CUDA、AMD / ROCm、Ascend。CPU 用于内部回归和数值对拍，已有 CPU 证据保留在验证记录中；每个示例无需先通过 CPU 验收。CUDA 可直接与同一设备上的独立原生 PyTorch 对拍，ROCm、Ascend 同理；前向、相关参数与输入梯度、容差、实际设备放置及零 fallback 要求保持不变。

任务边界按具体场景维护；同场景的模型、芯片和启动配置合并。`tools/task_sources.py` 记录完整脚本归属，新脚本需先审查场景，再更新清单与双语名称。任务顺序以 `tasks.json` 为准：常用核心任务、扩展功能、规模化、专项与测速。

## 原始 CLI 示例记录

`kind=official-example` 与 `official-tests` 分开：记录未改的原公开入口、固定上游源码 SHA、模型/输入身份、不可变历史运行回执、原流程返回与已核原件摘要，不制造 pytest setup/call/teardown。原单测完整生命周期与独立 oracle 门禁保持不变。

训练代表配置采用功能验收：每 rank 至少三次真实有效参数更新、梯度与参数有限、完整原流程、真实 CUDA 与零回退；声明恢复时链接该历史运行自身的证明。历史三步和 SFT 补充验证/保存尾部是分开的执行。生成保留独立原生 PyTorch CUDA 全部选定输出对照；纯数据预处理保留行/字段/schema/Parquet 对照，不声明 CUDA 数值能力。历史环境不写成最新 checkout 的统一复验，其他模型、设备及脚本变体仍未验证。

示例命令保留实测公开选项，路径和 Ray 地址参数化。复现时提供对应冻结环境、本地模型/数据与归档观察器/case 资产；运行包回执包含已测 Jittor/compat 修复集合。发布检查不重复执行模型训练。
