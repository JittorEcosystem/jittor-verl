"""Reader-facing acceptance definitions; these do not assign evidence levels."""
def current_tests(results, english):
    runs = [run for run in results.get('runtime_runs', {}).values()
            if run.get('backend') == 'jittor' and run.get('kind') == 'official-tests']
    passed = set()
    for run in runs:
        if run.get('exit_code') != 0 or run.get('collection_errors'):
            continue
        for node in run.get('collected', []):
            phases = [r for r in run.get('reports', []) if r.get('nodeid') == node]
            if {r.get('when') for r in phases} == {'setup', 'call', 'teardown'} and all(
                    r.get('outcome') == 'passed' and not r.get('wasxfail') for r in phases):
                passed.add((run.get('device'), run.get('hardware'), node))
    suffix = '.en' if english else ''
    text = (f"Recorded Jittor official-test runs: {len(runs)}; fully passed node/hardware combinations: {len(passed)}. These are recorded executions, not automatic numerical acceptance. Native PyTorch-only smoke and historical runs do not count as current Jittor runs." if english else
            f"已记录 Jittor 官方测试运行：{len(runs)} 份；完整通过的节点/硬件组合：{len(passed)} 个。这是执行记录，不自动等于数值验收；原生 PyTorch 烟测和历史运行不计入当前 Jittor 运行。")
    return ['## '+('Unit tests and current acceptance' if english else '单测与当前验收'), '', text, '',
            f"[{'Test scope and reproducible commands' if english else '测试范围与复现命令'}](testing{suffix}.md) · `python tools/run_host_tests.py`", '']


def acceptance(english, tensor_container=False):
    if english:
        lines = ['## Acceptance criteria', '',
          '**Unverified** means no matching evidence, or evidence lacks the required depth; it does not mean unsupported. Host tests validate fixtures, adapters and tooling only. A bounded accepted cell covers only its recorded nodes and assertions: it is not automatically L2 or L3.', '',
          '| Level | Required evidence |', '|---|---|',
          '| L1: runs | Real official API completes without errors; import success alone is insufficient. No numerical-equivalence claim. |',
          '| L2: numerical parity | Independent native PyTorch environment; same upstream version, checkpoint, all parameters and buffers, inputs, seed, dtype and device. Compare outputs/logits/loss and every relevant input and parameter gradient, including None/zero/NaN/Inf masks. Declare dtype-specific atol/rtol before execution; equality is not necessarily bitwise. |',
          '| L3: training/state parity | Multiple steps: loss, parameters and optimizer-state trajectories; checkpoint save/restore where claimed. |',
          '| L4: performance acceptance | Synchronize execution, use realistic declared sizes, compare speed and peak memory against an independent baseline with a declared acceptance threshold; timing alone does not qualify. |', '',
          'Every applicable level requires actual per-node tensor placement on the declared physical device and zero fallback. A parent-process probe is not worker/node proof. CPU, CUDA, ROCm and Ascend results are independent; one board/dtype/model does not accept an entire family. Inference or non-differentiable features may mark backward not applicable only with a specific reason.', '',
          'Status meanings: **supported** is bounded by linked evidence; **partial** has explicit limits; **unsupported** requires a known incompatibility; **blocked** describes a recorded prerequisite or unresolved failure, not a pass (retain unverified/limitations until resolved); **not applicable** requires a reason. L1–L4 are acceptance definitions, not newly awarded badges.']
        if tensor_container:
            lines += ['', 'For TensorDict, compare keys, shapes, dtypes, values, aliases/mutations and relevant container state. Storage/memmap/serialization claims require persistence and reload checks; no logits are required for container-only operations. Gradients apply only to differentiable operations.']
    else:
        lines = ['## 验收标准', '',
          '**未验证（待验收）**表示没有匹配证据，或已有证据深度不足，不等于不支持。主机测试只验证 fixture、适配逻辑和工具。已有有限验收只覆盖记录中的节点及断言，不自动授予 L2/L3。', '',
          '| 层次 | 所需证据 |', '|---|---|',
          '| L1：能运行 | 真实官方 API 无错误执行；仅导入成功不够，不声明数值一致。 |',
          '| L2：数值对齐 | 独立原生 PyTorch 环境；上游版本、checkpoint、全部参数与 buffers、输入、seed、dtype、device 一致。对比输出/logits/loss，以及所有相关输入梯度和参数梯度，包含 None/零/NaN/Inf 掩码。运行前声明各 dtype 的 atol/rtol，不要求逐位相同。 |',
          '| L3：训练/状态对齐 | 多步 loss、参数和优化器状态轨迹；声明 checkpoint 能力时还需保存与恢复验收。 |',
          '| L4：性能验收 | 同步执行，使用明确的真实规模，与独立基线比较速度及峰值内存，并声明验收阈值；仅输出耗时不算验收。 |', '',
          '每个适用层次都要求节点实际张量位于声明的真实设备，并且零 fallback；父进程探针不能证明 worker 或测试节点。CPU、CUDA、ROCm、Ascend 分别验收，一张卡、一个 dtype 或模型不能代表整个家族。推理或不可微功能的 backward 可标不适用，但必须说明具体原因。', '',
          '状态含义：**已验收**受链接证据范围限制；**部分**必须说明限制；**不支持**需有已知不兼容依据；**阻塞**表示记录中的前置条件或未解决失败，不是通过（解决前保留待验收并说明限制）；**不适用**必须说明原因。L1–L4 是验收定义，不是本次新增的通过徽章。']
        if tensor_container:
            lines += ['', 'TensorDict 应对比 keys、shape、dtype、值、别名/修改行为及相关容器状态；storage、memmap、序列化能力还需持久化和重新加载检查。纯容器操作不强求 logits；只有可微操作要求梯度对齐。']
    return lines + ['']
