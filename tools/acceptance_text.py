"""Reader-facing acceptance definitions."""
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
    text = (f"Recorded Jittor official-test runs: {len(runs)}; fully passed node/hardware combinations: {len(passed)}." if english else
            f"已记录 Jittor 官方测试运行：{len(runs)} 份；完整通过的节点/硬件组合：{len(passed)} 个。")
    return ['## '+('Unit tests and current acceptance' if english else '单测与当前验收'), '', text, '',
            f"[{'Test scope and reproducible commands' if english else '测试范围与复现命令'}](testing{suffix}.md) · `python tools/run_host_tests.py`", '']


def acceptance(english, tensor_container=False):
    if english:
        lines = ['## Acceptance criteria', '',
          '**Unverified** means matching evidence is missing or insufficient. Record the tested configuration and results at the applicable level below.', '',
          '| Level | Required evidence |', '|---|---|',
          '| L1: runs | The real official API completes the selected operation and returns the expected structure. |',
          '| L2: numerical parity | Independent native PyTorch environment; same upstream version, checkpoint, all parameters and buffers, inputs, seed, dtype and device. Compare outputs/logits/loss and every relevant input and parameter gradient, including None/zero/NaN/Inf masks. Declare dtype-specific atol/rtol before execution. |',
          '| L3: training/state parity | Multiple steps: loss, parameters and optimizer-state trajectories; checkpoint save/restore where claimed. |',
          '| L4: performance acceptance | Synchronize execution, use realistic declared sizes, compare speed and peak memory against an independent baseline with a declared acceptance threshold. |', '',
          'Every applicable level records actual tensor placement and zero fallback for each tested node and worker. CPU, CUDA, ROCm and Ascend results are independent; record the board, dtype and model for each. Inference or non-differentiable features may mark backward not applicable only with a specific reason.', '',
          'Status meanings: **supported** is bounded by linked evidence; **partial** has explicit limits; **unsupported** requires a known incompatibility; **blocked** records a pending prerequisite or unresolved issue; **not applicable** requires a reason.']
        if tensor_container:
            lines += ['', 'For TensorDict, compare keys, shapes, dtypes, values, aliases/mutations and relevant container state. Storage/memmap/serialization claims require persistence and reload checks. Differentiable operations require gradient parity.']
    else:
        lines = ['## 验收标准', '',
          '**未验证**表示缺少匹配证据或验收深度不足。按下列等级记录实测配置与结果。', '',
          '| 层次 | 所需证据 |', '|---|---|',
          '| L1：能运行 | 真实官方 API 完成指定操作并返回预期结构。 |',
          '| L2：数值对齐 | 独立原生 PyTorch 环境；上游版本、checkpoint、全部参数与 buffers、输入、seed、dtype、device 一致。对比输出/logits/loss，以及所有相关输入梯度和参数梯度，包含 None/零/NaN/Inf 掩码。运行前声明各 dtype 的 atol/rtol。 |',
          '| L3：训练/状态对齐 | 多步 loss、参数和优化器状态轨迹；声明 checkpoint 能力时还需保存与恢复验收。 |',
          '| L4：性能验收 | 同步执行，使用明确的真实规模，与独立基线比较速度及峰值内存，并声明验收阈值。 |', '',
          '每个适用层次都记录测试节点及 worker 的实际张量位置和零 fallback。CPU、CUDA、ROCm、Ascend 分别验收，记录各自的型号、dtype 和模型。推理或不可微功能的 backward 可标不适用，但必须说明具体原因。', '',
          '状态含义：**已验收**受链接证据范围限制；**部分**必须说明限制；**不支持**需有已知不兼容依据；**阻塞**记录待满足的前置条件或待解决的问题；**不适用**必须说明原因。']
        if tensor_container:
            lines += ['', 'TensorDict 应对比 keys、shape、dtype、值、别名/修改行为及相关容器状态；storage、memmap、序列化能力还需持久化和重新加载检查。可微操作还需梯度对齐。']
    return lines + ['']
