# 常见任务测速

[English](benchmarks.en.md) · [README](../README.md)

提供 GRPO 分组优势计算、GAE 优势/回报，任务名见 `python tools/benchmark.py --help`。使用官方 API 测量这些操作的吞吐。

```bash
python tools/benchmark.py --backend jittor --device cpu --task grpo --batch 32 --width 128 --warmup 5 --iterations 20 --output "$STATE/grpo-candidate.json"
# In the separate PyTorch oracle environment, with matching parameters:
python tools/benchmark.py --backend torch --device cpu --task grpo --batch 32 --width 128 --warmup 5 --iterations 20 --output "$STATE/grpo-oracle.json"
```

测速包含 backend 身份、实际设备探针、每轮同步、warmup、种子、输入 shape、固定版本和原始逐轮时间。GRPO 每组固定 4 个 response；batch 必须为 4 的倍数。指标是输入行/秒。计时区间从操作开始到同步完成。输出位置逐轮校验；CUDA 拒绝 ROCm 平台混用。报告写入仓库外的新文件，记录执行状态。

比较前固定模型无关的相同 shape、线程/硬件/版本和迭代数，先完成数值验证，再看中位延迟与逐轮分布。设备测速结果待补充。

完整梯度和三步训练验收见[固定训练协议](testing.md)。

## PPO 和 GDPO 整步复测

在安装了匹配的 Jittor、jittor-compat、jittor-verl 和训练依赖的 Python 3.11 环境中使用以下命令。CUDA 分配两张卡。Ascend 先加载 CANN，再为 PPO 指定两张空闲卡，为 GDPO 指定一张空闲卡。每次启动时按实际分配设置 `ASCEND_RT_VISIBLE_DEVICES`。

### 训练环境检查

在新的 Jittor 环境先安装匹配的主仓、兼容层和本库，部署 Torch 前端并配齐训练依赖。测速固定 verl 0.9.1、transformers 5.9.0、tensordict 0.10.0、transferqueue 0.1.9 和 ray 2.58.0。另装以下两个适配包。仅这一步使用 `--no-deps` 保留已锁定的主仓版本。PyTorch 对照使用另一环境。

```bash
python -m pip install --no-deps \
  "jittor-transformers @ https://codeload.github.com/JittorEcosystem/jittor-transformers/tar.gz/18c0597d133fe030d377396df78ebf90de0979e3" \
  "jittor-tensordict @ https://codeload.github.com/JittorEcosystem/jittor-tensordict/tar.gz/f293d92581ac938ce06c95a71680933e50f01cc3"
python -m pip check
jittor-torch-shim --check
python -IB tools/reproduction/check_training_env.py
```

预检核对版本、注册入口和两个外部适配包的 Python 文件。预检通过后仍需在真卡核对训练与参数更新。复现等长整步对照时按下表选择命令。

| 设备 | PPO | GDPO |
|---|---|---|
| CUDA | 下方带 `--flat-export` 的两轮命令 | “CUDA GDPO 等长对照”中的 `prepare_gdpo128.py` |
| Ascend | 文末 `--pwrite --both-backoff`，运行时省略 `--scaled-ppo` | 文末 `--private-states --pwrite --fixed-256` |

复现实测 Ascend 性能时，对上表两组配置都执行文末的分块递推步骤，再启动训练。CUDA PPO 测速配置已默认开启。

### 输入与基础配置

将 `QWEN35` 指向 Qwen3.5-0.8B，`QWEN25` 指向 Qwen2.5-0.5B-Instruct。每组输入目录都需要对应的 `train.parquet`、`test.parquet`。GDPO 还需要 `rlla.py`，CUDA GDPO 另需 `chat-template.hydra` 和 `request-schedule.json`。脚本按同目录配置校验文件摘要，权重和数据需另备。可在有原始输入的环境用同一命令的算法和开关，加 `--check-archive RUN/launch.json --prepare-inputs NEW_DIR` 重建输入链接。

CUDA PPO 使用两次独立训练。第一轮填充专用编译缓存，第二轮复用该缓存，统计第 3–5 步。两轮使用同一对 GPU。对照组去掉 `--flat-export`，使用新的输出目录。相同长度的回答也可能因采样而不同。

CUDA GDPO 也在同一对 GPU 上运行两轮，使用独立于 PPO 的编译缓存。计时取第二轮第 10–12 步。两侧回答长度不同时，同时报告实际生成量。

在配置好 CANN 的已分配 NPU 上运行 `python tools/reproduction/npu_flops_probe.py`，检查 verl 是否识别实际设备。输出为理论峰值，实测吞吐请读取训练计时。

Ascend PPO 使用 FP16，Actor 和 Critic 初始梯度缩放均为 0.03125，断点保存两侧缩放状态，并采用协议 5 稀疏写入。核查旧版未缩放的 PPO 归档时去掉 `--scaled-ppo`。

```bash
python tools/reproduction/reproduce_cuda.py ppo --resident-rollout --poll-50ms --resident-reference --flat-export --jit-home "$STATE/ppo_cuda_jit" --inputs "$PPO_CUDA_INPUTS" --model "$QWEN35" --out "$STATE/ppo_cuda_warmup"
python tools/reproduction/reproduce_cuda.py ppo --resident-rollout --poll-50ms --resident-reference --flat-export --jit-home "$STATE/ppo_cuda_jit" --inputs "$PPO_CUDA_INPUTS" --model "$QWEN35" --out "$STATE/ppo_cuda"
python tools/reproduction/reproduce_cuda.py gdpo --jit-home "$STATE/gdpo_cuda_jit" --inputs "$GDPO_CUDA_INPUTS" --model "$QWEN25" --out "$STATE/gdpo_cuda_warmup"
python tools/reproduction/reproduce_cuda.py gdpo --jit-home "$STATE/gdpo_cuda_jit" --inputs "$GDPO_CUDA_INPUTS" --model "$QWEN25" --out "$STATE/gdpo_cuda"
python tools/reproduction/reproduce_npu.py ppo --scaled-ppo --inputs "$PPO_NPU_INPUTS" --model "$QWEN35" --out "$STATE/ppo_npu"
python tools/reproduction/reproduce_npu.py gdpo --inputs "$GDPO_NPU_INPUTS" --model "$QWEN35" --out "$STATE/gdpo_npu"
```

`STATE` 为仓库外的目录，每次使用新输出路径。要复用同一配置的编译缓存，增加 `--jit-home` 并指定独立目录。CUDA GDPO 共 15 步，统计第 10–12 步，其他配置共 5 步，统计第 3–5 步。查看 `timings.json` 中的整步均值、扣除断点保存后的均值和总 token 吞吐。比较前核对实际生成长度、参数更新和回退记录。

### CUDA GDPO 等长对照

等长配置把每条回答限制为 128 个 token 并忽略 EOS，默认配置仍按原规则自然停止。工具先核对复现脚本和实测配置的摘要，再写入新目录。原生 PyTorch 在同一对 GPU 上设置 `data.max_response_length=128` 和 `actor_rollout_ref.rollout.ignore_eos=true`。取 Jittor 第二轮的第 10–12 步，逐步确认 8 条回答共生成 1,024 个 token，另外检查梯度和断点更新。

```bash
python tools/reproduction/prepare_gdpo128.py . "$STATE/gdpo128"
python "$STATE/gdpo128/reproduce_cuda.py" gdpo --jit-home "$STATE/gdpo128_jit" --inputs "$GDPO_CUDA_INPUTS" --model "$QWEN25" --out "$STATE/gdpo128_warmup"
python "$STATE/gdpo128/reproduce_cuda.py" gdpo --jit-home "$STATE/gdpo128_jit" --inputs "$GDPO_CUDA_INPUTS" --model "$QWEN25" --out "$STATE/gdpo128_measured"
```

### Ascend GDPO 同卡对照

实测配置保留数据种子 42 和单卡微批大小 1，只把采样种子从 42 调整为 43。以下命令将入口和配置写入新目录。原生 PyTorch 在同一张卡上单独运行，设置 `data.seed=42`、`actor_rollout_ref.rollout.seed=43`。各训练 5 步，比较第 3–5 步。记录生成量、每秒生成的 token 数及相邻断点变化。相同种子仍可能生成不同长度的回答。

如需测量请求私有缓存，在下面第一条命令中加 `--private-states`，要求使用 Qwen3.5 单卡、成对解码和独立的推理缓存。用新目录保存结果，并逐批核对 `JITTOR_VERL_NPU_PRIVATE_STATES` 日志。

```bash
python tools/reproduction/prepare_ascend43.py . "$STATE/ascend43"
python "$STATE/ascend43/reproduce_npu.py" gdpo --inputs "$GDPO_NPU_INPUTS" --model "$QWEN35" --out "$STATE/gdpo_ascend43" --jit-home "$STATE/gdpo_npu_jit"
```

### Ascend 双卡 PPO 等长计时

使用同一对 NPU。每步两条回答各生成 16 个 token，保留模型的 EOS 元数据，忽略提前结束。确认两侧使用相同的提示和初始缩放 0.03125。预热两步，比较第 3–5 步。逐步检查两卡 Actor 和 Critic 梯度有限，相邻断点参数有变化。若采用 PyTorch NPU 对照并以 FP32 累加梯度范数，单独注明该设置。训练验收仍使用自然结束的配置。

在分布式文件系统上，可在下面第一条命令中加 `--pwrite`，让协议 5 断点直接分段写入文件。保留第二条命令的 `--scaled-ppo`，比较时使用新的输出目录并单列保存耗时。

```bash
python tools/reproduction/prepare_ascend16.py . "$STATE/ascend16"
python "$STATE/ascend16/reproduce_npu.py" ppo --scaled-ppo --inputs "$PPO_NPU_INPUTS" --model "$QWEN35" --out "$STATE/ppo_ascend16" --jit-home "$STATE/ppo_npu_jit"
```

### Ascend 可选复测配置

双卡 PPO 若出现非有限梯度，可用 `--both-backoff` 将 Actor 和 Critic 的初始缩放均设为 0.015625，重新开始训练。若仅诊断 Critic，可改用 `--critic-backoff` 保留 Actor 缩放 0.03125。配置已包含缩放与断点选项，运行时省略 `--scaled-ppo`。复核所有五步、两个分片的优化器计数。对照也需使用相同缩放，否则分开报告。

单卡 GDPO 每步 4 条回答各生成 256 个 token。PyTorch 对照的 `data.max_response_length` 和 `actor_rollout_ref.rollout.response_length` 都设为 256，`actor_rollout_ref.rollout.ignore_eos=true`。单列两侧实际更新步数。去掉 `--fixed-256` 可保留分段写盘并恢复自然结束。

```bash
python tools/reproduction/prepare_ascend16.py . "$STATE/ppo_backoff" --pwrite --both-backoff
python "$STATE/ppo_backoff/reproduce_npu.py" ppo --inputs "$PPO_NPU_INPUTS" --model "$QWEN35" --out "$STATE/ppo_backoff_run" --jit-home "$STATE/ppo_npu_jit"
python tools/reproduction/prepare_ascend43.py . "$STATE/gdpo256" --private-states --pwrite --fixed-256
python "$STATE/gdpo256/reproduce_npu.py" gdpo --inputs "$GDPO_NPU_INPUTS" --model "$QWEN35" --out "$STATE/gdpo256_run" --jit-home "$STATE/gdpo_npu_jit"
```

### Qwen3.5 分块递推

CUDA 双卡 PPO 测速脚本默认延迟提交并开启分块，仅影响该测速配置。其他训练入口保持原设置。Ascend 先生成上文两组等长配置，再执行以下命令。

```bash
python tools/reproduction/prepare_delta_blocks.py npu-ppo "$STATE/ppo_backoff" "$STATE/npu_ppo_blocks"
python tools/reproduction/prepare_delta_blocks.py npu-gdpo "$STATE/gdpo256" "$STATE/npu_gdpo_blocks"
```

训练和归档检查都用新目录中的 `reproduce_npu.py`，沿用原训练参数。每组使用独立的输出和编译缓存目录，完整预热一轮，取下一轮第 3–5 步。确认 64 token 分块日志含 `JITTOR_VERL_CUDA_DELTA_BLOCKS block ready` 或 `JITTOR_VERL_NPU_DELTA_SERIES block ready`，核对每卡参数更新和回退计数。

### CUDA 双卡 PPO 对照

默认 `lazy-blocks` 配置将 PPO 工作进程的 `JT_AUTO_FLUSH_OPS` 和 `JT_ASYNC_FLUSH_OPS` 都设为 0。比较关闭分块的效果时，另建以下目录。

```bash
python tools/reproduction/prepare_delta_blocks.py cuda-ppo tools/reproduction "$STATE/ppo_lazy" --cuda-mode lazy
```

关闭分块用新目录中的脚本，开启分块用仓库原脚本。两侧都保留 `--resident-rollout --poll-50ms --resident-reference --flat-export`。同一次对照共用一份专用 JIT 缓存，每轮使用不同输出目录。关闭、开启各预热一轮，再按关、开、开、关顺序运行。核对两卡 Actor、Critic 均更新后比较第 3–5 步，含保存和同步。

核验旧归档时，使用上面的生成命令和新目录，将模式换为 `--cuda-mode auto`（关闭分块）或 `--cuda-mode auto-blocks`（开启分块）。自动提交曾在两个节点的预热阶段停在梯度反缩放附近，这两组仅用于历史对照。
