# GRPO 功能复验

[English](reproduction.en.md) · [验收标准](testing.md)

`tools/reproduction/` 为新运行提供固定输入准备、优化器观察器和启动器。每次运行使用新的仓外输出目录，保留失败日志和证明。新结果不覆盖缺失的历史归档，也不自动提升支持表状态。

## 固定来源与环境

| 组件 | 来源 |
|---|---|
| verl | 0.9.1，`1876b06d0a3e4e71e06230be10af14492ca8a75b` |
| TensorDict adapter | `JittorEcosystem/jittor-tensordict@9aac1e305c537fbdf472b02834aedd02e3d70dc3` |
| TransferQueue | `Ascend/TransferQueue@690b01afb59d3e1a28516e66152a4577dbd66102` |
| 模型 | `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17` |
| 数据 | `openai/gsm8k@740312add88f781978c0658806c59bc2815b9866`，main split |

使用独立 Python 3.11 环境。不要与单独的 0.10.0.dev 组件协议混用。本次配置采用 Transformers 5.10.4、PEFT 0.19.0、Ray 2.60.0、Datasets 5.2.0、TensorDict 0.10.0。先从有权限访问的固定 TensorDict adapter checkout 构建 `$TD_ADAPTER_WHEEL`；缺少这个适配包会使独立嵌套张量走 TensorDict 的稠密转换路径。

```bash
python -m pip install --no-deps "$TD_ADAPTER_WHEEL"
python -m pip install '.[upstream,test]'
python -m pip install 'peft==0.19.0' 'transformers==5.10.4' 'ray==2.60.0' 'datasets==5.2.0' 'tensordict==0.10.0' cachetools fastapi uvicorn mathruler qwen-vl-utils nvtx
python -m pip install 'git+https://github.com/Ascend/TransferQueue.git@690b01afb59d3e1a28516e66152a4577dbd66102'
```

当前默认依赖 `0a23c241…` 不包含此次发现的 core/compat 修复。配套本地修复系列截至 `8dd304047b6bd6603b0320d4d249c4f596cecbaf`，包含命名空间序列化、Torch shape 元数据、内部 repeat/one_hot 形状规范化、jagged 轴推断、offsets 设备放置、nested 求和/设备内 padding，where 标量的 dtype 与设备选择，整数设备参数解析和 jagged narrow 视图/梯度。提交尚未推送，需保留源码 bundle 或对应 wheel；不能假定远端已可下载。依赖安装完成后安装配套 wheel，再部署 shim：

```bash
python -m pip install --no-deps "$JITTOR_WHEEL" "$COMPAT_WHEEL"
jittor-torch-shim
```

CUDA 工具链必须能找到 NCCL，可通过 `JT_BUILD_NCCL_INCLUDE_PATH`、`JT_BUILD_NCCL_LIB_PATH` 指定。`JT_BUILD_CONV_OPT=1` 选择 Jittor 自有卷积实现，不构成速度结论。双卡启动器启用动态 NCCL 初始化并使用独立 rendezvous 目录；不要套用单进程诊断探针的 NCCL 禁用设置。

## 输入与运行

将固定模型保存至 `$MODEL`。下载固定 GSM8K 的 `main/train-00000-of-00001.parquet`、`main/test-00000-of-00001.parquet`，保存为 `$RAW/train.parquet`、`$RAW/test.parquet`。准备工具先核对原始文件 SHA256，再运行未修改的官方预处理脚本，取各 split 前两行并记录输入清单。

```bash
python tools/reproduction/prepare_gsm8k.py --raw-dir "$RAW" --output "$STATE/inputs"
python tools/reproduction/run_grpo.py --model "$MODEL" \
  --train "$STATE/inputs/train.parquet" --validation "$STATE/inputs/test.parquet" \
  --gpus 0,1 --output "$STATE/grpo-run"
```

`--dry-run` 只写启动计划，仍需使用新的输出目录，不执行训练。实际运行保留记录中的双卡、FP16、三步 GRPO 配置。启动器显式启用 CUDA resident reference、HF async rollout、公开 jagged 位置构造和版本固定的 TransferQueue 嵌套叶节点分派及 verl 异步输出分派。官方 `verl.plugins` 入口负责处理 verl 先于 torch 导入的顺序，不在原生 PyTorch 进程中启动 Jittor。

## 证据边界

`launch.json` 校验实际安装的官方入口哈希，并记录命令、环境、模型/输入哈希、包含未跟踪文件的 adapter 源码哈希、相对 HEAD 的源码差异和包来源。`execution/` 保存生成阶段的计数、logits 显存证据和参与进程已加载源码的哈希。`ObservedAdamW` 直接调用原始 AdamW，额外记录各 rank 的梯度与参数有限性、实际参数变化、参数及梯度的 CUDA 指针和 fallback；不替换优化公式。Ray 使用独立短临时目录，避免 UNIX socket 路径长度限制。

训练诊断将每个微批的模型输入与优势值保存为 `batch-*.npz`，并记录反向传播前的损失、反缩放前后的梯度和裁剪后的梯度。生成记录包含实际采样种子、提示与响应 token，可用于重放同一批次。

优化器正常返回且参数未变化时，观察器记录调用次数，有效更新数保持原值，训练继续。

`proof.json` 记录 driver 返回码和各 rank 的有效更新数。命令成功返回只表示 `bounded_training_passed`，不表示完整功能验收通过。功能检查要求完整流程成功、每 rank 至少三次有效更新、至少十二条生成记录、参数及梯度的真实 CUDA 存储，以及所观察的生成和优化器进程计数为零。这些观察尚未覆盖每个 Ray 进程的整个生命周期，因此 `whole_flow_zero_fallback_verified` 保持 false，不能据此认定完整验收标准已满足。它不证明训练收敛、完整模型数值对齐、恢复能力或性能达标；这些需要独立证据。使用修复 wheel 的结果不能归到原始固定依赖上。

历史归档的文件完整性检查见[支持记录](../support/README.md)。缺少原件时不能声称独立复核了历史结果。

各次运行的有效更新数、失败位置和归档哈希记录在 [maintenance_validation](../support/results.json)。
