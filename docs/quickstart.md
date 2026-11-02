# 安装与首次运行

[English](quickstart.en.md) · [README](../README.md)

本仓库配合固定的 `verl==0.9.1` 使用，保留官方 API。需要 Python 3.11、独立环境和可编译 Jittor 的主机工具链；GPU SDK 按 Jittor 的平台安装要求准备。依赖先安装，最后部署 Torch frontend，避免依赖安装覆盖 shim。

```bash
export STATE="${STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/jittor-verl}"
python3.11 -m venv "$STATE/venv"
source "$STATE/venv/bin/activate"
python -m pip install '.[upstream,test]'
python -m pip check
# Deploy the torch frontend only inside this dedicated Jittor environment.
jittor-torch-shim
jittor-torch-shim --check
python tools/benchmark.py --backend jittor --device cpu --task grpo --output "$STATE/grpo-jittor.json"
```

最后一条是显式的真实执行尝试，当前未作设备验收承诺；首次运行可能编译。CPU 是默认设备；CUDA 使用 `--device cuda`，GPU 可由调度器或 `CUDA_VISIBLE_DEVICES` 选择，无固定卡号。状态与报告在外部 `$STATE`，不需要单独设置 `JITTOR_HOME`。输出文件不能重复使用。

`jittor.module_patches` 自动发现 `jittor_verl:register`；不新增替代官方命令的 CLI。私有源码指纹不匹配会拒绝激活。PyTorch 对照必须使用另一个没有部署 shim 的环境并选择 `--backend torch`。

先阅读[支持范围](support.md)，官方教程入口见[上游指南](upstream-guide.md)，完整[验证流程](testing.md)区分主机契约和真实数值。
