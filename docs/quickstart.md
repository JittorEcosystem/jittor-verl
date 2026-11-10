# 安装与首次运行

[English](quickstart.en.md) · [README](../README.md)

本仓库配合固定的 `verl==0.9.1` 使用，保留官方 API。需要 Python 3.11、独立环境和可编译 Jittor 的主机工具链；GPU SDK 按 Jittor 的平台安装要求准备。先安装依赖，再部署 Torch frontend。

```bash
export STATE="${STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/jittor-verl}"
python3.11 -m venv "$STATE/venv"
source "$STATE/venv/bin/activate"
git clone https://github.com/JittorEcosystem/jittor-tensordict.git "$STATE/jittor-tensordict"
git -C "$STATE/jittor-tensordict" checkout 9aac1e305c537fbdf472b02834aedd02e3d70dc3
python -m pip install --no-deps "$STATE/jittor-tensordict"
python -m pip install '.[upstream,test]'
python -m pip check
# Deploy the torch frontend only inside this dedicated Jittor environment.
jittor-torch-shim
jittor-torch-shim --check
python tools/benchmark.py --backend jittor --device cpu --task grpo --output "$STATE/grpo-jittor.json"
```

首次运行可能触发编译。CPU 是默认设备；CUDA 使用 `--device cuda`，GPU 由调度器或 `CUDA_VISIBLE_DEVICES` 选择。状态与报告保存在 `$STATE`。每次运行使用新的输出文件。

`jittor.module_patches` 自动发现 `jittor_verl:register`。私有源码指纹不匹配会拒绝激活。PyTorch 对照必须使用另一个没有部署 shim 的环境并选择 `--backend torch`。

先阅读[支持范围](support.md)，官方教程入口见[上游指南](upstream-guide.md)，验收步骤见[测试指南](testing.md)。

`upstream` extra 包含嵌套 TensorDict 适配。上面的 clone 需要对应仓库的访问权限；离线机器可预先传入同一提交构建的 wheel。完整 GRPO 的额外配置与当前本地核心修复见[复现指南](reproduction.md)。
