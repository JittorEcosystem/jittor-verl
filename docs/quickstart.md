# 安装与使用

[English](quickstart.en.md) · [首页](../README.md)

使用 Python 3.11 和全新环境。在本仓库目录执行：

```bash
export STATE="${STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/jittor-verl}"
VENV_DIR="$STATE/venv"
python3.11 -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install '.[upstream]'
"$VENV_DIR/bin/python" -m pip check
```

先安装配套下游依赖，再按 [Jittor Torch shim 文档](https://github.com/Jittor/jittor/blob/0a23c2410cf3571e15200466b4caf4019f90d8cf/docs/compatibility/torch-shim.md)启用前端。`jittor.module_patches` 会发现 `jittor_verl:register`；仅导入插件不会启用适配，也不会导入下游库。

版本守卫接受 0.9.1；同版本修改过的私有函数仍可能被源码摘要检查拒绝。版本准入不代表整库支持。[官方示例](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b)应结合[支持范围](support.md)使用。
