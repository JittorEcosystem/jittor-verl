# Installation and usage

[中文](quickstart.md) · [README](../README.en.md)

Use Python 3.11 and a fresh environment. From this repository:

```bash
export STATE="${STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/jittor-verl}"
VENV_DIR="$STATE/venv"
python3.11 -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install '.[upstream]'
"$VENV_DIR/bin/python" -m pip check
```

Install compatible downstream dependencies before enabling the Jittor Torch frontend. Configure the frontend using [Jittor's Torch shim guide](https://github.com/Jittor/jittor/blob/0a23c2410cf3571e15200466b4caf4019f90d8cf/docs/compatibility/torch-shim.en.md). The `jittor.module_patches` group discovers `jittor_verl:register`; importing the plugin alone does not activate it or import the downstream library.

The accepted upstream version is 0.9.1; private helper hashes may reject a modified build even with the same version number. A version accepted by the guard is not proof of full-library support. Follow [official examples](https://github.com/verl-project/verl/tree/1876b06d0a3e4e71e06230be10af14492ca8a75b) only within the [support scope](support.en.md).
