"""Run this repository's host contracts, without any framework initialization."""
from pathlib import Path
import os,subprocess,sys
root=Path(__file__).resolve().parents[1]
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
for key in ('JITTOR_TORCH_SHIM','JITTOR_TORCH_INDEPENDENT','REAL_TORCH_SITE'):
    env.pop(key,None)
raise SystemExit(subprocess.call([sys.executable,'-m','pytest','-q','-ra','tests',*sys.argv[1:]],cwd=root,env=env))
