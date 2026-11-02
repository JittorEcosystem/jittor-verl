"""Check installed metadata and optional build artifacts without JIT."""
import argparse
import ast
import json
from pathlib import Path
import tarfile
import tomllib
import zipfile
ROOT = Path(__file__).resolve().parents[1]
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--artifacts",type=Path);args=parser.parse_args()
    config=tomllib.loads((ROOT/"pyproject.toml").read_text());record=json.loads((ROOT/"compatibility.json").read_text())
    assert config["project"]["name"]==record["package"]=="jittor-verl"
    assert config["project"]["version"]==record["version"]
    assert config["project"]["entry-points"]["jittor.module_patches"]=={"jittor_verl":"jittor_verl:register"}
    source=ast.parse((ROOT/"jittor_verl/__init__.py").read_text())
    version=next(n.value for n in source.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SUPPORTED_VERSIONS' for t in n.targets))
    assert set(ast.literal_eval(version.args[0]))==set(record['upstream_versions'])
    if args.artifacts:
        wheels=list(args.artifacts.glob('*.whl'));sdists=list(args.artifacts.glob('*.tar.gz'));assert len(wheels)==len(sdists)==1
        with zipfile.ZipFile(wheels[0]) as archive:
            code={name for name in archive.namelist() if name.endswith('.py')}
            expected={p.relative_to(ROOT).as_posix() for p in (ROOT/'jittor_verl').rglob('*.py')}
            assert code==expected,(code-expected,expected-code)
        with tarfile.open(sdists[0]) as archive:
            names={name.split('/',1)[1] for name in archive.getnames() if '/' in name}
            for folder in ('tests','docs','support','upstream','examples','tools'):
                for p in (ROOT/folder).rglob('*'):
                    if p.is_file() and '__pycache__' not in p.parts:assert p.relative_to(ROOT).as_posix() in names,p
    print('Package, entry point, upstream version and artifact contracts passed')
if __name__=='__main__':main()
