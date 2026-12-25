"""Check the Python 3.11 environment used by the full-step training profiles."""

from hashlib import sha256
from importlib import metadata, util
from pathlib import Path
import sys


VERSIONS = {
    "jittor": "2.0.0",
    "jittor-compat": "2.0.0",
    "jittor-verl": "2.0.0.dev1",
    "jittor-transformers": "2.0.0.dev1",
    "jittor-tensordict": "2.0.0.dev1",
    "tensordict": "0.10.0",
    "transformers": "5.9.0",
    "verl": "0.9.1",
    "transferqueue": "0.1.9",
    "ray": "2.58.0",
}
# Wheels built from the pinned public adapter commits in docs/benchmarks.md.
SOURCES = {
    "jittor_tensordict/__init__.py":
        "9ad17f4f782e91350bda9f19b9e0b5364e6afb850a7be197bcd7d72b8c5cd0fd",
    "jittor_tensordict/_common.py":
        "076dda8a9622fc127e7da9a02aeb533ae1c80d4610f890b52ac9859b3b0dfd43",
    "jittor_tensordict/consolidated_transport.py":
        "17574c36a677f47b61ea84e8e0d313e0c38913823471afcf30c76fae5de36718",
    "jittor_tensordict/jagged_rebuild.py":
        "372d8bc93dd0ae515e315282ff1d528f6949476a177c8ceae06b4d1348c0ac48",
    "jittor_transformers/__init__.py":
        "5a895000c893747a678f9ebfb210f7683162531b164e5e6f720b422de9a42946",
    "jittor_transformers/_common.py":
        "076dda8a9622fc127e7da9a02aeb533ae1c80d4610f890b52ac9859b3b0dfd43",
    "jittor_transformers/adapter.py":
        "dc28b0ccee0a721cda7d756459f7a25befd6da46c55c7bba09ad795521cf41a0",
    "jittor_transformers/custom_ops.py":
        "e8da27c9918b529c8be7a318eb342657a098eed6739854eab026c72cd1c14ff2",
    "jittor_transformers/trainer_stateful.py":
        "edc0afd230123a56c83a78bbcec821fd5431d4eddb758a22a44abd58ada71057",
    "jittor_transformers/transformers_loading/__init__.py":
        "03854efcd30dda07572ede693184adeca149ca89c14f09f263657aab7e4c38b7",
    "jittor_transformers/transformers_qwen35.py":
        "a9d5c1851418f87f94caecc38b280d2f6a2ec02447c741027dbd7b81a9c99f88",
    "jittor_transformers/transformers_t5.py":
        "a320b3b58ab11a0e0c637078d89fae7c93a533b0e30a58787f0f1774ff314e20",
}


def check():
    errors = []
    if sys.version_info[:2] != (3, 11):
        errors.append("Select the Python 3.11 benchmark environment")
    for name, expected in VERSIONS.items():
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            errors.append(f"Missing {name}")
            continue
        if dist.version != expected:
            errors.append(f"{name} {dist.version} (expected {expected})")
        module = name.replace("-", "_")
        if module not in {"jittor_verl", "jittor_transformers", "jittor_tensordict"}:
            continue
        hooks = [ep.value for ep in metadata.entry_points(
            group="jittor.module_patches", name=module
        )]
        if hooks != [f"{module}:register"]:
            errors.append(f"{module} registration mismatch: {hooks}")
        root = Path(dist.locate_file(module))
        spec = util.find_spec(module)
        if not spec or not spec.origin or Path(spec.origin).resolve() != (root / "__init__.py").resolve():
            errors.append(f"{module} is missing or shadowed")
            continue
        if module == "jittor_verl":
            continue
        files = {p.relative_to(root.parent).as_posix(): sha256(p.read_bytes()).hexdigest()
                 for p in root.rglob("*.py")}
        expected_paths = {p for p in SOURCES if p.startswith(module + "/")}
        for path in sorted(expected_paths | files.keys()):
            if files.get(path) != SOURCES.get(path):
                errors.append(f"Unexpected, missing or modified source: {path}")
    return errors


if __name__ == "__main__":
    problems = check()
    if problems:
        raise SystemExit("\n".join(problems))
    print(f"Verified {len(VERSIONS)} versions, 3 adapter registrations and {len(SOURCES)} adapter files")
