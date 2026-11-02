import argparse

import hashlib

import json

from pathlib import Path

import sys

def read(path):
    return json.loads(Path(path).read_text())

def artifact(role, path):
    path = Path(path).resolve()
    return {'role': role, 'path': str(path),
            'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def write_comparison(path, value):
    """Create derived evidence once; identical re-audits leave its bytes intact."""
    payload = (json.dumps(value, indent=2) + '\n').encode('utf-8')
    try:
        stream = path.open('xb')
    except FileExistsError:
        require(path.read_bytes() == payload,
                'Existing comparison differs; use a fresh evidence directory: ' + str(path))
    else:
        with stream:
            stream.write(payload)

def validate_initial_weights(values, original_sha):
    """Bind each phase to the actual bytes of the complete baseline snapshot."""
    require(len(values) == 2, 'Expected both runtime weight bindings')
    for value in values:
        filename = value.get('weights')
        require(isinstance(filename, str) and Path(filename).is_file(), 'Missing actual initial weights')
        actual = hashlib.sha256(Path(filename).read_bytes()).hexdigest()
        require(actual == value.get('weights_sha256') == original_sha,
                'Training and perturbations must retain complete original weights')

def compare_arrays(reference, candidate, expected, atol, rtol):
    import numpy as np
    with np.load(reference) as ref, np.load(candidate) as cand:
        require(set(ref.files) == set(cand.files) == set(expected), 'Missing or unexpected output/gradient/trajectory fields')
        scale = max([1e-12, *[float(np.max(np.abs(ref[k]))) for k in ref.files if ref[k].size]])
        rows = []
        for name in sorted(ref.files):
            a, b = ref[name], cand[name]
            require(a.shape == b.shape and a.dtype == b.dtype and np.isfinite(a).all() and np.isfinite(b).all(),
                    'Invalid array: ' + name)
            error = float(np.max(np.abs(a.astype('float64') - b.astype('float64')))) if a.size else 0.
            require(error <= atol or error / scale <= rtol, 'Numerical mismatch: ' + name)
            rows.append({'name': name, 'max_abs': error, 'max_scaled_relative': error / scale})
    return rows
