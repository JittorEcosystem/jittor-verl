"""Read-only parameter payload hashing and optimizer-call chain validation."""
import hashlib
import json


def parameter_digest(parameters, snapshots):
    if len(parameters) != len(snapshots):
        raise ValueError('Parameter snapshot count changed')
    aggregate = hashlib.sha256()
    payloads = []
    for index, (parameter, value) in enumerate(zip(parameters, snapshots)):
        local = parameter.to_local() if hasattr(parameter, 'to_local') else parameter
        metadata = dict(index=index, global_shape=list(parameter.shape),
                        local_shape=list(local.shape), dtype=str(parameter.dtype),
                        snapshot_dtype=str(value.dtype), snapshot_shape=list(value.shape))
        if metadata['local_shape'] != metadata['snapshot_shape']:
            raise ValueError('Parameter snapshot shape changed')
        header = json.dumps(metadata, sort_keys=True, separators=(',', ':')).encode()
        payload = value.tobytes(order='C')
        digest = hashlib.sha256(header + b'\0' + payload).hexdigest()
        aggregate.update(len(header).to_bytes(8, 'big'))
        aggregate.update(header)
        aggregate.update(len(payload).to_bytes(8, 'big'))
        aggregate.update(payload)
        payloads.append(dict(**metadata, sha256=digest))
    return dict(sha256=aggregate.hexdigest(), parameters=payloads,
                format='ordered-parameter-metadata-and-original-dtype-C-bytes-v1')


def update_chain(records, required_steps=3):
    errors = []
    ranks = {}
    for rank in (0, 1):
        rows = sorted((r for r in records if r.get('rank') == rank),
                      key=lambda r: r.get('optimizer_call', 0))
        ranks[rank] = len(rows)
        if len(rows) < required_steps:
            errors.append('rank%d:missing updates' % rank)
        previous = None
        pid = None
        for index, row in enumerate(rows, 1):
            before = row.get('parameters_before', {})
            after = row.get('parameters_after', {})
            if (row.get('optimizer_call') != index or row.get('step') != index
                    or not row.get('effective_update') or row.get('nonzero_gradients', 0) <= 0):
                errors.append('rank%d:step%d:ineffective policy-gradient update' % (rank, index))
            for label, digest in (('before', before), ('after', after)):
                sha = digest.get('sha256', '')
                if (len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha)
                        or digest.get('format') != 'ordered-parameter-metadata-and-original-dtype-C-bytes-v1'
                        or len(digest.get('parameters', [])) != row.get('parameters')):
                    errors.append('rank%d:step%d:invalid %s digest' % (rank, index, label))
            if before.get('sha256') == after.get('sha256'):
                errors.append('rank%d:step%d:unchanged payload' % (rank, index))
            if previous is not None and previous != before.get('sha256'):
                errors.append('rank%d:step%d:parameter chain discontinuity' % (rank, index))
            if row.get('parameter_chain_continuous') is not True:
                errors.append('rank%d:step%d:observer chain mismatch' % (rank, index))
            if pid is not None and pid != row.get('pid'):
                errors.append('rank%d:optimizer process changed' % rank)
            previous, pid = after.get('sha256'), row.get('pid')
    return dict(passed=not errors, required_steps=required_steps, calls_by_rank=ranks, errors=errors)
