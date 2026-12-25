"""Reproduce the per-replica RNG streams of a recorded two-replica rollout."""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from uuid import UUID


@lru_cache(maxsize=1)
def _load(path, digest):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('rollout request schedule checksum mismatch')
    rows = json.loads(raw)
    groups = {}
    seen = set()
    for row in rows:
        uid = UUID(row['request_id'])
        rank = row['replica_rank']
        if rank not in (0, 1) or uid in seen:
            raise ValueError('invalid replica or duplicate request')
        seen.add(uid)
        groups.setdefault((row['prompt_canonical_JSON_SHA256'], rank), []).append(row)
    if not groups or any((key, 1-rank) not in groups or len(group) % 2
                         or len(group) != len(groups[key, 1-rank])
                         for (key, rank), group in groups.items()):
        raise ValueError('expected two requests per replica per prompt and step')
    return groups


def replay_seed(request_id, replica_rank, rollout_seed):
    """Match the archived seed-v1 stream for the opt-in profile replay."""
    payload = json.dumps(
        ["jittor-verl-hf-async-seed-v1", rollout_seed, str(request_id), int(replica_rank)],
        ensure_ascii=False, separators=(",", ":"),
    ).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def claim(server, prompt_ids, sampling_params, incoming, forwarded):
    groups = _load(os.environ['JITTOR_VERL_REQUEST_SCHEDULE'],
                   os.environ['JITTOR_VERL_REQUEST_SCHEDULE_SHA256'])
    prompt = hashlib.sha256(json.dumps(prompt_ids, separators=(',', ':')).encode()).hexdigest()
    rank, version = int(server.replica_rank), int(server.global_steps)
    if server.config['seed'] != 46 or sampling_params.get('seed') is not None or version < 0:
        raise ValueError('sampling configuration is incompatible with the recorded run')
    rows = groups[prompt, rank]
    offsets = vars(server).setdefault('_jv_schedule_offsets', {})
    key = (version, prompt)
    count = offsets.get(key, 0)
    if count == 2:
        if forwarded is not None:
            raise RuntimeError('too many requests for prompt and model version')
        return None
    idx = 2 * version + count
    if idx >= len(rows) or len(prompt_ids) != rows[idx]['prompt_length']:
        raise ValueError('schedule exhausted or prompt length mismatch')
    archived = rows[idx]['request_id']
    offsets[key] = count + 1
    root = Path(os.environ['JITTOR_VERL_EXECUTION_EVIDENCE_DIR'])
    with (root / f'request-replay-{os.getpid()}.jsonl').open('a') as file:
        file.write(json.dumps(dict(incoming=incoming, archived=archived, prompt=prompt,
                                   rank=rank, index=idx, model_version=version, forwarded_from=forwarded,
                                   seed=replay_seed(archived, rank, server.config['seed']))) + '\n')
    return archived
