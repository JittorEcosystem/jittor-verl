"""Run the pinned official GSM8K preprocessing, then select recorded row indices."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

RAW_SHA256 = {
    'train': 'ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d',
    'test': 'ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rows', type=int, default=2)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    output = args.output.resolve()
    if args.rows < 2 or output.exists() or output == root or root in output.parents:
        parser.error('Choose >=2 rows and a new external output directory')
    for split, expected in RAW_SHA256.items():
        if hashlib.sha256((args.raw_dir/(split+'.parquet')).read_bytes()).hexdigest() != expected:
            parser.error('Raw GSM8K bytes differ from the pinned dataset revision: ' + split)
    output.mkdir(parents=True)
    dataset = output/'dataset'
    dataset.mkdir()
    for split in ('train', 'test'):
        (dataset/(split+'.parquet')).symlink_to((args.raw_dir/(split+'.parquet')).resolve())
    (dataset/'README.md').write_text('---\nconfigs:\n- config_name: main\n  data_files:\n  - split: train\n    path: train.parquet\n  - split: test\n    path: test.parquet\n---\n')
    script = root/'upstream/snapshot/examples/data_preprocess/gsm8k.py'
    processed = output/'official-preprocessed'
    env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    subprocess.run([sys.executable, str(script), '--local_dataset_path', str(dataset),
                    '--local_save_dir', str(processed)], env=env, check=True)
    import pyarrow.parquet as pq
    manifest = {'dataset': 'openai/gsm8k', 'revision': '740312add88f781978c0658806c59bc2815b9866',
                'preprocessor_sha256': hashlib.sha256(script.read_bytes()).hexdigest(),
                'scope': 'Fresh fixed subset, not the unavailable historical inputs', 'splits': {}}
    for split in ('train', 'test'):
        table = pq.read_table(processed/(split+'.parquet'))
        if len(table) < args.rows:
            raise ValueError('Requested rows exceed input dataset')
        selected = output/(split+'.parquet')
        pq.write_table(table.slice(0, args.rows), selected)
        raw = args.raw_dir/(split+'.parquet')
        manifest['splits'][split] = dict(indices=list(range(args.rows)),
            raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
            selected_sha256=hashlib.sha256(selected.read_bytes()).hexdigest())
    (output/'inputs.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main()
