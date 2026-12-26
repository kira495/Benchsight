#!/usr/bin/env python3
"""Verify the prepared frozen encoder and offline long-text/cache behavior."""
import argparse
from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

import numpy as np
import torch
from benchsight.rasch_study import write_json
from benchsight.semantic import SemanticBlock, SemanticConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--encoder-path', type=Path, default=ROOT/'artifacts/models/multilingual-e5-small')
    args = parser.parse_args()
    manifest = json.loads((args.encoder_path/'encoder_manifest.json').read_text())
    for name, expected in manifest['files'].items():
        assert hashlib.sha256((args.encoder_path/name).read_bytes()).hexdigest() == expected, f'Encoder asset changed: {name}'
    config = SemanticConfig(**{field.name: manifest[field.name] for field in fields(SemanticConfig)})
    torch.set_num_threads(1)
    block = SemanticBlock(config)
    short = 'Write a Python function that computes the sum of two integers.'
    long = 'Implement a robust parser.\n' + 'def parse(value):\n    return value.strip()\n'*4000 + '\nAdd tests for malformed input and Unicode.'
    records = [{'item_content': short}, {'item_content': long}, {'item_content': short}]
    start = perf_counter()
    encoded = block.encode(records).matrix.toarray()
    seconds = perf_counter()-start
    assert encoded.shape == (2, 1152)
    assert np.isfinite(encoded).all()
    assert np.allclose(np.linalg.norm(encoded, axis=1), 1., atol=1e-6)
    cached = SemanticBlock(config)
    repeated = cached.encode(records).matrix.toarray()
    assert cached._model is None, 'Cached text should not reload the encoder'
    assert np.array_equal(encoded, repeated)
    result = {'verified': True, 'model_id': manifest['model_id'], 'revision': config.revision,
              'asset_files_checked': len(manifest['files']), 'torch_version': torch.__version__,
              'embedding_dimension': 1152, 'long_text_characters': len(long),
              'offline_encode_seconds': seconds, 'cache_exact': True}
    write_json(args.encoder_path/'encoder_verification.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
