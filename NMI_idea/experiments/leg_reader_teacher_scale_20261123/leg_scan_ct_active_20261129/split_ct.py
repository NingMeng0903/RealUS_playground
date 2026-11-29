"""Reproduce the CT parent allocation before rendering any simulator observations."""
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = (HERE.parent / 'leg_scan_segment_risk_repair_20261127' / 'topology_review_20261128'
          / 'longitudinal_junction_gt_20261128' / 'junction_geometry.npz')


def manifest():
    with np.load(SOURCE, allow_pickle=False) as scene:
        parents = scene['parent_seeds']
        seeds = scene['seeds']
        weights = scene['source_weights']
    # Independent of the anatomy, observations and labels of any held-out layout.
    def order(key):
        return hashlib.sha256(f'ct-active-v1-group-20261129|{key}'.encode()).digest()
    groups = sorted(set(map(int, parents)), key=order)
    split_sizes = {'train': 40, 'tune': 8, 'calibration': 16, 'validate': 14, 'stress_test': 10}
    if len(groups) != sum(split_sizes.values()) or len(np.unique(seeds)) != len(seeds):
        raise ValueError('Geometry population changed')
    start = 0
    out = {}
    for key, size in split_sizes.items():
        out[key] = sorted(groups[start:start + size])
        start += size
    # Siblings of an inherited reference must not cross even if they have different leaf seeds.
    src = {}
    for parent, row in zip(parents, weights):
        hashed = hashlib.sha256(np.asarray(row, dtype='<f8').tobytes()).hexdigest()
        if hashed in src and src[hashed] != parent:
            raise ValueError('Duplicate source-weight fingerprint across parent groups')
        src[hashed] = int(parent)
    out['case_seeds_by_parent'] = {str(g): sorted(map(int, seeds[parents == g])) for g in sorted(groups)}
    out['geometry_sha256'] = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    return out


if __name__ == '__main__':
    path = HERE / 'split_manifest.json'
    value = manifest()
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError('Refusing to replace an existing allocation')
    path.write_text(json.dumps(value, indent=2) + '\n')
