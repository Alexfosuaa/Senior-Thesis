"""
Preprocess ScanNet into PointGroup format for RegionPLC.

Port of PointGroup's prepare_data_inst.py. Each scene is checked against
OpenScene's preprocessed copy; existing outputs are skipped.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.paths import PLA_SCENES_DIR, SCANNET_3D_DIR, SCANNET_RAW_DIR  # noqa: E402

RAW_SCANS_ROOT = SCANNET_RAW_DIR / 'scans'
LABEL_MAP_FILE = SCANNET_RAW_DIR / 'scannetv2-labels.combined.tsv'
SCENE_SUFFIX = '_vh_clean_2.pth'
SPLITS = ('train', 'val')

IGNORE_LABEL = -100
NUM_CLASSES = 20
VALID_NYU40_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39]
STUFF_NYU40_IDS = {1, 2}  # wall, floor

# float64 to match PointGroup's output
REMAPPER = np.full(150, IGNORE_LABEL, dtype=np.float64)
REMAPPER[VALID_NYU40_IDS] = np.arange(len(VALID_NYU40_IDS))


def load_raw_to_nyu40(label_map_file):
    with open(label_map_file) as f:
        return {row['raw_category']: int(row['nyu40id']) if row['nyu40id'] else 0
                for row in csv.DictReader(f, delimiter='\t')}

def read_mesh(scene_dir, scene_id):
    vertex = PlyData.read(str(scene_dir / f'{scene_id}_vh_clean_2.ply'))['vertex']
    xyz = np.stack([vertex['x'], vertex['y'], vertex['z']], axis=1).astype(np.float64)
    rgb = np.stack([vertex['red'], vertex['green'], vertex['blue']], axis=1).astype(np.float64)
    xyz = np.ascontiguousarray(xyz - xyz.mean(0))
    rgb = np.ascontiguousarray(rgb) / 127.5 - 1
    return xyz, rgb

def read_semantic_labels(scene_dir, scene_id):
    vertex = PlyData.read(str(scene_dir / f'{scene_id}_vh_clean_2.labels.ply'))['vertex']
    return REMAPPER[np.asarray(vertex['label'], dtype=np.int64)]

def read_instance_labels(scene_dir, scene_id, sem_labels, raw_to_nyu40):
    with open(scene_dir / f'{scene_id}_vh_clean_2.0.010000.segs.json') as f:
        seg_indices = np.asarray(json.load(f)['segIndices'])
    with open(scene_dir / f'{scene_id}.aggregation.json') as f:
        seg_groups = json.load(f)['segGroups']
    assert len(seg_indices) == len(sem_labels), scene_id

    instance_segids = []
    for group in seg_groups:
        assert group['label'] in raw_to_nyu40, f"{scene_id}: unknown category {group['label']!r}"
        if raw_to_nyu40[group['label']] not in STUFF_NYU40_IDS:
            instance_segids.append(group['segments'])

    # scene0217_00 lists every object twice
    half = len(instance_segids) // 2
    if scene_id == 'scene0217_00' and instance_segids[0] == instance_segids[half]:
        instance_segids = instance_segids[:half]

    all_segids = [s for segids in instance_segids for s in segids]
    assert len(set(all_segids)) == len(all_segids), scene_id

    inst_labels = np.full(len(sem_labels), IGNORE_LABEL, dtype=np.float64)
    for inst_id, segids in enumerate(instance_segids):
        mask = np.isin(seg_indices, segids)
        inst_labels[mask] = inst_id
        assert len(np.unique(sem_labels[mask])) == 1, f'{scene_id}: instance {inst_id}'
    return inst_labels

def preprocess_scene(scene_id, raw_to_nyu40):
    scene_dir = RAW_SCANS_ROOT / scene_id
    xyz, rgb = read_mesh(scene_dir, scene_id)
    sem_labels = read_semantic_labels(scene_dir, scene_id)
    inst_labels = read_instance_labels(scene_dir, scene_id, sem_labels, raw_to_nyu40)
    return xyz, rgb, sem_labels, inst_labels

def matches_openscene(scene_id, split, xyz, sem_labels):
    """Return (same points up to translation, same semantic labels)."""
    ref_xyz, _, ref_labels = torch.load(SCANNET_3D_DIR / split / f'{scene_id}{SCENE_SUFFIX}')
    ref_xyz = np.asarray(ref_xyz, dtype=np.float64)
    ref_labels = np.asarray(ref_labels, dtype=np.int64)

    same_points = (ref_xyz.shape == xyz.shape
                   and np.allclose(ref_xyz - ref_xyz.mean(0), xyz, atol=1e-4))

    labels = sem_labels.astype(np.int64)
    valid = labels >= 0
    ref_valid = (ref_labels >= 0) & (ref_labels < NUM_CLASSES)
    same_labels = (np.array_equal(valid, ref_valid)
                   and np.array_equal(labels[valid], ref_labels[ref_valid]))
    return same_points, same_labels

def process_split(split, raw_to_nyu40):
    with open(SCANNET_3D_DIR / f'scannetv2_{split}.txt') as f:
        scene_ids = [line.strip() for line in f if line.strip()]

    out_dir = PLA_SCENES_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)
    n_checked = n_mismatch = 0
    print(f'{split}: {len(scene_ids)} scenes')

    for i, scene_id in enumerate(scene_ids, start=1):
        out_path = out_dir / f'{scene_id}{SCENE_SUFFIX}'
        if out_path.exists():
            continue

        xyz, rgb, sem_labels, inst_labels = preprocess_scene(scene_id, raw_to_nyu40)
        same_points, same_labels = matches_openscene(scene_id, split, xyz, sem_labels)
        n_checked += 1
        if not (same_points and same_labels):
            n_mismatch += 1
            print(f'  mismatch: {scene_id} points={same_points} labels={same_labels}')

        torch.save((xyz, rgb, sem_labels, inst_labels), out_path)
        if i % 100 == 0:
            print(f'  {i}/{len(scene_ids)}')

    print(f'{split}: {n_checked} checked, {n_mismatch} mismatches')

def main():
    raw_to_nyu40 = load_raw_to_nyu40(LABEL_MAP_FILE)
    for split in SPLITS:
        process_split(split, raw_to_nyu40)

if __name__ == '__main__':
    main()