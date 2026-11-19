import os
import csv
import json
import numpy as np
import torch
from plyfile import PlyData

RAW_SCANS_ROOT = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/pla_raw/scans/scans')
LABEL_MAP_FILE = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/pla_raw/scans/scannetv2-labels.combined.tsv')
SPLIT_ROOT = os.path.expanduser('~/project_cpsc4900/cpsc4900_afo6/openscene/scannet_3d')
OUT_ROOT = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/pla_data_pointgroup')
OUT_SUFFIX = '_vh_clean_2.pth'   # matches the filenames in your current pla_data

IGNORE_LABEL = -100
# NYU40 ids of the 20 ScanNet benchmark classes, in benchmark order (wall=1 ... otherfurniture=39)
VALID_NYU40_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39]
STUFF_NYU40_IDS = {1, 2}  # wall, floor: PointGroup gives these no instance ids ("nostuff")

REMAPPER = np.full(150, IGNORE_LABEL, dtype=np.float64)
for class_idx, nyu40_id in enumerate(VALID_NYU40_IDS):
    REMAPPER[nyu40_id] = class_idx


def load_raw_to_nyu40(label_map_file):
    """raw_category -> nyu40id for every row of scannetv2-labels.combined.tsv (0 if it has none)."""
    mapping = {}
    with open(label_map_file) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            mapping[row['raw_category']] = int(row['nyu40id']) if row['nyu40id'] else 0
    return mapping


def read_mesh(scene_dir, scene_id):
    """Per-vertex xyz centered on the scene mean, and rgb rescaled to [-1, 1]."""
    vertex = PlyData.read(os.path.join(scene_dir, scene_id + '_vh_clean_2.ply'))['vertex']
    xyz = np.stack([vertex['x'], vertex['y'], vertex['z']], axis=1).astype(np.float64)
    rgb = np.stack([vertex['red'], vertex['green'], vertex['blue']], axis=1).astype(np.float64)
    xyz = np.ascontiguousarray(xyz - xyz.mean(0))
    rgb = np.ascontiguousarray(rgb) / 127.5 - 1
    return xyz, rgb


def read_semantic_labels(scene_dir, scene_id):
    """Per-vertex NYU40 labels remapped to the 20 benchmark classes (0-19), everything else IGNORE_LABEL."""
    vertex = PlyData.read(os.path.join(scene_dir, scene_id + '_vh_clean_2.labels.ply'))['vertex']
    nyu40 = np.asarray(vertex['label'], dtype=np.int64)
    return REMAPPER[nyu40]


def read_instance_labels(scene_dir, scene_id, sem_labels, raw_to_nyu40):
    """Per-vertex instance ids for every annotated object except wall/floor (PointGroup's 'nostuff')."""
    with open(os.path.join(scene_dir, scene_id + '_vh_clean_2.0.010000.segs.json')) as f:
        seg_indices = np.asarray(json.load(f)['segIndices'])
    with open(os.path.join(scene_dir, scene_id + '.aggregation.json')) as f:
        seg_groups = json.load(f)['segGroups']
    assert seg_indices.shape[0] == sem_labels.shape[0]

    instance_segids = []
    for group in seg_groups:
        assert group['label'] in raw_to_nyu40, 'unknown category: ' + group['label']
        if raw_to_nyu40[group['label']] not in STUFF_NYU40_IDS:
            instance_segids.append(group['segments'])

    # PointGroup special case: scene0217_00's aggregation file lists every object twice
    if scene_id == 'scene0217_00' and instance_segids[0] == instance_segids[len(instance_segids) // 2]:
        instance_segids = instance_segids[:len(instance_segids) // 2]

    all_segids = [s for segids in instance_segids for s in segids]
    assert len(np.unique(all_segids)) == len(all_segids)  # no segment belongs to two objects

    inst_labels = np.full(sem_labels.shape[0], IGNORE_LABEL, dtype=np.float64)
    for inst_id, segids in enumerate(instance_segids):
        point_mask = np.isin(seg_indices, segids)
        inst_labels[point_mask] = inst_id
        assert len(np.unique(sem_labels[point_mask])) == 1  # each object has exactly one semantic class
    return inst_labels


def preprocess_scene(scene_id, raw_to_nyu40):
    scene_dir = os.path.join(RAW_SCANS_ROOT, scene_id)
    xyz, rgb = read_mesh(scene_dir, scene_id)
    sem_labels = read_semantic_labels(scene_dir, scene_id)
    inst_labels = read_instance_labels(scene_dir, scene_id, sem_labels, raw_to_nyu40)
    assert sem_labels.shape[0] == xyz.shape[0] == inst_labels.shape[0]
    return xyz, rgb, sem_labels, inst_labels


def check_against_openscene(scene_id, split, xyz, sem_labels):
    """Same points (up to a shift) and same semantic labels as OpenScene's file for this scene?"""
    os_xyz, _, os_labels = torch.load(os.path.join(SPLIT_ROOT, split, scene_id + '_vh_clean_2.pth'))
    os_xyz = np.asarray(os_xyz, dtype=np.float64)
    os_labels = np.asarray(os_labels, dtype=np.int64)

    same_points = os_xyz.shape == xyz.shape and np.allclose(os_xyz - os_xyz.mean(0), xyz, atol=1e-4)

    ours = sem_labels.astype(np.int64)
    ours_valid = ours >= 0
    os_valid = (os_labels >= 0) & (os_labels < 20)
    same_labels = np.array_equal(ours_valid, os_valid) and np.array_equal(ours[ours_valid], os_labels[os_valid])
    return same_points, same_labels


raw_to_nyu40 = load_raw_to_nyu40(LABEL_MAP_FILE)

for split in ['train', 'val']:
    with open(os.path.join(SPLIT_ROOT, 'scannetv2_{}.txt'.format(split))) as f:
        scene_ids = [line.strip() for line in f if line.strip()]

    out_dir = os.path.join(OUT_ROOT, split)
    os.makedirs(out_dir, exist_ok=True)
    n_checked = n_mismatch = 0

    print('--- {} : {} scenes ---'.format(split, len(scene_ids)))
    for i, scene_id in enumerate(scene_ids):
        out_path = os.path.join(out_dir, scene_id + OUT_SUFFIX)
        if os.path.exists(out_path):
            continue

        xyz, rgb, sem_labels, inst_labels = preprocess_scene(scene_id, raw_to_nyu40)

        same_points, same_labels = check_against_openscene(scene_id, split, xyz, sem_labels)
        n_checked += 1
        if not (same_points and same_labels):
            n_mismatch += 1
            print('  MISMATCH vs OpenScene: {} points={} labels={}'.format(scene_id, same_points, same_labels))

        torch.save((xyz, rgb, sem_labels, inst_labels), out_path)

        if (i + 1) % 100 == 0:
            print('  {}: {}/{}'.format(split, i + 1, len(scene_ids)))

    print('{} done. checked {} scenes against OpenScene, {} mismatches.'.format(split, n_checked, n_mismatch))

print('\nALL SPLITS DONE')