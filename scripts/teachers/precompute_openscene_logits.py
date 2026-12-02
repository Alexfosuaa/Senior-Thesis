"""
Precompute OpenScene (3D distilled) logits for ScanNet or Matterport3D scenes.

--repeats 1 is a single axis-aligned pass. --repeats 5 follows OpenScene's
evaluation: random rotation and scaling each pass, logits summed over passes.
The ScanNet-trained checkpoint is used for both datasets, so Matterport3D is a
transfer evaluation. Prompts are ScanNet's 20 classes by default;
--classes matterport21 prompts with Matterport3D's 21 classes.
"""
import argparse
import sys
from pathlib import Path

import MinkowskiEngine as ME
import numpy as np
import torch
from scipy.linalg import expm, norm

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / 'src' / 'segmentation'))
from openscene_model import OpenSceneModel
# Importable once openscene_model has put OpenScene on sys.path
from dataset.label_constants import MATTERPORT_LABELS_21
from src.paths import MATTERPORT_3D_DIR, PRECOMPUTED_ROOT, SCANNET_3D_DIR

CONFIG_PATH = REPO_ROOT / 'external_src/segmentation/openscene/config/scannet/ours_openseg_pretrained.yaml'
# Augmentation bounds from OpenScene's Voxelizer (dataset/voxelizer.py)
ROTATION_BOUND = ((-np.pi / 64, np.pi / 64), (-np.pi / 64, np.pi / 64), (-np.pi, np.pi))
SCALE_BOUND = (0.9, 1.1)

def sample_transformation(voxel_size):
    '''
    Voxelizer.get_transformation_matrix(): isotropic scale (including
    1 / voxel_size), then three per-axis rotations multiplied in random order.
    '''
    scale = np.eye(4)
    np.fill_diagonal(scale[:3, :3], (1.0 / voxel_size) * np.random.uniform(*SCALE_BOUND))
    rotations = []
    for axis, bound in zip(np.eye(3), ROTATION_BOUND):
        r = np.eye(4)
        r[:3, :3] = expm(np.cross(np.eye(3), axis / norm(axis) * np.random.uniform(*bound)))
        rotations.append(r)
    np.random.shuffle(rotations)
    return rotations[0] @ rotations[1] @ rotations[2] @ scale

def voxelize(coords, voxel_size, augment):
    if not augment:
        return np.floor(coords / voxel_size)
    homo = np.concatenate([coords, np.ones((len(coords), 1))], axis=1)
    vox = np.floor(homo @ sample_transformation(voxel_size).T[:, :3])
    return np.floor(vox - vox.min(0))

@torch.no_grad()
def scene_logits(model, coords, text_features, voxel_size, device, augment):
    unique_coords, unique_map, inverse_map = ME.utils.sparse_quantize(
        voxelize(coords, voxel_size, augment), return_index=True, return_inverse=True)
    # The 3D distilled model takes constant input features
    feats = torch.ones((len(unique_map), 3), dtype=torch.float32)
    sinput = ME.SparseTensor(feats, coordinates=ME.utils.batched_coordinates([unique_coords]), device=device)
    logits = model.forward(sinput).float() @ text_features.float().t()
    return logits[inverse_map].cpu()

def scene_files(dataset, split):
    '''
    (output name, input path) for every scene in a split.
    '''
    if dataset == 'scannet':
        with open(SCANNET_3D_DIR / f'scannetv2_{split}.txt') as f:
            names = [line.strip() for line in f if line.strip()]
        return [(f'{n}_vh_clean_2', SCANNET_3D_DIR / split / f'{n}_vh_clean_2.pth') for n in names]
    return [(p.stem, p) for p in sorted((MATTERPORT_3D_DIR / split).glob('*.pth'))]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['scannet', 'matterport'], default='scannet')
    p.add_argument('--splits', nargs='+', help='default: train val for ScanNet, test for Matterport3D')
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--classes', choices=['scannet20', 'matterport21'], default='scannet20',
                   help='class names used as text prompts')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    np.random.seed(args.seed)

    splits = args.splits or (['train', 'val'] if args.dataset == 'scannet' else ['test'])
    out_name = 'openscene' if args.repeats == 1 else f'openscene_repeat{args.repeats}'
    if args.dataset == 'matterport':
        out_name += '_matterport'
    if args.classes == 'matterport21':
        out_name += '21'
    out_root = PRECOMPUTED_ROOT / out_name

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = OpenSceneModel(dataset_name='scannet', config_path=str(CONFIG_PATH),
                           model_restore_path=None, device=device)
    print(f'model: {model.config.model_path}')
    voxel_size = model.config.voxel_size
    # Open vocabulary: the same checkpoint scores any class list
    if args.classes == 'matterport21':
        # extract_text_feature turns the last prompt into a bare "other" (its
        # ScanNet rule), so put "other" last and then restore Matterport's order
        order = list(range(19)) + [20, 19]
        text_features = model.get_text_features([MATTERPORT_LABELS_21[i] for i in order])[order]
    else:
        text_features = model.get_text_features()
    print(f'prompts: {len(text_features)} classes')

    for split in splits:
        scenes = scene_files(args.dataset, split)
        out_dir = out_root / split
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f'{split}: {len(scenes)} scenes -> {out_dir}')

        for i, (name, scene_path) in enumerate(scenes, 1):
            out_path = out_dir / f'{name}.pt'
            if out_path.exists():
                continue
            if not scene_path.exists():
                print(f'  missing: {scene_path}')
                continue

            coords = np.asarray(torch.load(scene_path, map_location='cpu')[0])
            logits = sum(scene_logits(model, coords, text_features, voxel_size, device, args.repeats > 1)
                         for _ in range(args.repeats))
            assert len(logits) == len(coords)
            torch.save(logits, out_path)
            if i % 100 == 0:
                print(f'  {i}/{len(scenes)}')

if __name__ == '__main__':
    main()