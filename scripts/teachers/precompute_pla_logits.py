"""
Precompute OpenScene (3D distilled) logits for every ScanNet train/val scene.

--repeats 1 is a single axis-aligned pass. --repeats 5 follows OpenScene's
evaluation: random rotation and scaling each pass, logits summed over passes.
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
from src.paths import PRECOMPUTED_ROOT, SCANNET_3D_DIR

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

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    np.random.seed(args.seed)

    out_root = PRECOMPUTED_ROOT / ('openscene' if args.repeats == 1 else f'openscene_repeat{args.repeats}')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = OpenSceneModel(dataset_name='scannet', config_path=str(CONFIG_PATH),
                           model_restore_path=None, device=device)
    print(f'model: {model.config.model_path}')
    voxel_size = model.config.voxel_size
    text_features = model.get_text_features()

    for split in ('train', 'val'):
        with open(SCANNET_3D_DIR / f'scannetv2_{split}.txt') as f:
            scene_ids = [line.strip() for line in f if line.strip()]
        out_dir = out_root / split
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f'{split}: {len(scene_ids)} scenes')

        for i, scene_id in enumerate(scene_ids, 1):
            out_path = out_dir / f'{scene_id}_vh_clean_2.pt'
            scene_path = SCANNET_3D_DIR / split / f'{scene_id}_vh_clean_2.pth'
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
                print(f'  {i}/{len(scene_ids)}')

if __name__ == '__main__':
    main()