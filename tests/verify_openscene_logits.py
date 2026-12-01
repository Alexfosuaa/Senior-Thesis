"""
Check OpenScene logits on one ScanNet val scene: shape, finiteness and accuracy.
"""
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'scripts' / 'teachers'))
from precompute_openscene_logits import CONFIG_PATH, scene_logits
from openscene_model import OpenSceneModel
from src.paths import SCANNET_3D_DIR

SCENE = 'scene0011_00'

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = OpenSceneModel(dataset_name='scannet', config_path=str(CONFIG_PATH),
                           model_restore_path=None, device=device)
    coords, _, labels = torch.load(SCANNET_3D_DIR / 'val' / f'{SCENE}_vh_clean_2.pth', map_location='cpu')
    coords = np.asarray(coords)
    logits = scene_logits(model, coords, model.get_text_features(), model.config.voxel_size,
                          device, augment=False)

    assert logits.shape == (len(coords), 20), logits.shape
    assert torch.isfinite(logits).all(), 'non-finite logits'

    preds = logits.argmax(1)
    labels = torch.as_tensor(np.asarray(labels)).long()
    valid = labels != 255
    print(f'class order: {model.class_names}')
    print(f'points: {len(coords)}, distinct predicted classes: {preds.unique().numel()}')
    print(f'accuracy on labeled points: {(preds[valid] == labels[valid]).float().mean():.4f}')
    print('pass')

if __name__ == '__main__':
    main()