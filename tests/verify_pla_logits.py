"""
Check RegionPLC on one ScanNet val scene: centered input, active binary-head
calibration, point alignment with OpenScene's ground truth, and accuracy.
"""
import logging
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / 'src' / 'segmentation'))
from pla_model import PLAModel
from pcseg.datasets import build_dataloader
from src.paths import PLA_SCENES_DIR, REGIONPLC_CKPT_PATH, SCANNET_3D_DIR

CFG_FILE = 'cfgs/scannet_models/spconv_clip_base15_caption_adamw.yaml'

def main():
    logger = logging.getLogger('verify_pla')
    logger.setLevel(logging.INFO)
    logger.addHandler(logging.StreamHandler())

    pla = PLAModel(dataset_name='scannet', cfg_file=CFG_FILE,
                   model_restore_path=str(REGIONPLC_CKPT_PATH), device=torch.device('cuda'))
    pla.config.DATA_CONFIG.DATA_PATH = str(PLA_SCENES_DIR)
    pla.config.DATA_CONFIG.DATA_SPLIT.test = 'val'
    _, loader, _ = build_dataloader(
        dataset_cfg=pla.config.DATA_CONFIG, class_names=pla.config.CLASS_NAMES,
        batch_size=1, dist=False, workers=0, logger=logger, training=False)

    batch_dict = next(iter(loader))
    scene_name = batch_dict['scene_name'][0]
    xyz_mean = torch.as_tensor(batch_dict['points_xyz']).float().mean(0)

    with torch.no_grad():
        ret_dict = pla.forward(batch_dict)
    scores, preds = ret_dict['seg_scores'], ret_dict['seg_preds']
    assert torch.isfinite(scores).all(), 'non-finite scores'

    n_diff = (scores.argmax(1) != preds).sum().item()
    assert n_diff > 0, 'calibrated and raw predictions are identical; calibration is off'

    _, _, gt = torch.load(SCANNET_3D_DIR / 'val' / f'{scene_name}.pth', map_location='cpu')
    gt = torch.as_tensor(gt).long().to(preds.device)
    assert len(gt) == len(preds), 'point count differs from ground truth'
    valid = gt != 255

    print(f'scene: {scene_name}')
    print(f'mean xyz (PointGroup centering, should be ~0): {[round(v, 4) for v in xyz_mean.tolist()]}')
    print(f'calibrated vs raw argmax: {n_diff}/{len(preds)} points differ ({100 * n_diff / len(preds):.2f}%)')
    print(f'accuracy on labeled points: {(preds[valid] == gt[valid]).float().mean():.4f}')
    print('pass')

if __name__ == '__main__':
    main()