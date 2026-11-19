import os, sys
import logging
import torch

sys.path.insert(0, os.path.join('src', 'segmentation'))

from pla_model import PLAModel
from pcseg.datasets import build_dataloader

logger = logging.getLogger('verify_pla')
logger.setLevel(logging.INFO)
if not logger.handlers:
    logger.addHandler(logging.StreamHandler())

CFG_FILE = 'cfgs/scannet_models/spconv_clip_base15_caption_adamw.yaml'
CKPT_PATH = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/pla_ckpts/b15_707.pth')
DATA_PATH = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/pla_data_pointgroup')
OPENSCENE_RAW_ROOT = os.path.expanduser('~/project_cpsc4900/cpsc4900_afo6/openscene/scannet_3d')
DEVICE = torch.device('cuda')

print('--- building PLAModel ---')
pla = PLAModel(
    dataset_name='scannet',
    cfg_file=CFG_FILE,
    model_restore_path=CKPT_PATH,
    device=DEVICE)

print('class_names:', pla.config.CLASS_NAMES)

pla.config.DATA_CONFIG.DATA_PATH = DATA_PATH
pla.config.DATA_CONFIG.DATA_SPLIT.test = 'val'

test_set, test_loader, sampler = build_dataloader(
    dataset_cfg=pla.config.DATA_CONFIG,
    class_names=pla.config.CLASS_NAMES,
    batch_size=1,
    dist=False,
    workers=0,
    logger=logger,
    training=False,
)
print('dataset size:', len(test_set))

batch_dict = next(iter(test_loader))
scene_name = batch_dict['scene_name'][0]
print('scene:', scene_name)

# The data should be centered (PointGroup preprocessing), so the mean xyz should be near 0.
xyz_mean = torch.as_tensor(batch_dict['points_xyz']).float().mean(0)
print('mean xyz (should be ~0 for centered data):', [round(v, 4) for v in xyz_mean.tolist()])

with torch.no_grad():
    ret_dict = pla.forward(batch_dict)

print('ret_dict keys:', list(ret_dict.keys()))
for k, v in ret_dict.items():
    if torch.is_tensor(v):
        print(k, v.shape)

seg_scores = ret_dict['seg_scores']   # raw, uncorrected scores
seg_preds = ret_dict['seg_preds']     # corrected prediction (binary-head calibration)

print('\n--- sample output check ---')
print('seg_scores for point 0:', seg_scores[0].tolist())
print('seg_scores min/max/mean:', seg_scores.min().item(), seg_scores.max().item(), seg_scores.mean().item())
print('any NaN:', torch.isnan(seg_scores).any().item())
print('any Inf:', torch.isinf(seg_scores).any().item())
print('predicted classes, first 20 points:', seg_preds[:20].tolist())
print('number of distinct predicted classes:', len(torch.unique(seg_preds)))

naive_preds = seg_scores.argmax(dim=1)
num_diff = (naive_preds != seg_preds).sum().item()
print(f'corrected vs naive argmax: {num_diff}/{seg_preds.numel()} points differ '
      f'({100 * num_diff / seg_preds.numel():.2f}%, should be well above 0 if calibration is on)')

# Ground truth for this same scene, from OpenScene's files (255 = unlabeled)
gt_path = os.path.join(OPENSCENE_RAW_ROOT, 'val', scene_name + '.pth')
_, _, gt_labels = torch.load(gt_path, map_location='cpu')
gt_labels = torch.as_tensor(gt_labels).long().to(DEVICE)
assert gt_labels.shape[0] == seg_preds.shape[0], 'point count mismatch between PLA output and ground truth'

valid_mask = gt_labels != 255

print('\n--- ground truth comparison ---')
print('num valid (labeled) points:', valid_mask.sum().item(), '/', gt_labels.shape[0])

correct = (seg_preds[valid_mask] == gt_labels[valid_mask]).sum().item()
total = valid_mask.sum().item()
accuracy = correct / total if total > 0 else float('nan')
print('per-point accuracy (labeled points only): {:.4f}'.format(accuracy))

print('unique ground-truth classes present:', torch.unique(gt_labels[valid_mask]).tolist())
print('unique predicted classes:', torch.unique(seg_preds).tolist())