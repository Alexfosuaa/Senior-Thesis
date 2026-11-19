import os, sys
import logging
import torch

REPO_ROOT = os.getcwd()
sys.path.insert(0, os.path.join(REPO_ROOT, 'src', 'segmentation'))

from pla_model import PLAModel
from pcseg.datasets import build_dataloader

logger = logging.getLogger('precompute_pla')
logger.setLevel(logging.INFO)
if not logger.handlers:
    logger.addHandler(logging.StreamHandler())

CFG_FILE = 'cfgs/scannet_models/spconv_clip_base15_caption_adamw.yaml'
CKPT_PATH = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/pla_ckpts/b15_707.pth')
DEVICE = torch.device('cuda')

OUT_ROOT = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/precomputed_logits/pla_pg')
PREDS_OUT_ROOT = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/precomputed_logits/pla_pg_preds')
CALIB_OUT_ROOT = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/precomputed_logits/pla_pg_calib')

print('--- building PLAModel ---')
pla = PLAModel(dataset_name='scannet', cfg_file=CFG_FILE, model_restore_path=CKPT_PATH, device=DEVICE)
pla.config.DATA_CONFIG.DATA_PATH = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/pla_data_pointgroup')

head = pla.model.task_head
print('base classes: ', head.base_class_idx)
print('novel classes:', head.novel_class_idx)


def calibrated_log_probs(head, batch_dict, seg_scores):
    """Same math as TextSegHead.correct_seg_pred_with_binary_pred, but returns the
    calibrated class probabilities (as logs) instead of only the argmax."""
    binary_scores = batch_dict['binary_ret_dict']['binary_scores']   # [N, 1]

    # Softmax within the base group and within the novel group, separately
    probs = torch.zeros_like(seg_scores)
    probs[:, head.base_class_idx] = seg_scores[:, head.base_class_idx].softmax(dim=-1)
    probs[:, head.novel_class_idx] = seg_scores[:, head.novel_class_idx].softmax(dim=-1)

    # Weight base classes by P(base) and novel classes by P(novel) = 1 - P(base)
    weights = torch.sigmoid(binary_scores).repeat(1, seg_scores.shape[-1])
    weights[:, head.novel_class_idx] = 1 - weights[:, head.novel_class_idx]
    probs = probs * weights
    probs = probs / probs.sum(-1, keepdim=True)

    # Logs so the loss can treat them like logits; otherfurniture has probability 0, hence the floor
    return torch.log(probs + 1e-8)


def compute_scene_outputs(pla, batch_dict):
    """Run one scene's batch through PLA.

    Return(s):
        seg_scores : torch.Tensor[float32, N x 20]
            raw per-class scores, before the binary-head calibration
        seg_preds : torch.Tensor[int64, N]
            PLA's corrected discrete prediction (binary-head-adjusted), used for
            reproducibility evaluation against their published numbers
        calib : torch.Tensor[float32, N x 20]
            log of the calibrated class probabilities, used as the soft
            distillation target
    """
    with torch.no_grad():
        ret_dict = pla.forward(batch_dict)
        seg_scores = ret_dict['seg_scores']
        seg_preds = ret_dict['seg_preds']
        calib = calibrated_log_probs(head, batch_dict, seg_scores)
    return seg_scores.detach().cpu(), seg_preds.detach().cpu(), calib.detach().cpu()


for split in ['train', 'val']:
    out_dir = os.path.join(OUT_ROOT, split)
    preds_out_dir = os.path.join(PREDS_OUT_ROOT, split)
    calib_out_dir = os.path.join(CALIB_OUT_ROOT, split)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(preds_out_dir, exist_ok=True)
    os.makedirs(calib_out_dir, exist_ok=True)

    pla.config.DATA_CONFIG.DATA_SPLIT.test = split

    test_set, test_loader, _ = build_dataloader(
        dataset_cfg=pla.config.DATA_CONFIG, class_names=pla.config.CLASS_NAMES,
        batch_size=1, dist=False, workers=0, logger=logger, training=False
    )
    print('--- {} : {} scenes ---'.format(split, len(test_set)))

    n_mismatch_scenes = 0
    for i, batch_dict in enumerate(test_loader):
        if i == 0:
            print('batch_dict keys:', list(batch_dict.keys()))

        scene_id = batch_dict['scene_name'][0]
        out_path = os.path.join(out_dir, scene_id + '.pt')
        preds_out_path = os.path.join(preds_out_dir, scene_id + '.pt')
        calib_out_path = os.path.join(calib_out_dir, scene_id + '.pt')
        if os.path.exists(out_path) and os.path.exists(preds_out_path) and os.path.exists(calib_out_path):
            continue

        scores, preds, calib = compute_scene_outputs(pla, batch_dict)

        # Sanity check: the calibrated scores must pick the same class as PLA's own correction
        if not torch.equal(calib.argmax(dim=1), preds):
            n_mismatch_scenes += 1
            n_diff = (calib.argmax(dim=1) != preds).sum().item()
            print('  MISMATCH {}: {} points differ from seg_preds'.format(scene_id, n_diff))

        torch.save(scores, out_path)
        torch.save(preds, preds_out_path)
        torch.save(calib, calib_out_path)

        if (i + 1) % 100 == 0:
            print('  {}: {}/{}'.format(split, i + 1, len(test_set)))

    print('{} done. scenes where calibrated argmax != seg_preds: {}'.format(split, n_mismatch_scenes))

print('\nALL SPLITS DONE')