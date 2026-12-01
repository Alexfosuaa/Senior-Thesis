"""
Check Mosaic3D on one ScanNet val scene: clean checkpoint load, logit shape,
finiteness and accuracy.
"""
import sys
from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'scripts' / 'teachers'))
from precompute_mosaic3d_logits import CFG_DIR, move_to_device
from mosaic3d_model import Mosaic3DModel
from paths import MOSAIC3D_CKPT_PATH, MOSAIC3D_SCANNET_DIR
from src.models.losses.clip_alignment_loss import CLIPAlignmentEval

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    wrapper = Mosaic3DModel(dataset_name='scannet', cfg_file=str(CFG_DIR),
                            model_restore_path=None, device=device)
    result = wrapper.restore_model(model_restore_path=str(MOSAIC3D_CKPT_PATH))
    assert not result.missing_keys and not result.unexpected_keys, result

    OmegaConf.set_struct(wrapper.config, False)
    wrapper.config.data.val_datasets[0].data_dir = str(MOSAIC3D_SCANNET_DIR)
    sample = hydra.utils.instantiate(wrapper.config.data.val_datasets[0])()[0]
    batch = move_to_device(hydra.utils.instantiate(wrapper.config.data.collate_fn)([sample]), device)

    eval_module = CLIPAlignmentEval(normalize_input=True, text_clip_path=None)
    eval_module.set_target_embedding(wrapper.get_text_features())
    with torch.no_grad():
        clip_feat = wrapper.forward(batch)['clip_feat']
        logits = eval_module.predict(clip_feat.float(), return_logit=True)

    assert logits.shape == (len(clip_feat), len(wrapper.class_names)), logits.shape
    assert torch.isfinite(logits).all(), 'non-finite logits'

    preds = logits.argmax(1)
    gt = torch.as_tensor(sample['segment']).to(device)
    # -1 marks unlabeled points in segment20.npy
    valid = gt >= 0
    print(f'class order: {wrapper.class_names}')
    print(f'points: {len(preds)}, distinct predicted classes: {preds.unique().numel()}')
    print(f'accuracy on labeled points: {(preds[valid] == gt[valid]).float().mean():.4f}')
    print('pass')

if __name__ == '__main__':
    main()