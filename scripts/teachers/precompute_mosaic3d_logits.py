"""
Precompute Mosaic3D (spunet34c) logits for every ScanNet train/val scene.
"""
import copy
import sys
from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / 'src' / 'segmentation'))
# Mosaic3D has its own top-level `src` package, so this repo's src/ is added at
# the end of sys.path and paths is imported as a top-level module.
sys.path.append(str(REPO_ROOT / 'src'))
from mosaic3d_model import Mosaic3DModel
from paths import MOSAIC3D_CKPT_PATH, MOSAIC3D_SCANNET_DIR, PRECOMPUTED_ROOT
from src.models.losses.clip_alignment_loss import CLIPAlignmentEval

CFG_DIR = REPO_ROOT / 'external_src' / 'segmentation' / 'mosaic3d' / 'configs'

def move_to_device(x, device):
    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, dict):
        return {k: move_to_device(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(move_to_device(v, device) for v in x)
    return x

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    wrapper = Mosaic3DModel(dataset_name='scannet', cfg_file=str(CFG_DIR),
                            model_restore_path=str(MOSAIC3D_CKPT_PATH), device=device)
    OmegaConf.set_struct(wrapper.config, False)
    collate_fn = hydra.utils.instantiate(wrapper.config.data.collate_fn)

    # Cosine scores. Per-point scaling changes neither the argmax nor the
    # per-point standardized distillation target.
    eval_module = CLIPAlignmentEval(normalize_input=True, text_clip_path=None)
    eval_module.set_target_embedding(wrapper.get_text_features())

    for split in ('train', 'val'):
        out_dir = PRECOMPUTED_ROOT / 'mosaic3d' / split
        out_dir.mkdir(parents=True, exist_ok=True)

        # val_datasets[0] is deterministic; the train config mixes three datasets
        # with random augmentation and SphereCrop
        dataset_cfg = copy.deepcopy(wrapper.config.data.val_datasets[0])
        OmegaConf.set_struct(dataset_cfg, False)
        dataset_cfg.data_dir = str(MOSAIC3D_SCANNET_DIR)
        dataset_cfg.split = split
        dataset = hydra.utils.instantiate(dataset_cfg)()
        print(f'{split}: {len(dataset)} scenes')

        for i in range(len(dataset)):
            out_path = out_dir / f'{dataset.scene_names[i]}.pt'
            if out_path.exists():
                continue
            batch = move_to_device(collate_fn([dataset[i]]), device)
            with torch.no_grad():
                clip_feat = wrapper.forward(batch)['clip_feat']
                logits = eval_module.predict(clip_feat.float(), return_logit=True)
            torch.save(logits.cpu(), out_path)
            if (i + 1) % 100 == 0:
                print(f'  {i + 1}/{len(dataset)}')

if __name__ == '__main__':
    main()