"""
Precompute Mosaic3D (spunet34c) logits for ScanNet or Matterport3D scenes.

Both datasets use ScanNet's validation transforms, including the ScanNet
condition of the multi-dataset model, so Matterport3D is a transfer
evaluation. Prompts are ScanNet's 20 classes by default; --classes
matterport21 prompts with Matterport3D's 21 classes.
"""
import argparse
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
from paths import MOSAIC3D_CKPT_PATH, MOSAIC3D_MATTERPORT_DIR, MOSAIC3D_SCANNET_DIR, PRECOMPUTED_ROOT
from src.data.metadata.matterport3d import CLASS_LABELS_21
from src.models.losses.clip_alignment_loss import CLIPAlignmentEval

MOSAIC3D_ROOT = REPO_ROOT / 'external_src' / 'segmentation' / 'mosaic3d'
CFG_DIR = MOSAIC3D_ROOT / 'configs'
SPLIT_FILE_DIR = MOSAIC3D_ROOT / 'src' / 'data' / 'metadata' / 'split_files'
MATTERPORT_DATASET = 'src.data.matterport3d.dataset.Matterport3DDataset'

def move_to_device(x, device):
    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, dict):
        return {k: move_to_device(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(move_to_device(v, device) for v in x)
    return x

def write_matterport_split(split):
    '''
    Mosaic3D loads data_dir/<name> for each name in
    split_files/<data_dir name>_<split>.txt. Pointcept keeps regions under
    data_dir/<split>/, so the names carry the split prefix.
    '''
    regions = sorted(d.name for d in (MOSAIC3D_MATTERPORT_DIR / split).iterdir() if d.is_dir())
    split_file = SPLIT_FILE_DIR / f'{MOSAIC3D_MATTERPORT_DIR.name}_{split}.txt'
    split_file.write_text(''.join(f'{split}/{r}\n' for r in regions))

def build_dataset(config, dataset, split):
    '''
    ScanNet's validation dataset config, pointed at the requested data.
    val_datasets[0] is deterministic; the train config mixes three datasets
    with random augmentation and SphereCrop.
    '''
    dataset_cfg = copy.deepcopy(config.data.val_datasets[0])
    OmegaConf.set_struct(dataset_cfg, False)
    if dataset == 'scannet':
        dataset_cfg.data_dir = str(MOSAIC3D_SCANNET_DIR)
    else:
        write_matterport_split(split)
        dataset_cfg._target_ = MATTERPORT_DATASET
        dataset_cfg.data_dir = str(MOSAIC3D_MATTERPORT_DIR)
    dataset_cfg.split = split
    return hydra.utils.instantiate(dataset_cfg)()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['scannet', 'matterport'], default='scannet')
    p.add_argument('--splits', nargs='+', help='default: train val for ScanNet, test for Matterport3D')
    p.add_argument('--classes', choices=['scannet20', 'matterport21'], default='scannet20',
                   help='class names used as text prompts')
    args = p.parse_args()

    splits = args.splits or (['train', 'val'] if args.dataset == 'scannet' else ['test'])
    out_name = 'mosaic3d'
    if args.dataset == 'matterport':
        out_name += '_matterport'
    if args.classes == 'matterport21':
        out_name += '21'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    wrapper = Mosaic3DModel(dataset_name='scannet', cfg_file=str(CFG_DIR),
                            model_restore_path=str(MOSAIC3D_CKPT_PATH), device=device)
    OmegaConf.set_struct(wrapper.config, False)
    collate_fn = hydra.utils.instantiate(wrapper.config.data.collate_fn)

    # Cosine scores. Per-point scaling changes neither the argmax nor the
    # per-point standardized distillation target.
    class_names = list(CLASS_LABELS_21) if args.classes == 'matterport21' else None
    text_features = wrapper.get_text_features(class_names)
    eval_module = CLIPAlignmentEval(normalize_input=True, text_clip_path=None)
    eval_module.set_target_embedding(text_features)
    print(f'prompts: {len(text_features)} classes')

    for split in splits:
        out_dir = PRECOMPUTED_ROOT / out_name / split
        out_dir.mkdir(parents=True, exist_ok=True)
        dataset = build_dataset(wrapper.config, args.dataset, split)
        print(f'{split}: {len(dataset)} scenes -> {out_dir}')

        for i in range(len(dataset)):
            # Matterport3D names carry a split prefix; outputs use the region name
            out_path = out_dir / f'{Path(dataset.scene_names[i]).name}.pt'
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