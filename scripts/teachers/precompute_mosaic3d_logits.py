"""
Precompute Mosaic3D teacher logits for every ScanNet train/val scene.
"""

import os, sys
import copy
import torch
import hydra
from omegaconf import OmegaConf

REPO_ROOT = os.getcwd()
sys.path.insert(0, os.path.join(REPO_ROOT, 'src', 'segmentation'))

from mosaic3d_model import Mosaic3DModel
from src.models.losses.clip_alignment_loss import CLIPAlignmentEval

CFG_DIR = os.path.join(REPO_ROOT, 'external_src', 'segmentation', 'mosaic3d', 'configs')
SCANNET_DATA_DIR = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/mosaic3d/data/scannet')
CKPT_PATH = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/mosaic3d/checkpoints/spunet34c.ckpt')
OUT_ROOT = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/precomputed_logits/mosaic3d')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'[setup] device: {device}')

wrapper = Mosaic3DModel(
    dataset_name='scannet',
    cfg_file=CFG_DIR,
    model_restore_path=CKPT_PATH,
    device=device,
)

OmegaConf.set_struct(wrapper.config, False)

collate_fn = hydra.utils.instantiate(wrapper.config.data.collate_fn)

# Text embeddings and the scoring module are scene-independent; build once, reuse for every scene.
text_features = wrapper.get_text_features()
eval_module = CLIPAlignmentEval(normalize_input=True, text_clip_path=None)
eval_module.set_target_embedding(text_features)

def move_to_device(x, device):
    if torch.is_tensor(x):
        return x.to(device)
    if isinstance(x, dict):
        return {k: move_to_device(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(move_to_device(v, device) for v in x)
    return x

def compute_scene_logits(sample):
    batch = collate_fn([sample])
    batch = move_to_device(batch, device)
    with torch.no_grad():
        out_dict = wrapper.forward(batch)
        clip_feat = out_dict['clip_feat']
        logits = eval_module.predict(clip_feat.float(), return_logit=True)
    return logits.detach().cpu()

for split in ['train', 'val']:
    out_dir = os.path.join(OUT_ROOT, split)
    os.makedirs(out_dir, exist_ok=True)

    # Reuse val_datasets[0]'s deterministic, non-augmenting config for both splits --
    # train_dataset wraps a ConcatDataset (ScanNet+ARKitScenes+ScanNetPP) with heavy
    # random augmentation and SphereCrop subsampling, which we don't want here.
    dataset_cfg = copy.deepcopy(wrapper.config.data.val_datasets[0])
    OmegaConf.set_struct(dataset_cfg, False)
    dataset_cfg.data_dir = SCANNET_DATA_DIR
    dataset_cfg.split = split

    dataset = hydra.utils.instantiate(dataset_cfg)()
    print('--- {} : {} scenes ---'.format(split, len(dataset)))

    for i in range(len(dataset)):
        scene_id = dataset.scene_names[i]
        out_path = os.path.join(out_dir, scene_id + '.pt')
        if os.path.exists(out_path):
            continue

        sample = dataset[i]
        logits = compute_scene_logits(sample)
        torch.save(logits, out_path)

        if (i + 1) % 100 == 0:
            print('  {}: {}/{}'.format(split, i + 1, len(dataset)))

    print('{} done.'.format(split))

print('\nALL SPLITS DONE')