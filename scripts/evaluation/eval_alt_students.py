"""
Evaluate an alternative student on the ScanNet val scenes.

BatchNorm statistics are recalibrated on 300 fixed training scenes before
scoring. Point Pyramid uses LayerNorm, so it is scored directly.

Example:
    python scripts/evaluation/eval_alt_students.py --run_name full_resunet_w22_s0_e60
"""
import argparse
import random
import sys
from pathlib import Path

import MinkowskiEngine as ME
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.datasets.scene_dataset import DistillationSceneDataset
from src.paths import PRECOMPUTED_ROOT, RUNS_ROOT, SCANNET_3D_DIR
from src.student.alternative_students import build_student, forward_student

NUM_CLASSES = 20
OTHERFURNITURE = 19
BN_SCENES = 300
CLASS_NAMES = [
    'wall', 'floor', 'cabinet', 'bed', 'chair', 'sofa', 'table', 'door',
    'window', 'bookshelf', 'picture', 'counter', 'desk', 'curtain',
    'refrigerator', 'shower curtain', 'toilet', 'sink', 'bathtub', 'otherfurniture',
]

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run_name', required=True)
    p.add_argument('--checkpoint', choices=['best.pt', 'latest.pt'], default='latest.pt')
    return p.parse_args()

def recalibrate_batchnorm(model, arch, dataset, device):
    layers = [m.bn for m in model.modules() if isinstance(m, ME.MinkowskiBatchNorm)]
    for bn in layers:
        bn.reset_running_stats()
        bn.momentum = None

    # Not the same subset as evaluate_all.py, which draws with torch.randperm
    chosen = random.Random(0).sample(range(len(dataset)), BN_SCENES)
    print(f'[BN] recalibrating {len(layers)} layers on {BN_SCENES} fixed train scenes', flush=True)
    model.train()
    with torch.no_grad():
        for j, i in enumerate(chosen, 1):
            sample = dataset[i]
            forward_student(model, arch, sample['xyz'], sample['rgb'], device)
            if j % 100 == 0:
                print(f'  BN: {j}/{BN_SCENES}', flush=True)

@torch.no_grad()
def confusion_matrix(model, arch, dataset, device):
    model.eval()
    conf = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device=device)
    for j in range(len(dataset)):
        sample = dataset[j]
        logits = forward_student(model, arch, sample['xyz'], sample['rgb'], device)
        labels = torch.as_tensor(sample['labels'], dtype=torch.long, device=device)
        valid = torch.as_tensor(sample['valid_mask'], dtype=torch.bool, device=device)
        valid &= (labels >= 0) & (labels < NUM_CLASSES)
        pred = logits.argmax(1)
        conf += torch.bincount(labels[valid] * NUM_CLASSES + pred[valid],
                               minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
        if (j + 1) % 50 == 0:
            print(f'  validation: {j + 1}/{len(dataset)}', flush=True)
    return conf

def measure(conf):
    tp = conf.diag().float()
    union = conf.sum(0).float() + conf.sum(1).float() - tp
    iou = tp / union.clamp_min(1)
    acc = (tp.sum() / conf.sum().clamp_min(1)).item()
    return acc, iou

def main():
    args = parse_args()
    device = torch.device('cuda')

    ckpt = torch.load(RUNS_ROOT / args.run_name / args.checkpoint, map_location=device)
    arch = ckpt['architecture']
    model = build_student(arch, ckpt.get('width') or None).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    print(f'[checkpoint] {args.run_name}/{args.checkpoint} architecture={arch} epoch={ckpt["epoch"]}')
    print(f'[checkpoint] val mIoU at save time={ckpt.get("val_miou")}')

    if arch == 'point_pyramid':
        print('[BN] skipped: Point Pyramid uses LayerNorm')
    else:
        train = DistillationSceneDataset('train', SCANNET_3D_DIR, PRECOMPUTED_ROOT)
        recalibrate_batchnorm(model, arch, train, device)

    val = DistillationSceneDataset('val', SCANNET_3D_DIR, PRECOMPUTED_ROOT)
    conf = confusion_matrix(model, arch, val, device)
    acc20, iou20 = measure(conf)
    conf19 = conf.clone()
    conf19[OTHERFURNITURE, :] = 0
    acc19, iou19 = measure(conf19)

    print(f'\n--- validation: {len(val)} scenes ---')
    print('Params:', sum(p.numel() for p in model.parameters()))
    print(f'Accuracy20={acc20:.4f} mIoU20={iou20.mean().item():.4f}')
    print(f'Accuracy19={acc19:.4f} mIoU19={iou19[:OTHERFURNITURE].mean().item():.4f}')
    for name, iou in zip(CLASS_NAMES, iou20.tolist()):
        print(f'{name:<18} {iou:.4f}')

if __name__ == '__main__':
    main()