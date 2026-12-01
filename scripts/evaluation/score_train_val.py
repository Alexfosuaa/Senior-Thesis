"""
Score a run's checkpoints on train and val after BatchNorm recalibration.

Writes one CSV row per checkpoint (epoch, train/val mIoU20 and accuracy, gap)
inside the run directory. Epochs already in the CSV are skipped, so an
interrupted job can be resumed.

Examples:
    python scripts/evaluation/score_train_val.py \
        --run_name student_kd_agreement_original_alpha0.50_lr5e-4_s0_e60 --checkpoints best.pt latest.pt
    python scripts/evaluation/score_train_val.py \
        --run_name student_kd_agreement_original_alpha0.50_lr5e-4_s0_e60_curve \
        --checkpoints 'epoch_*.pt' --out recalibrated_curve.csv
"""
import argparse
import csv
import os
import random
import sys
from pathlib import Path

import MinkowskiEngine as ME
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.datasets.scene_dataset import DistillationSceneDataset
from src.paths import PRECOMPUTED_ROOT, RUNS_ROOT, SCANNET_3D_DIR
from src.student.student_forward import student_forward
from src.student.student_mink_unet import SimpleStudentUNet

NUM_CLASSES = 20
BN_SCENES = 300
FIELDS = ['epoch', 'train_mIoU20', 'val_mIoU20', 'gap_points', 'train_accuracy20', 'val_accuracy20']

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run_name', required=True)
    p.add_argument('--checkpoints', nargs='+', default=['latest.pt'],
                   help="file names or glob patterns within the run, e.g. 'epoch_*.pt'")
    p.add_argument('--out', default='train_val_scores.csv', help='CSV written inside the run directory')
    p.add_argument('--width_mult', type=float, default=1.0)
    return p.parse_args()

def recalibrate_batchnorm(model, dataset, device):
    for layer in model.modules():
        if isinstance(layer, ME.MinkowskiBatchNorm):
            layer.bn.reset_running_stats()
            layer.bn.momentum = None
    model.train()
    with torch.no_grad():
        for i in random.Random(0).sample(range(len(dataset)), BN_SCENES):
            sample = dataset[i]
            student_forward(model, sample['xyz'], sample['rgb'], device)
    model.eval()

@torch.no_grad()
def score(model, dataset, device):
    conf = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device=device)
    for i in range(len(dataset)):
        sample = dataset[i]
        pred = student_forward(model, sample['xyz'], sample['rgb'], device).argmax(1)
        gt = torch.as_tensor(sample['labels'], device=device).long()
        valid = torch.as_tensor(sample['valid_mask'], device=device).bool() & (gt >= 0) & (gt < NUM_CLASSES)
        conf += torch.bincount(gt[valid] * NUM_CLASSES + pred[valid],
                               minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
        if (i + 1) % 200 == 0:
            print(f'  {i + 1}/{len(dataset)}', flush=True)
    hits = conf.diag().double()
    union = conf.sum(0) + conf.sum(1) - hits
    miou = 100 * (hits / union.clamp_min(1)).mean().item()
    accuracy = 100 * (hits.sum() / conf.sum()).item()
    return miou, accuracy

def main():
    args = parse_args()
    device = torch.device('cuda')
    run_dir = RUNS_ROOT / args.run_name
    out_path = run_dir / args.out

    rows, fields = {}, FIELDS
    if out_path.exists():
        with out_path.open(newline='') as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            rows = {int(r['epoch']): r for r in reader}

    paths = sorted({p for pattern in args.checkpoints for p in run_dir.glob(pattern)})
    if not paths:
        raise FileNotFoundError(f'no checkpoints matching {args.checkpoints} in {run_dir}')

    train = DistillationSceneDataset('train', SCANNET_3D_DIR, PRECOMPUTED_ROOT)
    val = DistillationSceneDataset('val', SCANNET_3D_DIR, PRECOMPUTED_ROOT)
    model = SimpleStudentUNet(in_channels=3, D=3, width_mult=args.width_mult).to(device)

    for path in paths:
        state = torch.load(path, map_location='cpu')
        epoch = state['epoch']
        if epoch in rows:
            continue
        print(f'epoch {epoch} ({path.name}): recalibrating and scoring', flush=True)
        model.load_state_dict(state['model_state_dict'])
        recalibrate_batchnorm(model, train, device)
        train_miou, train_acc = score(model, train, device)
        val_miou, val_acc = score(model, val, device)
        rows[epoch] = {
            'epoch': epoch, 'train_mIoU20': train_miou, 'val_mIoU20': val_miou,
            'gap_points': train_miou - val_miou,
            'train_accuracy20': train_acc, 'val_accuracy20': val_acc,
        }

        # Write to a temp file first so an interrupted job never leaves a partial CSV
        tmp = out_path.with_suffix('.csv.tmp')
        with tmp.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows[e] for e in sorted(rows))
        os.replace(tmp, out_path)
        print(f'epoch {epoch:02d} | train mIoU {train_miou:.2f}% | val mIoU {val_miou:.2f}% | '
              f'gap {train_miou - val_miou:.2f} points', flush=True)

    print(f'{len(rows)} epochs in {out_path}')

if __name__ == '__main__':
    main()