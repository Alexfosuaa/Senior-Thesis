"""
Train the student on ground-truth labels and saved teacher logits.

Loss: alpha * class-weighted CE + (1 - alpha) * KL(teacher target || student).
Report the final epoch after BatchNorm recalibration (evaluate_all.py).
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.datasets.augmentation import augment_point_cloud
from src.datasets.scene_dataset import DistillationSceneDataset
from src.losses.distillation_loss import combine_teacher_targets, distillation_loss
from src.paths import CLASS_WEIGHTS_PATH, PRECOMPUTED_ROOT, RUNS_ROOT, SCANNET_3D_DIR
from src.student.student_forward import student_forward
from src.student.student_mink_unet import SimpleStudentUNet

NUM_CLASSES = 20

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run_name', required=True)
    p.add_argument('--alpha', type=float, default=0.5, help='ground-truth loss weight; 1.0 disables KD')
    p.add_argument('--temperature', type=float, default=0.25)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--min_lr', type=float, default=1e-5)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--width_mult', type=float, default=1.0, help='1.125 for the wide student')
    p.add_argument('--teacher_weights', help='per-class teacher weights; equal if omitted')
    p.add_argument('--class_weighted_kd', action='store_true')
    p.add_argument('--agreement_gated_kd', action='store_true')
    p.add_argument('--hinton_kd', action='store_true', help='soften student by T, scale KD by T^2')
    return p.parse_args()

def confusion(gt, pred):
    counts = torch.bincount(gt * NUM_CLASSES + pred, minlength=NUM_CLASSES ** 2)
    return counts.reshape(NUM_CLASSES, NUM_CLASSES)

def mean_iou(conf):
    tp = conf.diag().float()
    union = conf.sum(0).float() + conf.sum(1).float() - tp
    present = union > 0
    return (tp[present] / union[present]).mean().item()

def run_scene(model, sample, device, loss_kwargs, optimizer=None):
    xyz, rgb = sample['xyz'], sample['rgb']
    if optimizer:
        xyz, rgb = augment_point_cloud(xyz, rgb)

    labels = sample['labels'].to(device)
    valid = sample['valid_mask'].to(device)
    teacher_logits = [t.to(device) for t in sample['teacher_logits']]

    logits = student_forward(model, xyz, rgb, device)
    loss, hard, soft = distillation_loss(logits, teacher_logits, labels, valid,
                                         return_parts=True, **loss_kwargs)
    if optimizer:
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        target = combine_teacher_targets(teacher_logits, loss_kwargs['temperature'],
                                         loss_kwargs['teacher_class_weights'])
        preds = logits.argmax(1)
        agreement = (preds == target.argmax(1)).float().mean().item()

    return {'loss': loss.item(), 'hard': hard.item(), 'soft': soft.item(),
            'agreement': agreement, 'preds': preds[valid], 'gt': labels[valid]}

def train_one_epoch(model, dataset, optimizer, device, loss_kwargs, epoch):
    model.train()
    order = list(range(len(dataset)))
    random.shuffle(order)
    totals = dict.fromkeys(('loss', 'hard', 'soft'), 0.0)
    for i, idx in enumerate(order, 1):
        out = run_scene(model, dataset[idx], device, loss_kwargs, optimizer)
        for k in totals:
            totals[k] += out[k]
        if i % 100 == 0:
            print(f'  epoch {epoch}: {i}/{len(order)} scenes, avg loss so far {totals["loss"] / i:.4f}')
    return {k: v / len(order) for k, v in totals.items()}

@torch.no_grad()
def validate(model, dataset, device, loss_kwargs):
    model.eval()
    totals = dict.fromkeys(('loss', 'hard', 'soft', 'agreement'), 0.0)
    conf = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.int64, device=device)
    for idx in range(len(dataset)):
        out = run_scene(model, dataset[idx], device, loss_kwargs)
        for k in totals:
            totals[k] += out[k]
        conf += confusion(out['gt'], out['preds'])
    stats = {k: v / len(dataset) for k, v in totals.items()}
    stats['miou'] = mean_iou(conf)
    return stats

def main():
    args = parse_args()
    print(f'[setup] {vars(args)}')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    run_dir = RUNS_ROOT / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    latest_path, best_path = run_dir / 'latest.pt', run_dir / 'best.pt'

    train_set = DistillationSceneDataset('train', SCANNET_3D_DIR, PRECOMPUTED_ROOT)
    val_set = DistillationSceneDataset('val', SCANNET_3D_DIR, PRECOMPUTED_ROOT)
    print(f'[data] train scenes: {len(train_set)}, val scenes: {len(val_set)}')
    print(f'[data] teacher sources: {train_set.teacher_sources}')

    teacher_weights = None
    if args.teacher_weights:
        teacher_weights = torch.load(Path(args.teacher_weights).expanduser(), map_location=device)
    print(f'[setup] teacher weighting: {"per-class" if teacher_weights is not None else "equal"}')

    loss_kwargs = {
        'temperature': args.temperature,
        'alpha': args.alpha,
        'class_weights': torch.load(CLASS_WEIGHTS_PATH, map_location=device),
        'teacher_class_weights': teacher_weights,
        'class_weighted_kd': args.class_weighted_kd,
        'agreement_gated_kd': args.agreement_gated_kd,
        'hinton_kd': args.hinton_kd,
    }

    model = SimpleStudentUNet(in_channels=3, D=3, width_mult=args.width_mult).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.min_lr)

    start_epoch, best_miou = 0, -1.0
    if latest_path.exists():
        ckpt = torch.load(latest_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch, best_miou = ckpt['epoch'] + 1, ckpt['best_val_miou']
        print(f'[checkpoint] resuming from epoch {start_epoch}, best val mIoU so far: {best_miou:.4f}')

    for epoch in range(start_epoch, args.epochs):
        lr = optimizer.param_groups[0]['lr']
        tr = train_one_epoch(model, train_set, optimizer, device, loss_kwargs, epoch)
        va = validate(model, val_set, device, loss_kwargs)
        scheduler.step()
        print(f'[epoch {epoch}] lr: {lr:.2e} | train hard {tr["hard"]:.4f} soft {tr["soft"]:.4f} '
              f'| val hard {va["hard"]:.4f} soft {va["soft"]:.4f} '
              f'agree {va["agreement"]:.3f} mIoU {va["miou"]:.4f}')

        is_best = va['miou'] > best_miou
        best_miou = max(best_miou, va['miou'])
        state = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'args': vars(args),
            'train_loss': tr['loss'],
            'val_loss': va['loss'],
            'val_miou': va['miou'],
            'best_val_miou': best_miou,
        }
        torch.save(state, latest_path)
        print(f'[checkpoint] saved at epoch {epoch}')
        if is_best:
            torch.save(state, best_path)
            print(f'[checkpoint] new best (val mIoU {va["miou"]:.4f})')

if __name__ == '__main__':
    main()