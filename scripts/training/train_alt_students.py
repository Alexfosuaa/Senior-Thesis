"""
Train an alternative student architecture with the distillation loss.

Example:
    python -u scripts/training/train_alt_students.py --arch resunet --run_name full_resunet_w22_s0_e60 \
        --width 22 --agreement_gated_kd --teacher_weights outputs/weights/teacher_class_weights.pt

--smoke runs one forward/backward pass on a real scene and writes nothing.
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
from src.losses.distillation_loss import distillation_loss
from src.paths import CLASS_WEIGHTS_PATH, PRECOMPUTED_ROOT, RUNS_ROOT, SCANNET_3D_DIR
from src.student.alternative_students import build_student, forward_student

NUM_CLASSES = 20

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--arch', choices=['resunet', 'latent_attention', 'point_pyramid'], required=True)
    p.add_argument('--run_name', required=True)
    p.add_argument('--width', type=int, default=0, help='0 uses the architecture default')
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--alpha', type=float, default=0.5)
    p.add_argument('--temperature', type=float, default=0.25)
    p.add_argument('--teacher_weights')
    p.add_argument('--agreement_gated_kd', action='store_true')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--max_train_scenes', type=int, default=0, help='pilot runs only; 0 uses all')
    p.add_argument('--max_val_scenes', type=int, default=0, help='pilot runs only; 0 uses all')
    return p.parse_args()

def mean_iou(conf):
    tp = conf.diag().float()
    union = conf.sum(0).float() + conf.sum(1).float() - tp
    return (tp / union.clamp(min=1)).mean().item()

def run_scene(model, arch, sample, device, loss_kwargs, optimizer=None):
    xyz, rgb = sample['xyz'], sample['rgb']
    if optimizer:
        xyz, rgb = augment_point_cloud(xyz, rgb)
    labels = torch.as_tensor(sample['labels'], dtype=torch.long, device=device)
    mask = torch.as_tensor(sample['valid_mask'], dtype=torch.bool, device=device)
    teachers = [torch.as_tensor(t, dtype=torch.float32, device=device) for t in sample['teacher_logits']]

    logits = forward_student(model, arch, xyz, rgb, device)
    if logits.shape != (labels.numel(), NUM_CLASSES):
        raise RuntimeError(f'expected logits {(labels.numel(), NUM_CLASSES)}, got {tuple(logits.shape)}')

    loss, hard, soft = distillation_loss(logits, teachers, labels, mask, return_parts=True, **loss_kwargs)
    if optimizer:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    keep = mask & (labels >= 0) & (labels < NUM_CLASSES)
    return loss.item(), hard.item(), soft.item(), logits.detach().argmax(1)[keep], labels[keep]

def smoke_test(model, arch, sample, device, loss_kwargs, optimizer):
    model.train()
    loss, hard, soft, _, _ = run_scene(model, arch, sample, device, loss_kwargs, optimizer)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads), 'missing or non-finite gradients'
    print(f'[smoke] loss={loss:.5f} hard={hard:.5f} soft={soft:.5f} points={len(sample["labels"]):,}')
    print('[smoke] pass')

def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    if args.agreement_gated_kd and not args.teacher_weights:
        raise ValueError('--agreement_gated_kd requires --teacher_weights')

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device('cuda')

    model = build_student(args.arch, args.width or None).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'[setup] architecture={args.arch} width={args.width or "default"} params={n_params:,}', flush=True)
    print('[setup] config:', vars(args), flush=True)

    train_data = DistillationSceneDataset('train', SCANNET_3D_DIR, PRECOMPUTED_ROOT)
    val_data = DistillationSceneDataset('val', SCANNET_3D_DIR, PRECOMPUTED_ROOT)
    teacher_weights = None
    if args.teacher_weights:
        teacher_weights = torch.load(Path(args.teacher_weights).expanduser(), map_location=device)
    loss_kwargs = {
        'temperature': args.temperature,
        'alpha': args.alpha,
        'class_weights': torch.load(CLASS_WEIGHTS_PATH, map_location=device),
        'teacher_class_weights': teacher_weights,
        'agreement_gated_kd': args.agreement_gated_kd,
    }

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=1e-5)

    if args.smoke:
        smoke_test(model, args.arch, train_data[0], device, loss_kwargs, optimizer)
        return

    run_dir = RUNS_ROOT / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    latest_path, best_path = run_dir / 'latest.pt', run_dir / 'best.pt'

    start_epoch, best_miou = 0, -1.0
    if latest_path.is_file():
        ckpt = torch.load(latest_path, map_location=device)
        if ckpt.get('architecture') != args.arch or ckpt.get('num_epochs') != args.epochs:
            raise RuntimeError('cannot resume with a different architecture or epoch count')
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        start_epoch, best_miou = ckpt['epoch'] + 1, ckpt['best_val_miou']
        print(f'[resume] next epoch={start_epoch}', flush=True)

    train_idx = list(range(len(train_data)))
    val_idx = list(range(len(val_data)))
    if args.max_train_scenes:
        train_idx = random.Random(123).sample(train_idx, args.max_train_scenes)  # fixed pilot subset
    if args.max_val_scenes:
        val_idx = val_idx[:args.max_val_scenes]
    print(f'[data] train={len(train_idx)} val={len(val_idx)}', flush=True)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        random.shuffle(train_idx)
        train_sums = np.zeros(3)
        for j, i in enumerate(train_idx, 1):
            train_sums += run_scene(model, args.arch, train_data[i], device, loss_kwargs, optimizer)[:3]
            if j % 100 == 0:
                print(f'  epoch {epoch} scenes {j}/{len(train_idx)} loss={train_sums[0] / j:.4f}', flush=True)

        model.eval()
        conf = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long, device=device)
        val_sums = np.zeros(3)
        with torch.no_grad():
            for i in val_idx:
                *losses, pred, gt = run_scene(model, args.arch, val_data[i], device, loss_kwargs)
                val_sums += losses
                conf += torch.bincount(gt * NUM_CLASSES + pred,
                                       minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
        val_miou = mean_iou(conf)
        scheduler.step()

        tr, va = train_sums / len(train_idx), val_sums / len(val_idx)
        print(f'[epoch {epoch}] lr={optimizer.param_groups[0]["lr"]:.2e} '
              f'train_hard={tr[1]:.4f} train_soft={tr[2]:.4f} '
              f'val_hard={va[1]:.4f} val_soft={va[2]:.4f} mIoU20={val_miou:.4f}', flush=True)

        is_best = val_miou > best_miou
        best_miou = max(best_miou, val_miou)
        state = {
            'epoch': epoch, 'architecture': args.arch, 'width': args.width,
            'num_epochs': args.epochs, 'num_parameters': n_params,
            'val_miou': val_miou, 'best_val_miou': best_miou,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'args': vars(args),
        }
        torch.save(state, latest_path)
        if is_best:
            torch.save(state, best_path)
            print(f'[checkpoint] new best at epoch={epoch} val mIoU20={val_miou:.4f}', flush=True)

if __name__ == '__main__':
    main()