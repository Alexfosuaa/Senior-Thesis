"""
Evaluate students and the three teachers on the ScanNet val scenes.

Reports accuracy and mIoU under two protocols: 20-class, and 19-class with
otherfurniture ground truth ignored. Students are scored after BatchNorm
recalibration on training scenes; teachers are scored from their saved logits.

Example:
    python scripts/evaluation/evaluate_all.py --runs student_kd_agreement_e60 student_gt_only_e60
"""
import argparse
import math
import os
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.datasets.scene_dataset import DistillationSceneDataset
from src.paths import PRECOMPUTED_ROOT, RUNS_ROOT as CKPT_ROOT, SCANNET_3D_DIR as OPENSCENE_RAW_ROOT
from src.student.student_forward import student_forward
from src.student.student_mink_unet import SimpleStudentUNet

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--runs', nargs='+', help='run directories under outputs/runs/; default is STUDENT_CHECKPOINTS')
parser.add_argument('--checkpoint', default='latest.pt', help='checkpoint file within each run; used with --runs')
parser.add_argument('--width_mult', type=float, default=1.0, help='1.125 for the wide student')
parser.add_argument('--no_bn_recal', action='store_true', help='score with the saved BatchNorm statistics')
args = parser.parse_args()

# name: (checkpoint path, recalibrate BatchNorm before evaluating?)
STUDENT_CHECKPOINTS = {
    'gt_e20': (os.path.join(CKPT_ROOT, 'student_gt_only', 'latest.pt'), True),
    'kd_e20': (os.path.join(CKPT_ROOT, 'student_kd_balanced', 'latest.pt'), True),
    'gt_e60': (os.path.join(CKPT_ROOT, 'student_gt_only_e60', 'latest.pt'), True),
    'kd_e60': (os.path.join(CKPT_ROOT, 'student_kd_balanced_e60', 'latest.pt'), True),
    'kd0_e60': (os.path.join(CKPT_ROOT, 'student_kd_only_e60', 'latest.pt'), True),
    'kd_weighted_e60': (os.path.join(CKPT_ROOT, 'student_kd_weighted_e60', 'latest.pt'), True),
    'kd0_weighted_e60': (os.path.join(CKPT_ROOT, 'student_kd_only_weighted_e60', 'latest.pt'), True),
}
if args.runs:
    STUDENT_CHECKPOINTS = {run: (os.path.join(CKPT_ROOT, run, args.checkpoint), True) for run in args.runs}
if args.no_bn_recal:
    STUDENT_CHECKPOINTS = {name: (path, False) for name, (path, _) in STUDENT_CHECKPOINTS.items()}
BN_RECALIBRATION_SCENES = 300

NUM_CLASSES = 20
OTHERFURNITURE = 19
CLASS_NAMES = [
    'wall', 'floor', 'cabinet', 'bed', 'chair', 'sofa', 'table', 'door',
    'window', 'bookshelf', 'picture', 'counter', 'desk', 'curtain',
    'refrigerator', 'shower curtain', 'toilet', 'sink', 'bathtub', 'otherfurniture',
]
TEACHER_NAMES = list(DistillationSceneDataset.TEACHER_NAMES)
MODEL_NAMES = list(STUDENT_CHECKPOINTS) + TEACHER_NAMES

# Classes whose confusions are printed at the end
DIAGNOSE = ['desk', 'curtain', 'shower curtain', 'bed']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'[setup] device: {device}')

val_dataset = DistillationSceneDataset('val', OPENSCENE_RAW_ROOT, PRECOMPUTED_ROOT)
print(f'[data] val scenes: {len(val_dataset)}')
print(f'[data] teacher sources: {val_dataset.teacher_sources}')

needs_recalibration = any(recalibrate for _, recalibrate in STUDENT_CHECKPOINTS.values())
train_dataset = DistillationSceneDataset('train', OPENSCENE_RAW_ROOT, PRECOMPUTED_ROOT) if needs_recalibration else None

def recalibrate_batchnorm(model, dataset, n_scenes, seed=0):
    '''
    Replace BatchNorm running statistics with an equal-weight average over a
    fixed random subset of training scenes. Weights are unchanged.
    '''
    bn_layers = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for bn in bn_layers:
        bn.reset_running_stats()
        bn.momentum = None

    indices = random.Random(seed).sample(range(len(dataset)), n_scenes)

    # BatchNorm only updates its statistics in train mode
    model.train()
    with torch.no_grad():
        for idx in indices:
            sample = dataset[idx]
            student_forward(model, sample['xyz'], sample['rgb'], device)
    model.eval()
    return len(bn_layers)

students = {}
for name, (path, recalibrate) in STUDENT_CHECKPOINTS.items():
    model = SimpleStudentUNet(in_channels=3, D=3, width_mult=args.width_mult).to(device)
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    note = ''
    if recalibrate:
        n_bn = recalibrate_batchnorm(model, train_dataset, BN_RECALIBRATION_SCENES)
        note = f', BatchNorm recalibrated ({n_bn} layers, {BN_RECALIBRATION_SCENES} train scenes)'
    students[name] = model
    print(f"[checkpoint] {name}: epoch {checkpoint['epoch']}, val loss {checkpoint['val_loss']:.4f}{note}")

def confusion(gt, pred):
    '''
    Rows are ground truth, columns are predictions.
    '''
    counts = torch.bincount(gt * NUM_CLASSES + pred, minlength=NUM_CLASSES * NUM_CLASSES)
    return counts.reshape(NUM_CLASSES, NUM_CLASSES)

confusions = {name: torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.int64) for name in MODEL_NAMES}

with torch.no_grad():
    for idx in range(len(val_dataset)):
        sample = val_dataset[idx]
        valid_mask = sample['valid_mask']
        gt = sample['labels'][valid_mask]

        for name, model in students.items():
            logits = student_forward(model, sample['xyz'], sample['rgb'], device)
            preds = logits.argmax(dim=1).cpu()[valid_mask]
            confusions[name] += confusion(gt, preds)

        for name, logits in zip(TEACHER_NAMES, sample['teacher_logits']):
            preds = logits.argmax(dim=1)[valid_mask]
            confusions[name] += confusion(gt, preds)

        if (idx + 1) % 50 == 0:
            print(f'  {idx + 1}/{len(val_dataset)} scenes done')

def summarize(conf, ignore_class=None):
    '''
    Accuracy, mIoU and per-class IoU. ignore_class drops that class's
    ground-truth points and leaves it out of the mean.
    '''
    if ignore_class is not None:
        conf = conf.clone()
        conf[ignore_class, :] = 0
    classes = [c for c in range(NUM_CLASSES) if c != ignore_class]

    tp = conf.diag().float()
    union = conf.sum(0).float() + conf.sum(1).float() - tp
    ious = [tp[c].item() / union[c].item() if union[c] > 0 else float('nan') for c in range(NUM_CLASSES)]

    present = [ious[c] for c in classes if not math.isnan(ious[c])]
    miou = sum(present) / len(present)
    accuracy = tp[classes].sum().item() / conf[classes, :].sum().item()
    return accuracy, miou, ious

results_20 = {name: summarize(confusions[name]) for name in MODEL_NAMES}
results_19 = {name: summarize(confusions[name], ignore_class=OTHERFURNITURE) for name in MODEL_NAMES}
width = max(16, max(len(name) for name in MODEL_NAMES) + 2)

print(f'\n--- results ({len(val_dataset)} val scenes) ---')
print(f'{"model":<{width}}{"acc (20)":>10}{"mIoU (20)":>11}{"acc (19)":>10}{"mIoU (19)":>11}')
for name in MODEL_NAMES:
    acc20, miou20, _ = results_20[name]
    acc19, miou19, _ = results_19[name]
    print(f'{name:<{width}}{acc20:>10.4f}{miou20:>11.4f}{acc19:>10.4f}{miou19:>11.4f}')

print('\n--- per-class IoU (20-class) ---')
print(f'{"class":<16}' + ''.join(f'{name:>{width}}' for name in MODEL_NAMES))
for c, class_name in enumerate(CLASS_NAMES):
    print(f'{class_name:<16}' + ''.join(f'{results_20[name][2][c]:>{width}.4f}' for name in MODEL_NAMES))

def top_share(counts, k=4):
    '''
    The k largest entries of a confusion row or column, as "class N%".
    '''
    counts = counts.float()
    total = counts.sum().item()
    if total == 0:
        return '-'
    top = counts.argsort(descending=True)[:k].tolist()
    return ', '.join(f'{CLASS_NAMES[j]} {100 * counts[j].item() / total:.0f}%' for j in top)

for class_name in DIAGNOSE:
    c = CLASS_NAMES.index(class_name)
    print(f'\n--- {class_name} ---')
    print('  true points are predicted as:')
    for name in MODEL_NAMES:
        print(f'    {name:<{width}}{top_share(confusions[name][c, :])}')
    print('  points predicted as this class are actually:')
    for name in STUDENT_CHECKPOINTS:
        print(f'    {name:<{width}}{top_share(confusions[name][:, c])}')