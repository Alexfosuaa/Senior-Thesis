"""
Evaluate ScanNet-trained students and teachers on Matterport3D regions.

Transfer only: no model sees Matterport3D in training. Students keep ScanNet
BatchNorm statistics, recalibrated on ScanNet training scenes as in
evaluate_all.py. Protocols:
    21-class: all Matterport3D classes, for models prompted with all 21
    20-class: ceiling ignored, "other" scored as otherfurniture
    19-class: ceiling and "other" ignored

Example:
    python scripts/evaluation/evaluate_matterport.py --runs student_gt_only_e60 student_kd_agreement_e60
"""
import argparse
import math
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.datasets.scene_dataset import DistillationSceneDataset
from src.paths import MATTERPORT_3D_DIR, PRECOMPUTED_ROOT, RUNS_ROOT, SCANNET_3D_DIR
from src.student.student_forward import student_forward
from src.student.student_mink_unet import SimpleStudentUNet

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--runs', nargs='+', default=[], help='run directories under outputs/runs/')
parser.add_argument('--checkpoint', default='latest.pt', help='checkpoint file within each run')
parser.add_argument('--width_mult', type=float, default=1.0, help='1.125 for the wide student')
parser.add_argument('--split', default='test')
args = parser.parse_args()

BN_RECALIBRATION_SCENES = 300
NUM_CLASSES = 21
OTHER = 19
CEILING = 20
IGNORE_LABEL = 255
CLASS_NAMES = [
    'wall', 'floor', 'cabinet', 'bed', 'chair', 'sofa', 'table', 'door',
    'window', 'bookshelf', 'picture', 'counter', 'desk', 'curtain',
    'refrigerator', 'shower curtain', 'toilet', 'sink', 'bathtub', 'other', 'ceiling',
]
# Teacher name: logits folder under outputs/precomputed_logits/
TEACHER_SOURCES = {
    'openscene_repeat5': 'openscene_repeat5_matterport',
    'openscene': 'openscene_matterport',
    'openscene_repeat5_21': 'openscene_repeat5_matterport21',
    'mosaic3d': 'mosaic3d_matterport',
    'mosaic3d_21': 'mosaic3d_matterport21',
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'[setup] device: {device}')

region_paths = sorted((MATTERPORT_3D_DIR / args.split).glob('*.pth'))
print(f'[data] {args.split} regions: {len(region_paths)}')

# A teacher is scored only if it has logits for every region
teachers = {}
for name, folder in TEACHER_SOURCES.items():
    logits_dir = PRECOMPUTED_ROOT / folder / args.split
    if all((logits_dir / f'{p.stem}.pt').exists() for p in region_paths):
        teachers[name] = logits_dir
    else:
        print(f'[data] skipping {name}: incomplete logits in {logits_dir}')
MODEL_NAMES = list(args.runs) + list(teachers)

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
if args.runs:
    train_dataset = DistillationSceneDataset('train', SCANNET_3D_DIR, PRECOMPUTED_ROOT)
for run in args.runs:
    model = SimpleStudentUNet(in_channels=3, D=3, width_mult=args.width_mult).to(device)
    checkpoint = torch.load(RUNS_ROOT / run / args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    n_bn = recalibrate_batchnorm(model, train_dataset, BN_RECALIBRATION_SCENES)
    students[run] = model
    print(f"[checkpoint] {run}: epoch {checkpoint['epoch']}, BatchNorm recalibrated "
          f'({n_bn} layers, {BN_RECALIBRATION_SCENES} ScanNet train scenes)')

def confusion(gt, pred):
    '''
    Rows are ground truth, columns are predictions.
    '''
    counts = torch.bincount(gt * NUM_CLASSES + pred, minlength=NUM_CLASSES * NUM_CLASSES)
    return counts.reshape(NUM_CLASSES, NUM_CLASSES)

confusions = {name: torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.int64) for name in MODEL_NAMES}
# Students have 20 outputs; teachers have one per prompted class
n_outputs = {run: 20 for run in args.runs}
n_labeled = n_ceiling = 0

with torch.no_grad():
    for i, path in enumerate(region_paths, 1):
        xyz, rgb, labels = (torch.from_numpy(a) for a in torch.load(path))
        valid_mask = labels != IGNORE_LABEL
        gt = labels[valid_mask]
        n_labeled += len(gt)
        n_ceiling += (gt == CEILING).sum().item()

        for name, model in students.items():
            logits = student_forward(model, xyz, rgb, device)
            preds = logits.argmax(dim=1).cpu()[valid_mask]
            confusions[name] += confusion(gt, preds)

        for name, logits_dir in teachers.items():
            logits = torch.load(logits_dir / f'{path.stem}.pt')
            assert len(logits) == len(labels) and logits.shape[1] in (20, 21), (name, path.stem)
            n_outputs[name] = logits.shape[1]
            preds = logits.argmax(dim=1)[valid_mask]
            confusions[name] += confusion(gt, preds)

        if i % 50 == 0:
            print(f'  {i}/{len(region_paths)} regions done')

print(f'[data] ceiling: {100 * n_ceiling / n_labeled:.1f}% of labeled points')

def summarize(conf, ignore=()):
    '''
    Accuracy, mIoU and per-class IoU. Classes in ignore have their
    ground-truth points dropped and are left out of the mean.
    '''
    conf = conf.clone()
    for c in ignore:
        conf[c, :] = 0
    classes = [c for c in range(NUM_CLASSES) if c not in ignore]

    tp = conf.diag().float()
    union = conf.sum(0).float() + conf.sum(1).float() - tp
    ious = [tp[c].item() / union[c].item() if union[c] > 0 else float('nan') for c in range(NUM_CLASSES)]

    present = [ious[c] for c in classes if not math.isnan(ious[c])]
    miou = sum(present) / len(present)
    accuracy = tp[classes].sum().item() / conf[classes, :].sum().item()
    return accuracy, miou, ious

results_21 = {name: summarize(confusions[name]) for name in MODEL_NAMES if n_outputs[name] == 21}
results_20 = {name: summarize(confusions[name], ignore=(CEILING,)) for name in MODEL_NAMES}
results_19 = {name: summarize(confusions[name], ignore=(OTHER, CEILING)) for name in MODEL_NAMES}
width = max(16, max(len(name) for name in MODEL_NAMES) + 2)

print(f'\n--- results ({len(region_paths)} Matterport3D {args.split} regions) ---')
print(f'{"model":<{width}}{"mIoU (21)":>11}{"acc (20)":>10}{"mIoU (20)":>11}{"acc (19)":>10}{"mIoU (19)":>11}')
for name in MODEL_NAMES:
    miou21 = f'{results_21[name][1]:.4f}' if name in results_21 else '-'
    acc20, miou20, _ = results_20[name]
    acc19, miou19, _ = results_19[name]
    print(f'{name:<{width}}{miou21:>11}{acc20:>10.4f}{miou20:>11.4f}{acc19:>10.4f}{miou19:>11.4f}')

print('\n--- per-class IoU (20-class; ceiling from 21-class) ---')
print(f'{"class":<16}' + ''.join(f'{name:>{width}}' for name in MODEL_NAMES))
for c in range(CEILING):
    print(f'{CLASS_NAMES[c]:<16}' + ''.join(f'{results_20[name][2][c]:>{width}.4f}' for name in MODEL_NAMES))
ceiling_ious = [f'{results_21[name][2][CEILING]:.4f}' if name in results_21 else '-' for name in MODEL_NAMES]
print(f'{"ceiling":<16}' + ''.join(f'{v:>{width}}' for v in ceiling_ious))