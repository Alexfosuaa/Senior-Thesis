"""
Evaluates the student and all three teachers on the same val scenes, for a direct comparison.
"""

import os, sys
import torch

REPO_ROOT = os.getcwd()
sys.path.insert(0, REPO_ROOT)

from src.student.student_mink_unet import SimpleStudentUNet
from src.student.student_forward import student_forward
from src.datasets.scene_dataset import DistillationSceneDataset

OPENSCENE_RAW_ROOT = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/openscene/scannet_3d')
PRECOMPUTED_ROOT = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/precomputed_logits')
CHECKPOINT_PATH = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/student_checkpoints/best.pt')

NUM_CLASSES = 20
MODEL_NAMES = ['student', 'pla', 'openscene', 'mosaic3d']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'[setup] device: {device}')

val_dataset = DistillationSceneDataset('val', OPENSCENE_RAW_ROOT, PRECOMPUTED_ROOT)
print(f'[data] val scenes: {len(val_dataset)}')

model = SimpleStudentUNet(in_channels=3, D=3).to(device)
checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"[checkpoint] loaded from epoch {checkpoint['epoch']}, val loss {checkpoint['val_loss']:.4f}")

# One set of running totals per model, so everything is measured the same way.
stats = {
    name: {
        'total_correct': 0,
        'total_valid': 0,
        'intersection_per_class': torch.zeros(NUM_CLASSES, dtype=torch.int64),
        'union_per_class': torch.zeros(NUM_CLASSES, dtype=torch.int64),
    }
    for name in MODEL_NAMES
}


def update_stats(name, preds, labels):
    stats[name]['total_correct'] += (preds == labels).sum().item()
    stats[name]['total_valid'] += labels.shape[0]

    for c in range(NUM_CLASSES):
        pred_c = preds == c
        label_c = labels == c
        stats[name]['intersection_per_class'][c] += (pred_c & label_c).sum().item()
        stats[name]['union_per_class'][c] += (pred_c | label_c).sum().item()


with torch.no_grad():
    for idx in range(len(val_dataset)):
        sample = val_dataset[idx]
        xyz = sample['xyz']
        rgb = sample['rgb']
        labels = sample['labels'].to(device)
        valid_mask = sample['valid_mask'].to(device)
        teacher_logits = sample['teacher_logits']  # [pla, openscene, mosaic3d]

        valid_labels = labels[valid_mask]

        student_logits = student_forward(model, xyz, rgb, device)
        student_preds = torch.argmax(student_logits, dim=1)[valid_mask]
        update_stats('student', student_preds, valid_labels)

        for name, logits in zip(['pla', 'openscene', 'mosaic3d'], teacher_logits):
            logits = logits.to(device)
            preds = torch.argmax(logits, dim=1)[valid_mask]
            update_stats(name, preds, valid_labels)

        if (idx + 1) % 50 == 0:
            print(f'  {idx + 1}/{len(val_dataset)} scenes done')


print('\n--- results (all on the same 312 val scenes) ---')
print(f'{"model":<12}{"accuracy":<12}{"mIoU":<12}')
for name in MODEL_NAMES:
    s = stats[name]
    accuracy = s['total_correct'] / s['total_valid']

    iou_per_class = []
    for c in range(NUM_CLASSES):
        if s['union_per_class'][c] > 0:
            iou_per_class.append(s['intersection_per_class'][c].item() / s['union_per_class'][c].item())
    mean_iou = sum(iou_per_class) / len(iou_per_class)

    print(f'{name:<12}{accuracy:<12.4f}{mean_iou:<12.4f}')