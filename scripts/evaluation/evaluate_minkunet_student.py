"""
Evaluates the trained student on the val set: per-point accuracy and mIoU.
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
CLASS_NAMES = [
    'wall', 'floor', 'cabinet', 'bed', 'chair', 'sofa', 'table', 'door',
    'window', 'bookshelf', 'picture', 'counter', 'desk', 'curtain',
    'refrigerator', 'shower curtain', 'toilet', 'sink', 'bathtub', 'otherfurniture',
]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'[setup] device: {device}')

val_dataset = DistillationSceneDataset('val', OPENSCENE_RAW_ROOT, PRECOMPUTED_ROOT)
print(f'[data] val scenes: {len(val_dataset)}')

model = SimpleStudentUNet(in_channels=3, D=3).to(device)
checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"[checkpoint] loaded from epoch {checkpoint['epoch']}, val loss {checkpoint['val_loss']:.4f}")

total_correct = 0
total_valid = 0
intersection_per_class = torch.zeros(NUM_CLASSES, dtype=torch.int64)
union_per_class = torch.zeros(NUM_CLASSES, dtype=torch.int64)

with torch.no_grad():
    for idx in range(len(val_dataset)):
        sample = val_dataset[idx]
        xyz = sample['xyz']
        rgb = sample['rgb']
        labels = sample['labels'].to(device)
        valid_mask = sample['valid_mask'].to(device)

        student_logits = student_forward(model, xyz, rgb, device)
        preds = torch.argmax(student_logits, dim=1)

        valid_preds = preds[valid_mask]
        valid_labels = labels[valid_mask]

        total_correct += (valid_preds == valid_labels).sum().item()
        total_valid += valid_labels.shape[0]

        # Add this scene's correct/wrong counts into each class's running totals.
        for c in range(NUM_CLASSES):
            pred_c = valid_preds == c
            label_c = valid_labels == c
            intersection_per_class[c] += (pred_c & label_c).sum().item()
            union_per_class[c] += (pred_c | label_c).sum().item()

        if (idx + 1) % 50 == 0:
            print(f'  {idx + 1}/{len(val_dataset)} scenes, running accuracy {total_correct / total_valid:.4f}')

accuracy = total_correct / total_valid

iou_per_class = []
for c in range(NUM_CLASSES):
    if union_per_class[c] > 0:
        iou_per_class.append(intersection_per_class[c].item() / union_per_class[c].item())

mean_iou = sum(iou_per_class) / len(iou_per_class)

print('\n--- results ---')
print(f'overall per-point accuracy: {accuracy:.4f}')
print(f'mean IoU (over {len(iou_per_class)} classes present): {mean_iou:.4f}')
for c in range(NUM_CLASSES):
    if union_per_class[c] > 0:
        iou = intersection_per_class[c].item() / union_per_class[c].item()
        print(f'  {CLASS_NAMES[c]}: IoU {iou:.4f}')