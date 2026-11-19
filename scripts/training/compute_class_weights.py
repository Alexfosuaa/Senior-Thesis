"""
Computes per-class weights for the training loss, based on how often each
class appears in the training set -- rarer classes get a higher weight.
"""

import os, sys
import torch

REPO_ROOT = os.getcwd()
sys.path.insert(0, REPO_ROOT)

from src.datasets.scene_dataset import DistillationSceneDataset

OPENSCENE_RAW_ROOT = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/openscene/scannet_3d')
PRECOMPUTED_ROOT = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/precomputed_logits')
OUT_PATH = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/student_checkpoints/class_weights.pt')

NUM_CLASSES = 20

train_dataset = DistillationSceneDataset('train', OPENSCENE_RAW_ROOT, PRECOMPUTED_ROOT)
print(f'[data] train scenes: {len(train_dataset)}')

class_counts = torch.zeros(NUM_CLASSES, dtype=torch.int64)

for idx in range(len(train_dataset)):
    sample = train_dataset[idx]
    valid_labels = sample['labels'][sample['valid_mask']]

    for c in range(NUM_CLASSES):
        class_counts[c] += (valid_labels == c).sum().item()

    if (idx + 1) % 200 == 0:
        print(f'  {idx + 1}/{len(train_dataset)} scenes counted')

print('\nclass counts:', class_counts.tolist())

# Rarer classes get a bigger weight; weights are normalized to average 1.
freq = class_counts.float() / class_counts.sum()
weights = 1.0 / freq.clamp_min(1e-6)
weights = torch.sqrt(weights)
weights = weights / weights.mean()

print('class weights:', weights.tolist())

torch.save(weights, OUT_PATH)
print(f'[saved] weights -> {OUT_PATH}')