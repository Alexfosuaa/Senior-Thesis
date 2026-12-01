"""
Computes per-class weights for the training loss, based on how often each
class appears in the training set -- rarer classes get a higher weight.

w_c is proportional to 1 / sqrt(freq_c), normalized to mean 1.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.datasets.scene_dataset import DistillationSceneDataset
from src.paths import CLASS_WEIGHTS_PATH, PRECOMPUTED_ROOT, SCANNET_3D_DIR

NUM_CLASSES = 20

def main():
    dataset = DistillationSceneDataset('train', SCANNET_3D_DIR, PRECOMPUTED_ROOT)
    counts = torch.zeros(NUM_CLASSES, dtype=torch.int64)
    for i in range(len(dataset)):
        sample = dataset[i]
        labels = sample['labels'][sample['valid_mask']].long()
        counts += torch.bincount(labels, minlength=NUM_CLASSES)
        if (i + 1) % 200 == 0:
            print(f'{i + 1}/{len(dataset)} scenes')

    freq = counts.float() / counts.sum()
    weights = freq.clamp_min(1e-6).rsqrt()
    weights /= weights.mean()
    print('class counts:', counts.tolist())
    print('class weights:', weights.tolist())

    CLASS_WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(weights, CLASS_WEIGHTS_PATH)
    print(f'saved {CLASS_WEIGHTS_PATH}')


if __name__ == '__main__':
    main()