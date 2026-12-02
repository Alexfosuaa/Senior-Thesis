"""
Convert Pointcept-format Matterport3D regions to OpenScene's format.

Writes one (xyz, rgb, labels) .pth per region, the layout of data/scannet_3d:
xyz in meters, rgb in [-1, 1], labels in Matterport's 21-class order with 255
for unlabeled points.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.paths import MATTERPORT_3D_DIR, MOSAIC3D_MATTERPORT_DIR

IGNORE_LABEL = 255
NUM_CLASSES = 21

def convert_region(region_dir):
    # Pointcept arrays can be column-major; MinkowskiEngine needs C order
    xyz = np.ascontiguousarray(np.load(region_dir / 'coord.npy'), dtype=np.float32)
    rgb = np.ascontiguousarray(np.load(region_dir / 'color.npy'), dtype=np.float32) / 127.5 - 1
    
    labels = np.load(region_dir / 'segment.npy').astype(np.int64).reshape(-1)
    assert len(xyz) == len(rgb) == len(labels), region_dir.name
    assert labels.min() >= -1 and labels.max() < NUM_CLASSES, region_dir.name
    labels[labels < 0] = IGNORE_LABEL
    return xyz, rgb, labels

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--splits', nargs='+', default=['test'])
    args = p.parse_args()

    for split in args.splits:
        regions = sorted(d for d in (MOSAIC3D_MATTERPORT_DIR / split).iterdir() if d.is_dir())
        out_dir = MATTERPORT_3D_DIR / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, region in enumerate(regions, 1):
            out_path = out_dir / f'{region.name}.pth'
            if not out_path.exists():
                torch.save(convert_region(region), out_path)
            if i % 100 == 0:
                print(f'  {split}: {i}/{len(regions)}')
        print(f'{split}: {len(regions)} regions -> {out_dir}')

if __name__ == '__main__':
    main()