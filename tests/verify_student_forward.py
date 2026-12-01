"""
Check the student forward pass on one ScanNet val scene: [N, 20] finite logits.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import SCANNET_3D_DIR
from src.student.student_forward import student_forward
from src.student.student_mink_unet import SimpleStudentUNet

SCENE = 'scene0011_00'

def main():
    torch.manual_seed(0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    xyz, rgb, _ = torch.load(SCANNET_3D_DIR / 'val' / f'{SCENE}_vh_clean_2.pth', map_location='cpu')
    xyz = np.asarray(xyz, dtype=np.float32)
    rgb = np.asarray(rgb, dtype=np.float32)
    assert rgb.min() >= -1 and rgb.max() <= 1, 'expected rgb in [-1, 1]'

    model = SimpleStudentUNet(in_channels=3, D=3).to(device).eval()
    with torch.no_grad():
        logits = student_forward(model, xyz, rgb, device)

    assert logits.shape == (len(xyz), 20), logits.shape
    assert torch.isfinite(logits).all(), 'non-finite logits'
    print(f'points: {len(xyz)}, logits: {tuple(logits.shape)}')
    print('pass')

if __name__ == '__main__':
    main()