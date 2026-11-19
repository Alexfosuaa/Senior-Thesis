import os, sys
import numpy as np
import torch
import MinkowskiEngine as ME

sys.path.insert(0, os.getcwd())
from src.student.student_mink_unet import SimpleStudentUNet

torch.manual_seed(0)
np.random.seed(0)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

SCENE_PTH = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/openscene/scannet_3d/val/scene0011_00_vh_clean_2.pth')

print('--- loading real scene ---')
xyz, rgb, labels = torch.load(SCENE_PTH, map_location='cpu')
xyz = np.asarray(xyz, dtype=np.float32)
rgb = np.asarray(rgb, dtype=np.float32)
print('scene points:', xyz.shape[0])
print('xyz min/max per axis:', xyz.min(axis=0), xyz.max(axis=0))
print('rgb min/max:', rgb.min(), rgb.max())

voxel_size = 0.05
quant_coords, quant_feats = ME.utils.sparse_quantize(
    xyz, features=rgb, quantization_size=voxel_size
)
print('raw points:', xyz.shape[0], '-> unique voxels at stem resolution:', quant_coords.shape[0])

batched_coords = ME.utils.batched_coordinates([quant_coords])
feats_t = torch.from_numpy(quant_feats).float()

feats_t = feats_t.to(DEVICE)
batched_coords = batched_coords.to(DEVICE)
x = ME.SparseTensor(feats_t, coordinates=batched_coords)

print('--- building SimpleStudentUNet ---')
model = SimpleStudentUNet(in_channels=3, D=3).to(DEVICE)
model.eval()

print('--- running forward pass ---')
with torch.no_grad():
    out = model(x)

print('output shape:', out.shape)
print('expected: [{}, 20]'.format(quant_coords.shape[0]))
print('any NaN:', torch.isnan(out).any().item())
print('any Inf:', torch.isinf(out).any().item())

ok = (out.shape[0] == quant_coords.shape[0] and out.shape[1] == 20
      and not torch.isnan(out).any() and not torch.isinf(out).any())
print('\nALL CHECKS PASSED' if ok else '\nCHECK FAILED')