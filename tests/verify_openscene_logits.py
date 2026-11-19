import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join('src', 'segmentation'))

from openscene_model import OpenSceneModel
import MinkowskiEngine as ME

CONFIG_PATH = 'external_src/segmentation/openscene/config/scannet/ours_openseg_pretrained.yaml'
SCENE_PTH = '/home/cpsc4900_afo6/scratch_cpsc4900/cpsc4900_afo6/openscene/scannet_3d/val/scene0011_00_vh_clean_2.pth'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device:', device)

model = OpenSceneModel(
    dataset_name='scannet',
    config_path=CONFIG_PATH,
    model_restore_path=None,
    device=device,
)
print('resolved model_path:', model.config.model_path)

coords, colors, labels = torch.load(SCENE_PTH, map_location='cpu')
coords = np.asarray(coords)
n_points = coords.shape[0]
print('n_points (original):', n_points)

feats_t = torch.ones((n_points, 3), dtype=torch.float32)

voxel_size = model.config.voxel_size
coords_vox = np.floor(coords / voxel_size)
unique_coords, unique_map, inverse_map = ME.utils.sparse_quantize(
    coords_vox, return_index=True, return_inverse=True
)
feats_unique = feats_t[unique_map]
coords_batched = ME.utils.batched_coordinates([unique_coords])
sinput = ME.SparseTensor(feats_unique, coordinates=coords_batched, device=device)

with torch.no_grad():
    point_features = model.forward(sinput)
print('point_features shape (unique voxels):', point_features.shape)

text_features = model.get_text_features()

logits = point_features.float() @ text_features.float().t()
logits_per_point = logits[inverse_map]
preds_per_point = torch.max(logits_per_point, 1)[1]
print('logits_per_point shape:', logits_per_point.shape)
assert logits_per_point.shape[0] == n_points

print('\n--- sample output check ---')
print('class order:', model.class_names)
print('logits for point 0:', logits_per_point[0].tolist())
print('logits min/max/mean:', logits_per_point.min().item(), logits_per_point.max().item(), logits_per_point.mean().item())
print('any NaN:', torch.isnan(logits_per_point).any().item())
print('any Inf:', torch.isinf(logits_per_point).any().item())
print('number of distinct predicted classes across all points:', len(torch.unique(preds_per_point)))

labels_t = torch.as_tensor(np.asarray(labels)).long()
valid_mask = labels_t != 255

print('\n--- ground truth comparison ---')
correct = (preds_per_point.cpu()[valid_mask] == labels_t[valid_mask]).sum().item()
total = valid_mask.sum().item()
print('per-point accuracy:', correct / total if total > 0 else float('nan'))