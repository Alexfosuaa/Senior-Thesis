import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join('src', 'segmentation'))

from openscene_model import OpenSceneModel
import MinkowskiEngine as ME

CONFIG_PATH = 'external_src/segmentation/openscene/config/scannet/ours_openseg_pretrained.yaml'
SCANNET_3D_ROOT = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/openscene/scannet_3d')
OUT_ROOT = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/precomputed_logits/openscene')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('device:', device)

print('--- building OpenSceneModel ---')
model = OpenSceneModel(
    dataset_name='scannet',
    config_path=CONFIG_PATH,
    model_restore_path=None,
    device=device,
)
print('resolved model_path:', model.config.model_path)

voxel_size = model.config.voxel_size

print('--- computing text features (once, reused for every scene) ---')
text_features = model.get_text_features()

def compute_scene_logits(model, scene_pth, voxel_size, text_features, device):
    """Run one scene's point cloud through OpenScene and return its [N, 20] logits as a CPU tensor."""
    coords, colors, labels = torch.load(scene_pth, map_location='cpu')
    coords = np.asarray(coords)
    n_points = coords.shape[0]

    feats_t = torch.ones((n_points, 3), dtype=torch.float32)

    coords_vox = np.floor(coords / voxel_size)
    unique_coords, unique_map, inverse_map = ME.utils.sparse_quantize(
        coords_vox, return_index=True, return_inverse=True
    )
    feats_unique = feats_t[unique_map]
    coords_batched = ME.utils.batched_coordinates([unique_coords])
    sinput = ME.SparseTensor(feats_unique, coordinates=coords_batched, device=device)

    with torch.no_grad():
        point_features = model.forward(sinput)

    logits = point_features.float() @ text_features.float().t()
    logits_per_point = logits[inverse_map]
    assert logits_per_point.shape[0] == n_points
    return logits_per_point.detach().cpu()

for split in ['train', 'val']:
    split_list_file = os.path.join(SCANNET_3D_ROOT, 'scannetv2_{}.txt'.format(split))
    with open(split_list_file, 'r') as f:
        scene_ids = [line.strip() for line in f if line.strip()]

    out_dir = os.path.join(OUT_ROOT, split)
    os.makedirs(out_dir, exist_ok=True)

    print('--- {} : {} scenes ---'.format(split, len(scene_ids)))
    for i, scene_id in enumerate(scene_ids):
        out_path = os.path.join(out_dir, scene_id + '_vh_clean_2.pt')
        if os.path.exists(out_path):
            continue

        scene_pth = os.path.join(SCANNET_3D_ROOT, split, scene_id + '_vh_clean_2.pth')
        if not os.path.exists(scene_pth):
            print('MISSING:', scene_pth)
            continue

        logits = compute_scene_logits(model, scene_pth, voxel_size, text_features, device)
        torch.save(logits, out_path)

        if (i + 1) % 100 == 0:
            print('  {}: {}/{}'.format(split, i + 1, len(scene_ids)))

    print('{} done.'.format(split))

print('\nALL SPLITS DONE')