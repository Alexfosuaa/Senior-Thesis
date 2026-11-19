import os, sys
import numpy as np
import torch
from scipy.linalg import expm, norm

sys.path.insert(0, os.path.join('src', 'segmentation'))

from openscene_model import OpenSceneModel
import MinkowskiEngine as ME

CONFIG_PATH = 'external_src/segmentation/openscene/config/scannet/ours_openseg_pretrained.yaml'
SCANNET_3D_ROOT = os.path.expanduser('~/project_cpsc4900/cpsc4900_afo6/openscene/scannet_3d')
OUT_ROOT = os.path.expanduser('~/scratch_cpsc4900/cpsc4900_afo6/precomputed_logits/openscene_repeat5')

N_REPEATS = 5
# matches OpenScene's own Voxelizer augmentation bounds (dataset/voxelizer.py / point_loader.py)
ROTATION_AUGMENTATION_BOUND = ((-np.pi / 64, np.pi / 64),
                                (-np.pi / 64, np.pi / 64),
                                (-np.pi, np.pi))
SCALE_AUGMENTATION_BOUND = (0.9, 1.1)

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


def rotation_matrix_from_axis_angle(axis, theta):
    """Rodrigues' formula -- same construction OpenScene's Voxelizer uses."""
    axis = axis / norm(axis)
    return expm(np.cross(np.eye(3), axis * theta))


def sample_rigid_transformation(voxel_size, scale_bound, rotation_bound):
    """Reproduces Voxelizer.get_transformation_matrix(): an isotropic scale
    (with 1/voxel_size baked in) composed with 3 per-axis rotations, each
    with its own randomly drawn angle, multiplied together in random order."""
    scale = (1.0 / voxel_size) * np.random.uniform(*scale_bound)
    M_v = np.eye(4)
    np.fill_diagonal(M_v[:3, :3], scale)

    axes = [np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1])]
    rot_mats = []
    for axis, bound in zip(axes, rotation_bound):
        theta = np.random.uniform(*bound)
        R3 = rotation_matrix_from_axis_angle(axis, theta)
        R4 = np.eye(4)
        R4[:3, :3] = R3
        rot_mats.append(R4)
    np.random.shuffle(rot_mats)
    M_r = rot_mats[0] @ rot_mats[1] @ rot_mats[2]

    # scale first, then rotation -- matches OpenScene: rigid = M_r @ M_v
    return M_r @ M_v


def compute_scene_logits_one_pass(model, coords, feats_t, voxel_size, text_features, device):
    """One augmented forward pass: random scale+rotation draw, then quantize."""
    n_points = coords.shape[0]
    homo_coords = np.concatenate([coords, np.ones((n_points, 1))], axis=1)

    rigid_transformation = sample_rigid_transformation(
        voxel_size, SCALE_AUGMENTATION_BOUND, ROTATION_AUGMENTATION_BOUND)
    coords_aug = np.floor(homo_coords @ rigid_transformation.T[:, :3])
    min_coords = coords_aug.min(0)
    coords_aug = np.floor(coords_aug - min_coords)

    unique_coords, unique_map, inverse_map = ME.utils.sparse_quantize(
        coords_aug, return_index=True, return_inverse=True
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


def compute_scene_logits(model, scene_pth, voxel_size, text_features, device, n_repeats):
    """n_repeats augmented forward passes, SUMMED (matches OpenScene's
    `store = pred + store`; sum vs. mean give the same argmax, so this is
    equivalent to their final prediction)."""
    coords, colors, labels = torch.load(scene_pth, map_location='cpu')
    coords = np.asarray(coords)
    n_points = coords.shape[0]
    feats_t = torch.ones((n_points, 3), dtype=torch.float32)

    total = None
    for rep_i in range(n_repeats):
        logits_per_point = compute_scene_logits_one_pass(
            model, coords, feats_t, voxel_size, text_features, device,
        )
        total = logits_per_point if total is None else total + logits_per_point
    return total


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

        logits = compute_scene_logits(model, scene_pth, voxel_size, text_features, device, N_REPEATS)
        torch.save(logits, out_path)

        if (i + 1) % 100 == 0:
            print('  {}: {}/{}'.format(split, i + 1, len(scene_ids)))

    print('{} done.'.format(split))

print('\nALL SPLITS DONE')