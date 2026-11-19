import numpy as np
import torch


def augment_point_cloud(xyz, rgb):
    '''
    Randomly rotates, scales, and jitters one scene's point cloud. Training-time
    only; never applied during validation or evaluation.

    Arg(s):
        xyz : torch.Tensor[float32]
            [N, 3] point positions
        rgb : torch.Tensor[float32]
            [N, 3] point colors, in [-1, 1] (OpenScene's preprocessing: rgb / 127.5 - 1)
    Return(s):
        torch.Tensor[float32] : [N, 3] augmented positions
        torch.Tensor[float32] : [N, 3] augmented colors
    '''

    xyz_np = xyz.numpy().copy()
    rgb_np = rgb.numpy().copy()

    # Random rotation around the vertical (z) axis.
    angle = np.random.uniform(0, 2 * np.pi)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    rotation = np.array([
        [cos_a, -sin_a, 0],
        [sin_a, cos_a, 0],
        [0, 0, 1],
    ], dtype=np.float32)
    xyz_np = xyz_np @ rotation.T

    # Random overall scale.
    scale = np.random.uniform(0.9, 1.1)
    xyz_np = xyz_np * scale

    # Small random jitter on position and color. Colors live in [-1, 1], so the
    # jitter is 0.04 (= 0.02 on a [0, 1] scale) and the clip keeps that range.
    xyz_np = xyz_np + np.random.normal(0, 0.01, size=xyz_np.shape).astype(np.float32)
    rgb_np = np.clip(rgb_np + np.random.normal(0, 0.04, size=rgb_np.shape).astype(np.float32), -1.0, 1.0)

    return torch.from_numpy(xyz_np), torch.from_numpy(rgb_np)