import MinkowskiEngine as ME
import torch

VOXEL_SIZE = 0.05

def student_forward(model, xyz, rgb, device, use_xyz_features=False):
    """
    Run the student on one scene and return per-point logits.

    Args:
        model: SimpleStudentUNet
        xyz: [N, 3] point positions
        rgb: [N, 3] point colors
        device: torch.device
        use_xyz_features: use RGB + centered XYZ if True,
                          RGB only if False

    Returns:
        [N, 20] per-point logits
    """

    xyz = torch.as_tensor(xyz, dtype=torch.float32).detach().cpu()
    rgb = torch.as_tensor(rgb, dtype=torch.float32).detach().cpu()

    if use_xyz_features:
        # Center coordinates around the mean position of the scene.
        centered_xyz = xyz - xyz.mean(dim=0, keepdim=True)

        # Six input channels: R, G, B, X, Y, Z
        features = torch.cat([rgb, centered_xyz], dim=1)
    else:
        # Original three-channel input.
        features = rgb

    quant_coords, quant_feats, unique_map, inverse_map = (
        ME.utils.sparse_quantize(
            xyz.numpy(),
            features=features.numpy(),
            quantization_size=VOXEL_SIZE,
            return_index=True,
            return_inverse=True
        )
    )

    batched_coords = ME.utils.batched_coordinates([quant_coords])
    batched_coords = batched_coords.to(device)

    feats_t = torch.from_numpy(quant_feats).float().to(device)

    x = ME.SparseTensor(
        feats_t,
        coordinates=batched_coords
    )

    voxel_logits = model(x)

    inverse_map = torch.as_tensor(
        inverse_map,
        dtype=torch.long,
        device=voxel_logits.device
    )

    point_logits = voxel_logits[inverse_map]

    return point_logits
