import MinkowskiEngine as ME
import torch

VOXEL_SIZE = 0.05

def student_forward(model, xyz, rgb, device):
    '''
    Runs the student on one scene's raw point cloud and returns per-point
    logits, expanded from voxel resolution back up to the full point count.

    Arg(s):
        model : SimpleStudentUNet
            the student model
        xyz : torch.Tensor[float32]
            [N, 3] point positions
        rgb : torch.Tensor[float32]
            [N, 3] point colors, used as input features
        device : torch.device
            device to run on
    Return(s):
        torch.Tensor[float32] : [N, 20] per-point student logits
    '''

    xyz_np = xyz.numpy()
    rgb_np = rgb.numpy()

    quant_coords, quant_feats, unique_map, inverse_map = ME.utils.sparse_quantize(
        xyz_np, features=rgb_np, quantization_size=VOXEL_SIZE,
        return_index=True, return_inverse=True)

    batched_coords = ME.utils.batched_coordinates([quant_coords])
    feats_t = torch.from_numpy(quant_feats).float().to(device)
    batched_coords = batched_coords.to(device)

    x = ME.SparseTensor(feats_t, coordinates=batched_coords)

    voxel_logits = model(x)          # [M, 20] - one row per voxel
    point_logits = voxel_logits[inverse_map]  # [N, 20] - expanded back to every point

    return point_logits