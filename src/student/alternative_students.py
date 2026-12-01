'''
Alternative 20-class ScanNet students.

resunet           sparse residual U-Net (MinkowskiEngine)
latent_attention  the same U-Net with 16 learned bottleneck tokens
point_pyramid     multi-scale voxel-pooling point network (PyTorch only)

forward_student returns [N, 20] logits in input point order for all three.
'''
import MinkowskiEngine as ME
import torch
from torch import nn

from src.student.student_forward import student_forward

def _conv_bn_relu(conv, channels):
    return nn.Sequential(conv, ME.MinkowskiBatchNorm(channels), ME.MinkowskiReLU(inplace=True))

def _down(in_ch, out_ch, D):
    return _conv_bn_relu(ME.MinkowskiConvolution(in_ch, out_ch, kernel_size=2, stride=2, dimension=D), out_ch)

def _up(in_ch, out_ch, D):
    return _conv_bn_relu(ME.MinkowskiConvolutionTranspose(in_ch, out_ch, kernel_size=2, stride=2, dimension=D), out_ch)

def _blocks(in_ch, out_ch, D):
    return nn.Sequential(SparseResidualBlock(in_ch, out_ch, D), SparseResidualBlock(out_ch, out_ch, D))

class SparseResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, D=3):
        super().__init__()
        self.conv1 = ME.MinkowskiConvolution(in_ch, out_ch, kernel_size=3, stride=1, dimension=D)
        self.bn1 = ME.MinkowskiBatchNorm(out_ch)
        self.conv2 = ME.MinkowskiConvolution(out_ch, out_ch, kernel_size=3, stride=1, dimension=D)
        self.bn2 = ME.MinkowskiBatchNorm(out_ch)
        self.skip = nn.Identity() if in_ch == out_ch else nn.Sequential(
            ME.MinkowskiConvolution(in_ch, out_ch, kernel_size=1, stride=1, dimension=D),
            ME.MinkowskiBatchNorm(out_ch))
        self.relu = ME.MinkowskiReLU(inplace=True)

    def forward(self, x):
        identity = self.skip(x)
        y = self.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.relu(y + identity)

class LatentBottleneckAttention(nn.Module):
    '''
    Cross-attention through K learned latents, so cost is linear in N.
    '''
    def __init__(self, channels, num_latents=16, heads=8):
        super().__init__()
        assert channels % heads == 0
        self.latents = nn.Parameter(torch.randn(1, num_latents, channels) * 0.02)
        self.in_norm = nn.LayerNorm(channels)
        self.latent_norm = nn.LayerNorm(channels)
        self.to_latents = nn.MultiheadAttention(channels, heads)
        self.to_points = nn.MultiheadAttention(channels, heads)
        self.out_norm = nn.LayerNorm(channels)
        self.gain = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        if x.C.shape[0] and torch.unique(x.C[:, 0]).numel() != 1:
            raise ValueError('latent attention expects one scene per forward pass')
        # Sequence-first tensors: [N, 1, C] points, [K, 1, C] latents
        points = self.in_norm(x.F).unsqueeze(1)
        latents = self.latents.transpose(0, 1)
        update, _ = self.to_latents(latents, points, points, need_weights=False)
        latents = self.latent_norm(latents + update)
        context, _ = self.to_points(points, latents, latents, need_weights=False)
        features = x.F + torch.tanh(self.gain) * self.out_norm(context.squeeze(1))
        return ME.SparseTensor(features=features, coordinate_map_key=x.coordinate_map_key,
                               coordinate_manager=x.coordinate_manager)

class SparseAlternativeUNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=20, width=32, attention=False, D=3):
        super().__init__()
        w = width
        self.stem = _conv_bn_relu(ME.MinkowskiConvolution(in_channels, w, kernel_size=3, stride=1, dimension=D), w)
        self.enc0 = _blocks(w, w, D)
        self.down1 = _down(w, 2 * w, D)
        self.enc1 = _blocks(2 * w, 2 * w, D)
        self.down2 = _down(2 * w, 4 * w, D)
        self.enc2 = _blocks(4 * w, 4 * w, D)
        self.down3 = _down(4 * w, 8 * w, D)
        self.mid = _blocks(8 * w, 8 * w, D)
        self.attn = LatentBottleneckAttention(8 * w) if attention else nn.Identity()
        self.up2 = _up(8 * w, 4 * w, D)
        self.dec2 = _blocks(8 * w, 4 * w, D)
        self.up1 = _up(4 * w, 2 * w, D)
        self.dec1 = _blocks(4 * w, 2 * w, D)
        self.up0 = _up(2 * w, w, D)
        self.dec0 = _blocks(2 * w, w, D)
        self.head = ME.MinkowskiConvolution(w, num_classes, kernel_size=1, stride=1, dimension=D)

    def forward(self, x):
        s0 = self.enc0(self.stem(x))
        s1 = self.enc1(self.down1(s0))
        s2 = self.enc2(self.down2(s1))
        x = self.attn(self.mid(self.down3(s2)))
        x = self.dec2(ME.cat(self.up2(x), s2))
        x = self.dec1(ME.cat(self.up1(x), s1))
        x = self.dec0(ME.cat(self.up0(x), s0))
        return self.head(x)

def _voxel_means(xyz, features, voxel_size):
    '''
    Average xyz and features per voxel; also return the point-to-voxel index.
    '''
    coords = torch.floor(xyz / voxel_size).long()
    _, inverse = torch.unique(coords, dim=0, sorted=True, return_inverse=True)
    count = int(inverse.max().item()) + 1
    counts = torch.bincount(inverse, minlength=count).to(features.dtype).unsqueeze(-1).clamp_min_(1)
    pooled_features = features.new_zeros((count, features.shape[-1])).index_add_(0, inverse, features) / counts
    pooled_xyz = xyz.new_zeros((count, 3)).index_add_(0, inverse, xyz) / counts
    return pooled_xyz, pooled_features, inverse

class PointContextBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(width * 2, width), nn.LayerNorm(width), nn.GELU(),
            nn.Linear(width, width), nn.LayerNorm(width))
        self.act = nn.GELU()

    def forward(self, features, context):
        return self.act(features + self.net(torch.cat([features, context], dim=1)))

class PointPyramidStudent(nn.Module):
    '''
    5 cm voxel features with pooled context at 10, 40 and 120 cm plus a
    scene-wide summary.
    '''
    def __init__(self, num_classes=20, width=192):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(6, width), nn.LayerNorm(width), nn.GELU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.GELU())
        self.context_blocks = nn.ModuleList([PointContextBlock(width) for _ in range(4)])
        self.head = nn.Sequential(
            nn.Linear(width, width), nn.LayerNorm(width), nn.GELU(),
            nn.Linear(width, num_classes))

    def forward_points(self, xyz, rgb, device, voxel_size=0.05):
        xyz = torch.as_tensor(xyz, dtype=torch.float32, device=device)
        rgb = torch.as_tensor(rgb, dtype=torch.float32, device=device)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or rgb.shape != xyz.shape:
            raise ValueError('expected xyz and rgb of shape [N, 3]')
        # Accept [0, 255] or [0, 1] colors as well as [-1, 1]
        if rgb.detach().max() > 1.5:
            rgb = rgb / 127.5 - 1.0
        elif rgb.detach().min() >= 0:
            rgb = rgb * 2.0 - 1.0

        voxel_xyz, voxel_rgb, inverse = _voxel_means(xyz, rgb, voxel_size)
        centered = voxel_xyz - voxel_xyz.mean(0, keepdim=True)
        centered = centered / voxel_xyz.std(0, keepdim=True, unbiased=False).clamp_min(0.5)
        h = self.embed(torch.cat([voxel_rgb, centered], dim=1))
        for scale, block in zip((0.10, 0.40, 1.20), self.context_blocks[:3]):
            _, means, which = _voxel_means(voxel_xyz, h, scale)
            h = block(h, means[which])
        h = self.context_blocks[3](h, h.mean(0, keepdim=True).expand_as(h))
        return self.head(h)[inverse]

class _FeaturesOnly(nn.Module):
    '''
    Adapts a sparse network to student_forward, checking voxel order is preserved.
    '''
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, sparse_input):
        output = self.backbone(sparse_input)
        if output.F.shape[0] != sparse_input.F.shape[0] or not torch.equal(output.C, sparse_input.C):
            raise RuntimeError('sparse output order does not match input voxel order')
        return output.F

def build_student(architecture, width=None):
    if architecture == 'resunet':
        return SparseAlternativeUNet(width=width or 32)
    if architecture == 'latent_attention':
        return SparseAlternativeUNet(width=width or 32, attention=True)
    if architecture == 'point_pyramid':
        return PointPyramidStudent(width=width or 192)
    raise ValueError(f'unknown architecture: {architecture}')

def forward_student(model, architecture, xyz, rgb, device):
    if architecture == 'point_pyramid':
        return model.forward_points(xyz, rgb, device)
    return student_forward(_FeaturesOnly(model), xyz, rgb, device)