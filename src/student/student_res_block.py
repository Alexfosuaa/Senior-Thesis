import torch.nn as nn

import MinkowskiEngine as ME

class SimpleResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, D=3):
        super().__init__()
        self.conv1 = ME.MinkowskiConvolution(
            in_channels, out_channels, kernel_size=3, stride=1, dimension=D)
        self.bn1 = ME.MinkowskiBatchNorm(out_channels)
        
        self.conv2 = ME.MinkowskiConvolution(
            out_channels, out_channels, kernel_size=3, stride=1, dimension=D)
        self.bn2 = ME.MinkowskiBatchNorm(out_channels)
        
        self.relu = ME.MinkowskiReLU(inplace=True)
        
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                ME.MinkowskiConvolution(in_channels, out_channels, kernel_size=1, dimension=D),
                ME.MinkowskiBatchNorm(out_channels),
            )
        else:
            self.shortcut = None
        
    def forward(self, x):
        identity = self.shortcut(x) if self.shortcut is not None else x 
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x + identity)
        
        return x