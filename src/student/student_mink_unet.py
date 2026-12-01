import MinkowskiEngine as ME
import torch.nn as nn
from src.student.student_res_block import SimpleResBlock

class SimpleStudentUNet(nn.Module):
    INIT_DIM = 32
    ENC_CHANNELS = (48, 64, 128, 256)
    DEC_CHANNELS = (128, 64, 48, 32)
    NUM_CLASSES = 20

    def __init__(self, in_channels=3, D=3, width_mult=1.0):
        super().__init__()

        # Scale every channel count; 1.125 gives the wide student
        self.base_channels = round(self.INIT_DIM * width_mult)
        self.ENC_CHANNELS = tuple(round(c * width_mult) for c in self.ENC_CHANNELS)
        self.DEC_CHANNELS = tuple(round(c * width_mult) for c in self.DEC_CHANNELS)

        self.conv0p1s1 = ME.MinkowskiConvolution(
            in_channels, self.base_channels, kernel_size=3, dimension=D)
        self.bn0 = ME.MinkowskiBatchNorm(self.base_channels)

        # Encoder stage 1: p1 -> p2
        self.conv1p1s2 = ME.MinkowskiConvolution(
            self.base_channels, self.base_channels, kernel_size=2, stride=2, dimension=D)
        self.bn1 = ME.MinkowskiBatchNorm(self.base_channels)
        self.block1 = SimpleResBlock(self.base_channels, self.ENC_CHANNELS[0], D=D)

        # Encoder stage 2: p2 -> p4
        self.conv2p2s2 = ME.MinkowskiConvolution(
            self.ENC_CHANNELS[0], self.ENC_CHANNELS[0], kernel_size=2, stride=2, dimension=D)
        self.bn2 = ME.MinkowskiBatchNorm(self.ENC_CHANNELS[0])
        self.block2 = SimpleResBlock(self.ENC_CHANNELS[0], self.ENC_CHANNELS[1], D=D)

        # Encoder stage 3: p4 -> p8
        self.conv3p4s2 = ME.MinkowskiConvolution(
            self.ENC_CHANNELS[1], self.ENC_CHANNELS[1], kernel_size=2, stride=2, dimension=D)
        self.bn3 = ME.MinkowskiBatchNorm(self.ENC_CHANNELS[1])
        self.block3 = SimpleResBlock(self.ENC_CHANNELS[1], self.ENC_CHANNELS[2], D=D)

        # Encoder stage 4 (bottleneck): p8 -> p16
        self.conv4p8s2 = ME.MinkowskiConvolution(
            self.ENC_CHANNELS[2], self.ENC_CHANNELS[2], kernel_size=2, stride=2, dimension=D)
        self.bn4 = ME.MinkowskiBatchNorm(self.ENC_CHANNELS[2])
        self.block4 = SimpleResBlock(self.ENC_CHANNELS[2], self.ENC_CHANNELS[3], D=D)

        # Decoder stage 1: p16 -> p8
        self.convtr4p16s2 = ME.MinkowskiConvolutionTranspose(
            self.ENC_CHANNELS[3], self.DEC_CHANNELS[0], kernel_size=2, stride=2, dimension=D)
        self.bntr4 = ME.MinkowskiBatchNorm(self.DEC_CHANNELS[0])
        self.block5 = SimpleResBlock(self.DEC_CHANNELS[0] + self.ENC_CHANNELS[2], self.DEC_CHANNELS[0], D=D)

        # Decoder stage 2: p8 -> p4
        self.convtr5p8s2 = ME.MinkowskiConvolutionTranspose(
            self.DEC_CHANNELS[0], self.DEC_CHANNELS[1], kernel_size=2, stride=2, dimension=D)
        self.bntr5 = ME.MinkowskiBatchNorm(self.DEC_CHANNELS[1])
        self.block6 = SimpleResBlock(self.DEC_CHANNELS[1] + self.ENC_CHANNELS[1], self.DEC_CHANNELS[1], D=D)

        # Decoder stage 3: p4 -> p2
        self.convtr6p4s2 = ME.MinkowskiConvolutionTranspose(
            self.DEC_CHANNELS[1], self.DEC_CHANNELS[2], kernel_size=2, stride=2, dimension=D)
        self.bntr6 = ME.MinkowskiBatchNorm(self.DEC_CHANNELS[2])
        self.block7 = SimpleResBlock(self.DEC_CHANNELS[2] + self.ENC_CHANNELS[0], self.DEC_CHANNELS[2], D=D)

        # Decoder stage 4: p2 -> p1
        self.convtr7p2s2 = ME.MinkowskiConvolutionTranspose(
            self.DEC_CHANNELS[2], self.DEC_CHANNELS[3], kernel_size=2, stride=2, dimension=D)
        self.bntr7 = ME.MinkowskiBatchNorm(self.DEC_CHANNELS[3])
        self.block8 = SimpleResBlock(self.DEC_CHANNELS[3] + self.base_channels, self.DEC_CHANNELS[3], D=D)

        self.final = ME.MinkowskiConvolution(
            self.DEC_CHANNELS[3], self.NUM_CLASSES, kernel_size=1, dimension=D)

        self.relu = ME.MinkowskiReLU(inplace=True)

    def forward(self, x):
        out = self.conv0p1s1(x)
        out = self.bn0(out)
        out_p1 = self.relu(out)

        out = self.conv1p1s2(out_p1)
        out = self.bn1(out)
        out = self.relu(out)
        out_b1p2 = self.block1(out)

        out = self.conv2p2s2(out_b1p2)
        out = self.bn2(out)
        out = self.relu(out)
        out_b2p4 = self.block2(out)

        out = self.conv3p4s2(out_b2p4)
        out = self.bn3(out)
        out = self.relu(out)
        out_b3p8 = self.block3(out)

        out = self.conv4p8s2(out_b3p8)
        out = self.bn4(out)
        out = self.relu(out)
        out_b4p16 = self.block4(out)

        # Decoder stage 1: p16 -> p8
        out = self.convtr4p16s2(out_b4p16)
        out = self.bntr4(out)
        out = self.relu(out)
        out = ME.cat(out, out_b3p8)
        out = self.block5(out)

        # Decoder stage 2: p8 -> p4
        out = self.convtr5p8s2(out)
        out = self.bntr5(out)
        out = self.relu(out)
        out = ME.cat(out, out_b2p4)
        out = self.block6(out)

        # Decoder stage 3: p4 -> p2
        out = self.convtr6p4s2(out)
        out = self.bntr6(out)
        out = self.relu(out)
        out = ME.cat(out, out_b1p2)
        out = self.block7(out)

        # Decoder stage 4: p2 -> p1
        out = self.convtr7p2s2(out)
        out = self.bntr7(out)
        out = self.relu(out)
        out = ME.cat(out, out_p1)
        out = self.block8(out)

        return self.final(out).F