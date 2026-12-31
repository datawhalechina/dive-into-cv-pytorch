import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """两个3×3卷积，每个卷积后接ReLU。"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class MiniUNet(nn.Module):
    """
    输入：[B, 3, 256, 256]
    输出：[B, 1, 256, 256]，输出为logits，尚未经过Sigmoid。
    """

    def __init__(self):
        super().__init__()

        # 输入图像尺寸为256 * 256

        # Encoder：256×256 -> 128×128 -> 64×64
        self.enc1 = ConvBlock(3, 16)
        self.enc2 = ConvBlock(16, 32)
        self.enc3 = ConvBlock(32, 64)

        # 每次池化后缩小一半
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Decoder：上采样后与Encoder对应层特征拼接
        self.dec2 = ConvBlock(64 + 32, 32)
        self.dec1 = ConvBlock(32 + 16, 16)

        self.output = nn.Conv2d(16, 1, kernel_size=1)

    def forward(self, x):
        x1 = self.enc1(x)                 # [B, 16, 256, 256]
        x2 = self.enc2(self.pool(x1))     # [B, 32, 128, 128]
        x3 = self.enc3(self.pool(x2))     # [B, 64, 64, 64]

        # 上采样 (双线性插值法)
        up2 = F.interpolate(
            x3, size=x2.shape[-2:], mode="bilinear", align_corners=False
        )  # [B, 64, 128, 128]
        d2 = self.dec2(torch.cat([up2, x2], dim=1))  # [B, 32, 128, 128]

        # 上采样 (双线性插值法)
        up1 = F.interpolate(
            d2, size=x1.shape[-2:], mode="bilinear", align_corners=False
        )  # [B, 32, 256, 256]
        d1 = self.dec1(torch.cat([up1, x1], dim=1))  # [B, 16, 256, 256]

        return self.output(d1)
