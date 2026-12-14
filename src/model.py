"""U-Net for brain tumor segmentation.

The idea in three parts:
  1. Encoder (shrink): each step halves the image size and doubles the channels.
     The network trades "where" for "what" - it learns WHAT a tumor looks like.
  2. Decoder (grow back): each step doubles the size again until we are back at
     the input resolution, so we get one prediction per pixel.
  3. Skip connections: the encoder's feature maps at each size are copied across
     and glued onto the decoder at the same size. They carry the fine detail
     (sharp edges, exact position) that got lost while shrinking.
"""

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """(3x3 conv -> BatchNorm -> ReLU) twice. The basic building block."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    """Shrink: halve the size (max-pool), then learn features."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    """Grow: double the size, glue on the skip connection, then learn features."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
        # after concatenation: (in_ch // 2 from below) + (in_ch // 2 from the skip)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([skip, x], dim=1)  # <- the skip connection
        return self.conv(x)


class UNet(nn.Module):
    """
    in_channels=3  : the 3 MRI sequences (pre-contrast, FLAIR, post-contrast)
    out_channels=1 : one logit per pixel = "is this pixel tumor?"
    base=16        : channels in the first layer (16, 32, 64, 128, 256).
                     The original paper used 64; 16 is enough here and trains on a CPU.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base: int = 16):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]

        # Encoder - shrink
        self.inc = DoubleConv(in_channels, c[0])  # 128x128
        self.down1 = Down(c[0], c[1])              # 64x64
        self.down2 = Down(c[1], c[2])              # 32x32
        self.down3 = Down(c[2], c[3])              # 16x16
        self.down4 = Down(c[3], c[4])              # 8x8  (bottleneck)

        # Decoder - grow back
        self.up1 = Up(c[4], c[3])                  # 16x16
        self.up2 = Up(c[3], c[2])                  # 32x32
        self.up3 = Up(c[2], c[1])                  # 64x64
        self.up4 = Up(c[1], c[0])                  # 128x128

        self.out = nn.Conv2d(c[0], out_channels, kernel_size=1)

    def forward(self, x):
        s1 = self.inc(x)
        s2 = self.down1(s1)
        s3 = self.down2(s2)
        s4 = self.down3(s3)
        b = self.down4(s4)

        x = self.up1(b, s4)
        x = self.up2(x, s3)
        x = self.up3(x, s2)
        x = self.up4(x, s1)
        return self.out(x)  # raw logits; apply sigmoid to get probabilities


if __name__ == "__main__":
    # Quick shape check: python -m src.model
    model = UNet()
    x = torch.randn(2, 3, 128, 128)
    y = model(x)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"input {tuple(x.shape)} -> output {tuple(y.shape)}  |  {n_params:,} parameters")
