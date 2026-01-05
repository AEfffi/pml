import torch
import torch.nn as nn


class EncoderBlock(nn.Module):
    """Simple encoder block."""
    def __init__(self, in_channels, out_channels):
        super(EncoderBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        return self.pool(self.conv(x))


class DecoderBlock(nn.Module):
    """Simple decoder block."""
    def __init__(self, in_channels, out_channels):
        super(DecoderBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class AttentionBlock(nn.Module):
    """Attention block using multi-head attention."""
    def __init__(self, in_channels, num_heads, num_head_channels):
        super(AttentionBlock, self).__init__()
        self.num_heads = num_heads
        self.qkv_proj = nn.Linear(in_channels, 3 * in_channels)
        self.out_proj = nn.Linear(in_channels, in_channels)

    def forward(self, x):
        batch, channels, height, width = x.shape
        x_flat = x.view(batch, channels, -1).permute(0, 2, 1)  # B, HW, C
        qkv = self.qkv_proj(x_flat).chunk(3, dim=-1)  # Split into Q, K, V
        q, k, v = qkv
        attn = (q @ k.transpose(-2, -1)) * (channels ** -0.5)
        attn = torch.softmax(attn, dim=-1)
        x_out = (attn @ v).permute(0, 2, 1).reshape(batch, channels, height, width)
        return x + self.out_proj(x_out)


class ConvBlock(nn.Module):
    """Simple bottleneck convolutional block."""
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class Downsample(nn.Module):
    """Downsample block."""
    def __init__(self, in_channels, out_channels, conv_resample=False):
        super(Downsample, self).__init__()
        if conv_resample:
            self.down = nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)
        else:
            self.down = nn.MaxPool2d(kernel_size=2)

    def forward(self, x):
        return self.down(x)


class Upsample(nn.Module):
    """Upsample block."""
    def __init__(self, in_channels, out_channels, conv_resample=False):
        super(Upsample, self).__init__()
        if conv_resample:
            self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)
        else:
            self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)

    def forward(self, x):
        return self.up(x)


class UNet(nn.Module):
    """U-Net architecture."""
    def __init__(self,
                 input_channels=32,
                 output_channels=32,
                 num_res_blocks=2,
                 channel_mult=(1, 2, 3, 4),
                 base_channels=8,
                 num_heads=4,
                 num_head_channels=64,
                 attention_resolution=(16, 8),
                 conv_resample=False):
        super(UNet, self).__init__()

        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.attention_blocks = nn.ModuleDict()

        in_channels = input_channels
        ds = 1  # Downsample tracker

        # Encoder
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                out_channels = int(base_channels * mult)
                self.encoders.append(EncoderBlock(in_channels, out_channels))
                in_channels = out_channels

                if ds in attention_resolution:
                    self.attention_blocks[f"attn_down_{ds}"] = AttentionBlock(
                        in_channels, num_heads, num_head_channels
                    )

            if level != len(channel_mult) - 1:
                self.encoders.append(Downsample(in_channels, in_channels, conv_resample))
                ds *= 2

        # Bottleneck
        self.bottleneck = ConvBlock(in_channels, in_channels * 2)

        # Decoder
        reversed_channel_mult = channel_mult[::-1]
        for level, mult in enumerate(reversed_channel_mult):
            for _ in range(num_res_blocks):
                out_channels = int(base_channels * mult)
                self.decoders.append(DecoderBlock(in_channels, out_channels))
                in_channels = out_channels

                if ds in attention_resolution:
                    self.attention_blocks[f"attn_up_{ds}"] = AttentionBlock(
                        in_channels, num_heads, num_head_channels
                    )

            if level != len(reversed_channel_mult) - 1:
                self.decoders.append(Upsample(in_channels, in_channels // 2, conv_resample))
                in_channels //= 2
                ds //= 2

        # Output
        self.output_layer = nn.Conv2d(in_channels, output_channels, kernel_size=1)

    def forward(self, x):
        skips = []

        # Encoding path
        for encoder in self.encoders:
            x = encoder(x)
            if f"attn_down_{x.shape[-1]}" in self.attention_blocks:
                x = self.attention_blocks[f"attn_down_{x.shape[-1]}"](x)
            skips.append(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoding path
        for decoder in self.decoders:
            skip = skips.pop()
            x = decoder(x, skip)
            if f"attn_up_{x.shape[-1]}" in self.attention_blocks:
                x = self.attention_blocks[f"attn_up_{x.shape[-1]}"](x)

        # Output
        return self.output_layer(x)