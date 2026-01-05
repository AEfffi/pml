import torch
import torch.nn as nn
from torch.nn.functional import bilinear
import math

class Model(nn.Module):

    def __init__(self, in_channels=3, out_channels=3, depth=2, bottleneck_size=4, embedding_dim=64):
        super().__init__()
        self.depth = depth
        self.start_block = self.ConvBlock(in_channels, 64, num_groups=8)
        self.downsamplers = nn.ModuleList([
            self.DownsampleBlock(64 * (2**i), 64 * (2**i)*2, embedding_dim, num_groups=8) 
            for i in range(0, depth)
        ])
        self.upsamplers = nn.ModuleList([
            self.UpsampleBlock(64 * (2**i), 32 * (2**(i-1)), embedding_dim, num_groups=8) 
            for i in range(depth, 0, -1)
        ])
        self.convs_down = nn.ModuleList([
            self.ConvBlock(64 * (2**i)*2, 64 * (2**i)*2, num_groups=8) 
            for i in range(0, depth)
        ])
        self.convs_up = nn.ModuleList([
            self.ConvBlock(32 * (2**(i-1)), 32 * (2**(i-1)), num_groups=8) 
            for i in range(depth, 0, -1)
        ])
        # Optional: Self-Attention nur im Bottleneck oder an spezifischen Stellen
        # self.bottleneck_attn = self.SelfAttentionBlock(64 * (2**depth), num_heads=4)
        self.bottleneck = nn.ModuleList([
            self.ConvBlock(64 * (2**depth), 64 * (2**depth), num_groups=8) 
            for _ in range(bottleneck_size)
        ])
        self.last_bottleneck = self.ConvBlock(64 * (2**depth), 64 * (2**(depth-1)), num_groups=8)
        self.end_block = self.ConvBlock(32, out_channels, num_groups=8)

    def forward(self, x, t):
        # 1) Start
        x = self.start_block(x)

        # 2) Encoder / Down
        skips = []
        for i in range(self.depth):
            skips.append(x)
            x = self.downsamplers[i](x, t)
            # Optional: Self-Attention im Downsampling
            # x = self.bottleneck_attn(x)
            x = self.convs_down[i](x)

        # 3) Bottleneck
        for i in range(len(self.bottleneck)):
            x = self.bottleneck[i](x)
        x = self.last_bottleneck(x)

        # Optional: Self-Attention im Bottleneck
        # x = self.self_attn(x)

        # 4) Decoder / Up
        for i in range(self.depth):
            x = self.upsamplers[i](x, skips[self.depth - i - 1], t)
            # Optional: Self-Attention im Upsampling
            # x = self.bottleneck_attn(x)
            x = self.convs_up[i](x)

        # 5) End
        x = self.end_block(x)
        return x


    class ConvBlock(nn.Module):
        def __init__(self, in_channels, out_channels, num_groups=8):
            super().__init__()
            self.in_channels = in_channels
            self.out_channels = out_channels

            self.first_conv = nn.Conv2d(
                in_channels, out_channels, kernel_size=3, padding=1
            )
            self.second_conv = nn.Conv2d(
                out_channels, out_channels, kernel_size=3, padding=1
            )
            self.norm = nn.GroupNorm(num_groups, self.out_channels)
            self.activation = nn.SiLU()
            self.res = nn.Conv2d(
                in_channels, out_channels, kernel_size=1
            ) if in_channels != out_channels else nn.Identity()

            # Initialisierung
            nn.init.kaiming_normal_(self.first_conv.weight, nonlinearity='relu')
            nn.init.kaiming_normal_(self.second_conv.weight, nonlinearity='relu')
            if isinstance(self.res, nn.Conv2d):
                nn.init.kaiming_normal_(self.res.weight, nonlinearity='relu')

        def forward(self, x):
            residual = self.res(x)
            x = self.first_conv(x)
            x = self.norm(x)
            x = self.activation(x)
            x = self.second_conv(x)
            x = self.norm(x)  # Entfernen der zweiten Aktivierung
            return x + residual


    class DownsampleBlock(nn.Module):
        """
        Ersetzt MaxPool2d durch strided Conv => Downsampling
        FiLM-Style Zeit-Integration: scale+shift
        """
        def __init__(self, in_channels, out_channels, embedding_dim, num_groups=8):
            super().__init__()
            self.in_channels = in_channels
            self.out_channels = out_channels
            # Stride=2 => verkleinert H,W um Faktor 2
            self.down = nn.Conv2d(
                in_channels, out_channels,
                kernel_size=4, stride=2, padding=1
            )
            self.first_conv_block = Model.ConvBlock(out_channels, out_channels, num_groups=num_groups)
            self.second_conv_block = Model.ConvBlock(out_channels, out_channels, num_groups=num_groups)

            # Wir wollen scale+shift => also 2*out_channels
            self.time_embedding = Model.TimeEmbeddingBlock(
                embedding_dim, out_channels * 2
            )

            # Initialisierung
            nn.init.kaiming_normal_(self.down.weight, nonlinearity='relu')

        def forward(self, x, t):
            # 1) Downsample
            x = self.down(x)
            # 2) Conv-Blöcke
            x = self.first_conv_block(x)
            x = self.second_conv_block(x)

            # 3) Scale-and-Shift aus Zeit-Embedding
            film_emb = self.time_embedding(t)  # (B, 2*out_channels)
            # in 2D broadcasten
            film_emb = film_emb[..., None, None]  # => (B, 2C, 1, 1)
            gamma, beta = torch.chunk(film_emb, 2, dim=1)
            x = x * (1 + gamma) + beta

            return x


    class UpsampleBlock(nn.Module):
        """
        Bilinear Upsample + FiLM-Style Zeit-Integration
        """
        def __init__(self, in_channels, out_channels, embedding_dim, num_groups=8):
            super().__init__()
            self.in_channels = in_channels
            self.out_channels = out_channels
            self.upsampler = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.first_conv_block = Model.ConvBlock(in_channels, out_channels, num_groups=num_groups)
            self.second_conv_block = Model.ConvBlock(out_channels, out_channels, num_groups=num_groups)

            self.time_embedder = Model.TimeEmbeddingBlock(
                embedding_dim, out_channels * 2
            )

            # Initialisierung (optional)
            nn.init.kaiming_normal_(self.first_conv_block.first_conv.weight, nonlinearity='relu')
            nn.init.kaiming_normal_(self.second_conv_block.first_conv.weight, nonlinearity='relu')

        def forward(self, x, skip, t):
            # 1) Upsample
            x = self.upsampler(x)
            # 2) Skip Concat
            x = torch.cat((x, skip), dim=1)
            # 3) Conv-Blöcke
            x = self.first_conv_block(x)
            x = self.second_conv_block(x)

            # 4) Zeit-Embedding => scale+shift
            film_emb = self.time_embedder(t)  # (B, 2*out_channels)
            film_emb = film_emb[..., None, None]  # => (B, 2C, 1, 1)
            gamma, beta = torch.chunk(film_emb, 2, dim=1)
            x = x * (1 + gamma) + beta

            return x


    class SelfAttentionBlock(nn.Module):
        def __init__(self, in_channels, num_heads=4):
            super().__init__()
            self.in_channels = in_channels
            self.attention_dim = in_channels // 2  # Kann angepasst werden
            self.num_heads = num_heads

            self.query_proj = nn.Conv2d(
                in_channels, self.attention_dim, kernel_size=1, bias=False
            )
            self.key_proj = nn.Conv2d(
                in_channels, self.attention_dim, kernel_size=1, bias=False
            )
            self.value_proj = nn.Conv2d(
                in_channels, self.attention_dim, kernel_size=1, bias=False
            )

            self.attention = nn.MultiheadAttention(
                embed_dim=self.attention_dim, 
                num_heads=num_heads, 
                batch_first=True
            )
            self.proj = nn.Conv2d(self.attention_dim, in_channels, kernel_size=1, bias=False)

            # Initialisierung
            nn.init.kaiming_normal_(self.query_proj.weight, nonlinearity='relu')
            nn.init.kaiming_normal_(self.key_proj.weight, nonlinearity='relu')
            nn.init.kaiming_normal_(self.value_proj.weight, nonlinearity='relu')
            nn.init.kaiming_normal_(self.proj.weight, nonlinearity='relu')

        def forward(self, x):
            B, C, H, W = x.shape
            N = H * W

            Q = self.query_proj(x).view(B, self.attention_dim, N).permute(0, 2, 1)  # (B, N, C')
            K = self.key_proj(x).view(B, self.attention_dim, N).permute(0, 2, 1)    # (B, N, C')
            V = self.value_proj(x).view(B, self.attention_dim, N).permute(0, 2, 1)  # (B, N, C')

            attn_out, _ = self.attention(Q, K, V)  # (B, N, C')
            attn_out = attn_out.permute(0, 2, 1).view(B, self.attention_dim, H, W)  # (B, C', H, W)

            out = self.proj(attn_out)  # (B, C, H, W)

            # Residual-Verbindung
            return x + out  # Sicherstellen, dass C = in_channels


    class TimeEmbeddingBlock(nn.Module):
        """
        Erzeugt 2*out_channels => scale + shift (gamma,beta).
        embedding_dim sollte <= out_channels, default=64
        """
        def __init__(self, embedding_dim, out_channels):
            super().__init__()
            self.activation = nn.SiLU()
            self.linear = nn.Linear(embedding_dim, out_channels * 2)  # 2*out_channels für gamma und beta
            self.embedding_dim = embedding_dim

            # Initialisierung
            nn.init.kaiming_normal_(self.linear.weight, nonlinearity='relu')

        def forward(self, t):
            t = Model.sinusoidal_encoding(t, self.embedding_dim)
            t = self.activation(t)
            t = self.linear(t)
            return t  # (B, 2*out_channels)

    def sinusoidal_encoding(t, embedding_dim=16):
        """
        Falls du eine größere Dim. willst, setze embedding_dim größer
        """
        if embedding_dim % 2 != 0:
            raise ValueError("Embedding dimension must be even.")

        t = t.squeeze() * 100

        half_dim = embedding_dim // 2
        freqs = torch.pow(
            10000, -torch.arange(half_dim).float() / half_dim
        ).to(t.device)

        angle = t.unsqueeze(-1) * freqs  # (B, half_dim)
        sin_encoding = torch.sin(angle)
        cos_encoding = torch.cos(angle)

        encoding = torch.cat([sin_encoding, cos_encoding], dim=-1)  # (B, embedding_dim)
        return encoding