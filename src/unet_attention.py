import torch
import torch.nn as nn
from torch.nn.functional import bilinear
import math


class Model(nn.Module):

    def __init__(self,in_channels=3,out_channels=3,depth = 2,bottleneck_size=4,embedding_dim=16):
        super().__init__()
        self.depth = depth
        self.start_block = self.ConvBlock(in_channels,64)
        self.downsamplers = nn.ModuleList([self.DownsampleBlock(64 * (2**i),64 * (2**i)*2,embedding_dim) for i in range(0,depth)])
        self.upsamplers = nn.ModuleList([self.UpsampleBlock(64 * (2**(i)),32 * (2**(i-1)),embedding_dim) for i in range(depth,0,-1)])
        self.convs_down = nn.ModuleList([self.ConvBlock(64 * (2**i)*2,64 * (2**i)*2) for i in range(0,depth)])
        self.convs_up = nn.ModuleList([self.ConvBlock(32 * (2**(i-1)),32 * (2**(i-1))) for i in range(depth,0,-1)])
        #self.first_bottleneck = self.SelfAttentionBlock(64* (2**depth),4)
        self.bottleneck = nn.ModuleList([self.ConvBlock(64* (2**depth),64* (2**depth)) for i in range(bottleneck_size)])
        self.last_bottleneck = self.ConvBlock(64* (2**depth),64* (2**(depth-1)))
        self.end_block = self.ConvBlock(32,out_channels)

    def forward(self, x,t):
        x = self.start_block(x)
        skips = []
        for i in range(self.depth):
            skips.append(x)
            x = self.downsamplers[i](x,t)
            #TODO replace convdowns with attention
            x = self.convs_down[i](x)
        for i in range (len(self.bottleneck)):
            x = self.bottleneck[i](x)
        x = self.last_bottleneck(x)
        for i in range (self.depth):
            x = self.upsamplers[i](x,skips[self.depth - i - 1],t)
            #TODO replace convups with attention
            x = self.convs_up[i](x)
        x = self.end_block(x)
        return x


    class ConvBlock(nn.Module):
        def __init__(self,in_channels,out_channels):
            super().__init__()
            self.in_channels = in_channels
            self.out_channels = out_channels
            self.first_conv = nn.Conv2d(in_channels,out_channels,3,padding=1)
            self.second_conv = nn.Conv2d(out_channels, out_channels, 3,padding=1)
            self.norm = nn.GroupNorm(1,self.out_channels)
            self.activation = nn.SiLU()
            self.res = nn.Conv2d(in_channels,out_channels,1) \
                if in_channels != out_channels else nn.Identity()

        def forward(self, x):
            residual = self.res(x)
            x = self.first_conv(x)
            x = self.norm(x)
            x = self.activation(x)
            x = self.second_conv(x)
            x = self.norm(x)      
            return x + residual

    class DownsampleBlock(nn.Module):
        def __init__(self, in_channels, out_channels,embedding_dim):
            super().__init__()
            self.in_channels = in_channels
            self.out_channels = out_channels
            #self.maxpooler = nn.MaxPool2d(2,padding=0)#
            self.down = nn.Conv2d(in_channels, out_channels,kernel_size=4, stride=2, padding=1)##### TESTEN!!!!!

            self.first_conv_block = Model.ConvBlock(in_channels,out_channels)
            self.second_conv_block = Model.ConvBlock(out_channels,out_channels)
            self.time_embedding = Model.TimeEmbeddingBlock(embedding_dim,out_channels)

        def forward(self,x,t):
            x = self.maxpooler(x)
            x = self.first_conv_block(x)
            x = self.second_conv_block(x)
            x += self.time_embedding(t)[:, :, None, None]
            return x


    class UpsampleBlock(nn.Module):
        def __init__(self, in_channels, out_channels,embedding_dim):
            super().__init__()
            self.in_channels = in_channels
            self.out_channels = out_channels
            self.upsampler = nn.Upsample(scale_factor=2, mode='bilinear',align_corners=True)
            self.first_conv_block = Model.ConvBlock(in_channels, out_channels)
            self.second_conv_block = Model.ConvBlock(out_channels, out_channels)
            self.time_embedder = Model.TimeEmbeddingBlock(embedding_dim,out_channels)

        def forward(self, x,skip,t):
            x = self.upsampler(x)
            x = torch.cat((x,skip),dim=1)
            x = self.first_conv_block(x)
            x = self.second_conv_block(x)
            x += self.time_embedder(t)[:,:,None,None]
            return x

    class SelfAttentionBlock(nn.Module):
        def __init__(self, in_channels, num_heads=4):
            super().__init__()
            self.in_channels = in_channels
            self.attention_dim = in_channels // 2
            self.num_heads = num_heads

            self.query_proj = nn.Conv2d(in_channels, self.attention_dim, kernel_size=1, bias=False)
            self.key_proj = nn.Conv2d(in_channels, self.attention_dim, kernel_size=1, bias=False)
            self.value_proj = nn.Conv2d(in_channels, self.attention_dim, kernel_size=1, bias=False)

            self.attention = nn.MultiheadAttention(embed_dim=self.attention_dim, num_heads=num_heads, batch_first=True)#### NEU! 
            #self.norm = nn.LayerNorm(self.attention.shape) ### oubada
            self.proj = nn.Conv2d(self.attention_dim, in_channels, kernel_size=1, bias=False)
            self.norm = nn.LayerNorm(self.attention.shape)## looks good so far 

        def forward(self, x):
            B, C, H, W = x.shape
            N = H * W

            Q = self.query_proj(x).view(B, self.attention_dim, H * W).permute(0, 2, 1)
            K = self.key_proj(x).view(B, self.attention_dim, H * W).permute(0, 2, 1)
            V = self.value_proj(x).view(B, self.attention_dim, H * W).permute(0, 2, 1)

            attention_output, _ = self.attention(Q, K, V)

            attention_output = attention_output.permute(0, 2, 1).view(B, self.attention_dim, H, W)

            output = self.proj(attention_output)# hier drauf addieren 

            return x+output##x + attn_out

    class TimeEmbeddingBlock(nn.Module):
        def __init__(self,embedding_dim,out_channels):
            super().__init__()
            self.activation = nn.SiLU()
            self.linear = nn.Linear(embedding_dim,out_channels)
            self.embedding_dim = embedding_dim
        
        def forward(self,t):
            t = Model.sinusoidal_encoding(t,self.embedding_dim)
            t = self.activation(t)
            t = self.linear(t)
            return t
    
    def sinusoidal_encoding(t, embedding_dim=16):
        if embedding_dim % 2 != 0:
            raise ValueError("Embedding dimension must be even.")

        t = t.squeeze() * 100

        half_dim = embedding_dim // 2
        freqs = torch.pow(10000, -torch.arange(half_dim).float() / half_dim).cuda()

        t_expanded = t.unsqueeze(-1)
        angle = t_expanded * freqs

        sin_encoding = torch.sin(angle)
        cos_encoding = torch.cos(angle)

        encoding = torch.cat([sin_encoding, cos_encoding], dim=-1)

        return encoding
