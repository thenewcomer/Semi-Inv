from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def norm2d(num_channels: int, norm_type: str = 'group', num_groups: int = 8) -> nn.Module:
    if norm_type == 'batch':
        return nn.BatchNorm2d(num_channels)
    groups = min(num_groups, num_channels)
    while groups > 1 and num_channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, num_channels)


class ConvNormAct(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        # padding: int | None = None,
        padding: Optional[int] = None,
        norm_type: str = 'group',
        activation: bool = True,
    ):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False),
            norm2d(out_channels, norm_type),
        ]
        if activation:
            layers.append(nn.ReLU(inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DoubleConv(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mid_channels: Optional[int] = None,
        norm_type: str = 'group',
    ):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels

        self.block = nn.Sequential(
            ConvNormAct(
                in_channels,
                mid_channels,
                kernel_size=3,
                norm_type=norm_type,
            ),
            ConvNormAct(
                mid_channels,
                out_channels,
                kernel_size=3,
                norm_type=norm_type,
            ),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int, norm_type: str = 'group'):
        super().__init__()
        self.conv1 = ConvNormAct(channels, channels, kernel_size=3, norm_type=norm_type)
        self.conv2 = ConvNormAct(channels, channels, kernel_size=3, norm_type=norm_type, activation=False)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv2(self.conv1(x)) + x)


def sobel_gradient_magnitude(x: torch.Tensor) -> torch.Tensor:
    channels = x.shape[1]
    kernel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
    kernel_y = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 3, 3).repeat(channels, 1, 1, 1)

    x_pad = F.pad(x, (1, 1, 1, 1), mode='reflect')
    grad_x = F.conv2d(x_pad, kernel_x, groups=channels)
    grad_y = F.conv2d(x_pad, kernel_y, groups=channels)
    return torch.sqrt(grad_x.pow(2) + grad_y.pow(2) + 1e-6)


def normalize_map(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    scale = x.abs().mean(dim=(2, 3), keepdim=True).clamp_min(eps)
    return x / scale


class ChannelGate(nn.Module):
    def __init__(self, gate_channels: int, reduction_ratio: int = 16):
        super().__init__()
        hidden = max(gate_channels // reduction_ratio, 4)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(gate_channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, gate_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(F.adaptive_avg_pool2d(x, 1))
        max_out = self.mlp(F.adaptive_max_pool2d(x, 1))
        attn = torch.sigmoid(avg_out + max_out).unsqueeze(2).unsqueeze(3)
        return x * attn


class SpatialGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, stride=1, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_compress = torch.cat(
            [torch.max(x, dim=1, keepdim=True)[0], torch.mean(x, dim=1, keepdim=True)],
            dim=1,
        )
        scale = torch.sigmoid(self.spatial(x_compress))
        return x * scale


class CBAM(nn.Module):
    def __init__(self, gate_channels: int, reduction_ratio: int = 16):
        super().__init__()
        self.channel_gate = ChannelGate(gate_channels, reduction_ratio)
        self.spatial_gate = SpatialGate()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_gate(x)
        x = self.spatial_gate(x)
        return x


class RegressionGuidedAttention(nn.Module):
    def __init__(self, in_channels: int, norm_type: str = 'group'):
        super().__init__()
        self.context_proj = nn.Sequential(
            nn.Conv2d(1, in_channels, kernel_size=3, padding=1, bias=False),
            norm2d(in_channels, norm_type),
            nn.ReLU(inplace=True),
        )
        self.grad_proj = nn.Sequential(
            nn.Conv2d(1, in_channels, kernel_size=3, padding=1, bias=False),
            norm2d(in_channels, norm_type),
            nn.ReLU(inplace=True),
        )
        self.edge_proj = nn.Sequential(
            nn.Conv2d(1, in_channels, kernel_size=3, padding=1, bias=False),
            norm2d(in_channels, norm_type),
            nn.ReLU(inplace=True),
        )
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(in_channels * 4, in_channels, kernel_size=3, padding=1, bias=False),
            norm2d(in_channels, norm_type),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            norm2d(in_channels, norm_type),
            nn.ReLU(inplace=True),
        )
        self.attention = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.cbam = CBAM(in_channels)

    def forward(self, edge_feature: torch.Tensor, x: torch.Tensor, coarse_pred: torch.Tensor) -> torch.Tensor:
        residual = x
        spatial_size = x.shape[2:]
        coarse_pred = F.interpolate(coarse_pred, size=spatial_size, mode='bilinear', align_corners=False)
        edge_feature = F.interpolate(edge_feature, size=spatial_size, mode='bilinear', align_corners=False)

        coarse_pred = normalize_map(coarse_pred)
        grad_map = normalize_map(sobel_gradient_magnitude(coarse_pred))
        edge_map = torch.sigmoid(edge_feature)

        context_feat = x * torch.sigmoid(self.context_proj(coarse_pred))
        gradient_feat = x * torch.sigmoid(self.grad_proj(grad_map))
        edge_feat = x * torch.sigmoid(self.edge_proj(edge_map))

        fusion = torch.cat([x, context_feat, gradient_feat, edge_feat], dim=1)
        fusion = self.fusion_conv(fusion)
        fusion = fusion * self.attention(fusion)

        out = residual + fusion
        return self.cbam(out)


class MRFModule(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, norm_type: str = 'group'):
        super().__init__()
        if out_channels % 4 != 0:
            raise ValueError(f'out_channels must be divisible by 4 for MRFModule, got {out_channels}.')
        branch_c = out_channels // 4

        self.branch1 = nn.Sequential(
            ConvNormAct(in_channels, branch_c, kernel_size=1, padding=0, norm_type=norm_type),
        )
        self.branch2 = nn.Sequential(
            ConvNormAct(in_channels, branch_c, kernel_size=3, norm_type=norm_type),
        )
        self.branch3 = nn.Sequential(
            ConvNormAct(in_channels, branch_c, kernel_size=3, norm_type=norm_type),
            ConvNormAct(branch_c, branch_c, kernel_size=3, norm_type=norm_type),
        )
        self.branch4 = nn.Sequential(
            ConvNormAct(in_channels, branch_c, kernel_size=3, norm_type=norm_type),
            ConvNormAct(branch_c, branch_c, kernel_size=3, norm_type=norm_type),
            ConvNormAct(branch_c, branch_c, kernel_size=3, norm_type=norm_type),
        )
        self.fuse = ConvNormAct(out_channels, out_channels, kernel_size=3, norm_type=norm_type)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)], dim=1)
        return self.fuse(x)


class DoubleMRF(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, norm_type: str = 'group'):
        super().__init__()
        self.block = nn.Sequential(
            MRFModule(in_channels, out_channels, norm_type),
            MRFModule(out_channels, out_channels, norm_type),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownMRF(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, norm_type: str = 'group'):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleMRF(in_channels, out_channels, norm_type),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TokenRelationMixer(nn.Module):
    """
    Lightweight global-context mixer.
    It borrows the long-range modeling idea from TransUNet-like bottlenecks,
    but keeps it lightweight and strongly coupled with the convolutional encoder.
    """
    def __init__(
        self,
        channels: int,
        embed_dim: int = 256,
        num_heads: int = 8,
        depth: int = 2,
        mlp_ratio: float = 4.0,
        token_hw: tuple[int, int] = (8, 8),
        norm_type: str = 'group',
        dropout: float = 0.0,
    ):
        super().__init__()
        self.token_hw = token_hw
        self.pre = nn.Sequential(
            ConvNormAct(channels, channels, kernel_size=3, norm_type=norm_type),
            ResidualConvBlock(channels, norm_type=norm_type),
        )
        self.pool = nn.AdaptiveAvgPool2d(token_hw)
        self.proj_in = nn.Conv2d(channels, embed_dim, kernel_size=1, bias=False)
        n_tokens = token_hw[0] * token_hw[1]
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens, embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.proj_out = nn.Conv2d(embed_dim, channels, kernel_size=1, bias=False)
        self.local_gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            norm2d(channels, norm_type),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.fuse = nn.Sequential(
            ConvNormAct(channels * 2, channels, kernel_size=3, norm_type=norm_type),
            ResidualConvBlock(channels, norm_type=norm_type),
            CBAM(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        local_feat = self.pre(x)

        tokens = self.pool(local_feat)
        tokens = self.proj_in(tokens)
        b, c, h, w = tokens.shape
        tokens = tokens.flatten(2).transpose(1, 2)
        tokens = tokens + self.pos_embed[:, : h * w, :]
        tokens = self.encoder(tokens)
        tokens = self.norm(tokens)
        tokens = tokens.transpose(1, 2).reshape(b, c, h, w)
        global_feat = self.proj_out(tokens)
        global_feat = F.interpolate(global_feat, size=local_feat.shape[-2:], mode='bilinear', align_corners=False)

        gate = self.local_gate(torch.cat([local_feat, global_feat], dim=1))
        mixed = torch.cat([local_feat, gate * global_feat + (1.0 - gate) * local_feat], dim=1)
        out = self.fuse(mixed)
        return out + identity


class Up(nn.Module):
    def __init__(self, dec_channels: int, skip_channels: int, out_channels: int, bilinear: bool = True, norm_type: str = 'group'):
        super().__init__()
        if bilinear:
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(dec_channels, dec_channels, kernel_size=1, bias=False),
            )
        else:
            self.up = nn.ConvTranspose2d(dec_channels, dec_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(dec_channels + skip_channels, out_channels, norm_type=norm_type)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        if x1.shape[-2:] != x2.shape[-2:]:
            x1 = F.interpolate(x1, size=x2.shape[-2:], mode='bilinear', align_corners=False)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class RegressionEGAUp(nn.Module):
    def __init__(self, dec_channels: int, skip_channels: int, out_channels: int, bilinear: bool = True, norm_type: str = 'group'):
        super().__init__()
        if bilinear:
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(dec_channels, dec_channels, kernel_size=1, bias=False),
            )
        else:
            self.up = nn.ConvTranspose2d(dec_channels, dec_channels, kernel_size=2, stride=2)

        self.get_coarse = nn.Conv2d(dec_channels, 1, kernel_size=1)
        self.get_edge = nn.Conv2d(skip_channels, 1, kernel_size=1)
        self.attn = RegressionGuidedAttention(skip_channels, norm_type)
        self.conv = DoubleConv(dec_channels + skip_channels, out_channels, norm_type=norm_type)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1_up = self.up(x1)
        if x1_up.shape[-2:] != x2.shape[-2:]:
            x1_up = F.interpolate(x1_up, size=x2.shape[-2:], mode='bilinear', align_corners=False)

        coarse_pred = self.get_coarse(x1_up)
        edge_feature = self.get_edge(x2)
        x2_enhanced = self.attn(edge_feature, x2, coarse_pred)

        x = torch.cat([x2_enhanced, x1_up], dim=1)
        return self.conv(x)


class SDUNetAdjusted(nn.Module):
    """
    Revised main model:
      - keeps SDUNet's MRF encoder + regression-guided attention decoder;
      - injects a lightweight token-relation mixer at the bottleneck to capture
        wider contextual coupling;
      - preserves original U-Net-like channel schedule and decoder topology.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        base_channels: int = 64,
        bilinear: bool = True,
        norm_type: str = 'group',
        output_size=None,
        token_embed_dim: int = 256,
        token_heads: int = 8,
        token_depth: int = 2,
        token_hw: tuple[int, int] = (8, 8),
    ):
        super().__init__()
        if base_channels % 4 != 0:
            raise ValueError(f'base_channels must be divisible by 4, got {base_channels}.')

        c1, c2, c3, c4, c5 = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 16,
        )
        self.output_size = output_size

        self.inc = DoubleMRF(in_channels, c1, norm_type)
        self.down1 = DownMRF(c1, c2, norm_type)
        self.down2 = DownMRF(c2, c3, norm_type)
        self.down3 = DownMRF(c3, c4, norm_type)
        self.down4 = DownMRF(c4, c5, norm_type)

        self.bottleneck = TokenRelationMixer(
            channels=c5,
            embed_dim=token_embed_dim,
            num_heads=token_heads,
            depth=token_depth,
            token_hw=token_hw,
            norm_type=norm_type,
        )

        self.up1 = Up(c5, c4, c4, bilinear=bilinear, norm_type=norm_type)
        self.up2 = Up(c4, c3, c3, bilinear=bilinear, norm_type=norm_type)
        self.up3 = RegressionEGAUp(c3, c2, c2, bilinear=bilinear, norm_type=norm_type)
        self.up4 = RegressionEGAUp(c2, c1, c1, bilinear=bilinear, norm_type=norm_type)
        self.refine = nn.Sequential(
            ConvNormAct(c1, c1, kernel_size=3, norm_type=norm_type),
            CBAM(c1),
            nn.Conv2d(c1, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, output_size=None) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x5 = self.bottleneck(x5)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.refine(x)

        final_size = output_size if output_size is not None else self.output_size
        if final_size is not None:
            logits = F.interpolate(logits, size=final_size, mode='bilinear', align_corners=False)
        return logits


EnhancedUNet = SDUNetAdjusted
AdjustedEnhancedUNet = SDUNetAdjusted
SDUNet = SDUNetAdjusted

__all__ = ['SDUNetAdjusted', 'EnhancedUNet', 'AdjustedEnhancedUNet', 'SDUNet']
