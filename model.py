import glob
import importlib.util
import os
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, padding: Optional[int] = None):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvBNReLU(in_ch, out_ch),
            ConvBNReLU(out_ch, out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = ConvBNReLU(in_ch, out_ch, kernel_size=3, stride=stride)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.shortcut = nn.Identity()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.conv2(out)
        out = out + self.shortcut(x)
        return self.relu(out)


class UpBlock(nn.Module):
    def __init__(self, dec_ch: int, skip_ch: int, out_ch: int, bilinear: bool = False):
        super().__init__()
        if bilinear:
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(dec_ch, dec_ch, kernel_size=1, bias=False),
            )
        else:
            self.up = nn.ConvTranspose2d(dec_ch, dec_ch, kernel_size=2, stride=2)
        self.conv = DoubleConv(dec_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_channels: int = 64, bilinear: bool = False):
        super().__init__()
        c1, c2, c3, c4, c5 = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 16,
        )
        self.inc = DoubleConv(in_channels, c1)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c1, c2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c2, c3))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c3, c4))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c4, c5))
        self.up1 = UpBlock(c5, c4, c4, bilinear=bilinear)
        self.up2 = UpBlock(c4, c3, c3, bilinear=bilinear)
        self.up3 = UpBlock(c3, c2, c2, bilinear=bilinear)
        self.up4 = UpBlock(c2, c1, c1, bilinear=bilinear)
        self.outc = nn.Conv2d(c1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


def _load_optional_module(module_basename: str):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(current_dir, f'{module_basename}.py'),
        os.path.join(current_dir, f'{module_basename} (1).py'),
        os.path.join(current_dir, f'{module_basename}_fixed.py'),
    ]
    candidates.extend(sorted(glob.glob(os.path.join(current_dir, f'{module_basename}*.py'))))
    seen = set()
    for path in candidates:
        if path in seen or not os.path.isfile(path):
            continue
        seen.add(path)
        try:
            spec = importlib.util.spec_from_file_location(module_basename, path)
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
        except Exception:
            continue
    return None


_sdunet_mod = _load_optional_module('SDUNet')
SDUNetAdjusted = None
if _sdunet_mod is not None:
    SDUNetAdjusted = (
        getattr(_sdunet_mod, 'SDUNetAdjusted', None)
        or getattr(_sdunet_mod, 'AdjustedEnhancedUNet', None)
        or getattr(_sdunet_mod, 'EnhancedUNet', None)
        or getattr(_sdunet_mod, 'SDUNet', None)
    )

_mttfk_mod = _load_optional_module('MTTFKNet') or _load_optional_module('MTTKNet')
CTDUNet = getattr(_mttfk_mod, 'CTDUNet', None) if _mttfk_mod is not None else None

# The two wrapper classes below are kept only for backward compatibility with older
# scripts that expect a simple forward-only regressor object.
# The new 2D paper-like main_ours training script should NOT use these wrappers;
# it should receive the bare model returned by build_model().


class SDUNetAdjustedRegressor(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_channels: int = 64):
        super().__init__()
        if SDUNetAdjusted is None:
            raise ImportError('SDUNetAdjusted was not found. Save the revised main model as SDUNet.py next to model.py.')
        self.net = SDUNetAdjusted(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            output_size=None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return out[0] if isinstance(out, (tuple, list)) else out


class MTTFKNetRegressor(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1, base_channels: int = 64):
        super().__init__()
        if CTDUNet is None:
            raise ImportError('CTDUNet was not found. Save MTTFKNet.py next to model.py and ensure pytorch_wavelets is installed.')
        self.net = CTDUNet(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        return out[0] if isinstance(out, (tuple, list)) else out


class PINetCompressorBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: Tuple[int, int], kernel_size: Tuple[int, int]):
        super().__init__()
        pad = (kernel_size[0] // 2, kernel_size[1] // 2)
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=pad, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ChannelWiseFC(nn.Module):
    def __init__(self, channels: int, input_hw: Tuple[int, int], hidden_ratio: float = 1.5):
        super().__init__()
        in_dim = input_hw[0] * input_hw[1]
        hid = max(32, int(in_dim * hidden_ratio))
        self.channels = channels
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.ReLU(inplace=True),
            nn.Linear(hid, hid),
            nn.ReLU(inplace=True),
            nn.Linear(hid, in_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        if c != self.channels:
            raise ValueError(f'Expected {self.channels} channels, got {c}.')
        flat = x.reshape(b * c, h * w)
        out = self.mlp(flat)
        return out.reshape(b, c, h, w)


class PINetDecoderBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class PINetRegressor(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        channels: Sequence[int] = (16, 32, 64, 128, 128, 128),
        global_hw: Tuple[int, int] = (6, 10),
        dropout: float = 0.2,
    ):
        super().__init__()
        c1, c2, c3, c4, c5, c6 = channels
        self.compressor = nn.Sequential(
            PINetCompressorBlock(in_channels, c1, stride=(2, 1), kernel_size=(3, 1)),
            PINetCompressorBlock(c1, c2, stride=(2, 1), kernel_size=(3, 1)),
            PINetCompressorBlock(c2, c3, stride=(2, 1), kernel_size=(3, 1)),
            PINetCompressorBlock(c3, c4, stride=(2, 1), kernel_size=(3, 1)),
            PINetCompressorBlock(c4, c5, stride=(2, 2), kernel_size=(3, 3)),
            PINetCompressorBlock(c5, c6, stride=(2, 2), kernel_size=(3, 3)),
        )
        self.global_pool = nn.AdaptiveAvgPool2d(global_hw)
        self.global_encoder = ChannelWiseFC(c6, global_hw)
        self.decoder = nn.Sequential(
            PINetDecoderBlock(c6, 128, dropout=dropout),
            PINetDecoderBlock(128, 96, dropout=dropout),
            PINetDecoderBlock(96, 64, dropout=dropout),
            PINetDecoderBlock(64, 32, dropout=dropout),
            nn.Conv2d(32, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_hw = x.shape[-2:]
        x = self.compressor(x)
        x = self.global_pool(x)
        x = self.global_encoder(x)
        x = self.decoder(x)
        return F.interpolate(x, size=input_hw, mode='bilinear', align_corners=False)


class TransformerBottleneck(nn.Module):
    def __init__(
        self,
        in_ch: int,
        embed_dim: int = 256,
        num_heads: int = 8,
        depth: int = 4,
        mlp_ratio: float = 4.0,
        token_hw: Tuple[int, int] = (12, 20),
        dropout: float = 0.0,
    ):
        super().__init__()
        self.token_hw = token_hw
        self.proj_in = nn.Conv2d(in_ch, embed_dim, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool2d(token_hw)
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
        self.proj_out = nn.Conv2d(embed_dim, in_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hw = x.shape[-2:]
        x = self.proj_in(x)
        x = self.pool(x)
        b, c, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = x + self.pos_embed[:, : h * w, :]
        x = self.encoder(x)
        x = self.norm(x)
        x = x.transpose(1, 2).reshape(b, c, h, w)
        x = self.proj_out(x)
        return F.interpolate(x, size=hw, mode='bilinear', align_corners=False)


class GPRTransUNetRegressor(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 64,
        embed_dim: int = 256,
        num_heads: int = 8,
        depth: int = 4,
        token_hw: Tuple[int, int] = (12, 20),
    ):
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8
        self.stem = nn.Sequential(ConvBNReLU(in_channels, c1), ConvBNReLU(c1, c1))
        self.enc1 = ResidualBlock(c1, c2, stride=2)
        self.enc2 = ResidualBlock(c2, c3, stride=2)
        self.enc3 = ResidualBlock(c3, c4, stride=2)
        self.trans = TransformerBottleneck(
            in_ch=c4,
            embed_dim=embed_dim,
            num_heads=num_heads,
            depth=depth,
            token_hw=token_hw,
        )
        self.dec3 = UpBlock(c4, c3, c3, bilinear=False)
        self.dec2 = UpBlock(c3, c2, c2, bilinear=False)
        self.dec1 = UpBlock(c2, c1, c1, bilinear=False)
        self.refine = nn.Sequential(ConvBNReLU(c1, c1), nn.Conv2d(c1, out_channels, kernel_size=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_hw = x.shape[-2:]
        x1 = self.stem(x)
        x2 = self.enc1(x1)
        x3 = self.enc2(x2)
        x4 = self.enc3(x3)
        x4 = self.trans(x4)
        x = self.dec3(x4, x3)
        x = self.dec2(x, x2)
        x = self.dec1(x, x1)
        x = self.refine(x)
        if x.shape[-2:] != input_hw:
            x = F.interpolate(x, size=input_hw, mode='bilinear', align_corners=False)
        return x


def build_model(name: str, in_channels: int, out_channels: int, base_channels: int = 64) -> nn.Module:
    key = name.lower()

    if key == 'unet':
        return UNet(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            bilinear=False,
        )

    # IMPORTANT:
    # For the 2D paper-like main_ours training script, we must return the bare model
    # rather than an outer wrapper such as SDUNetAdjustedRegressor / MTTFKNetRegressor.
    # Otherwise the training-side adapter cannot access internal modules like:
    #   - SDUNet: bottleneck / up4 / refine
    #   - MTTFKNet(CTDUNet): dwt / fusion1 / outc
    if key in {'sdunet_adjusted', 'adjusted_sdunet', 'sdunet'}:
        if SDUNetAdjusted is None:
            raise ImportError(
                'SDUNetAdjusted was not found. Save SDUNet.py next to model.py.'
            )
        return SDUNetAdjusted(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            output_size=None,
        )

    if key == 'pinet':
        return PINetRegressor(
            in_channels=in_channels,
            out_channels=out_channels,
        )

    if key in {'gpr_transunet', 'gpr-transunet', 'transunet'}:
        return GPRTransUNetRegressor(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
        )

    if key in {'mttfknet', 'mttknet', 'ctdunet'}:
        if CTDUNet is None:
            raise ImportError(
                'CTDUNet was not found. Save MTTFKNet.py next to model.py and ensure pytorch_wavelets is installed.'
            )
        return CTDUNet(in_channels, out_channels)

    raise ValueError(f'Unsupported model name: {name}')


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
