# SPDX-License-Identifier: MIT
#
# BiRefNet's network, as GPM's `pytorch` server runs it for an `image-matting` build (D3XX).
#
# Copied from the model repository ZhengPeng7/BiRefNet on the Hugging Face hub, file `birefnet.py`
# at commit ee8863f3d5a45cee9a24359528309b5b8b8ced06, and reduced to what inference with that
# repository's published weights (`model.safetensors`) runs: the Swin-L backbone, the decoder with
# its deformable ASPP blocks, and the modules whose weights the file holds. Every module keeps the
# original's name, so the weights load by name, every tensor the network's and every one of the
# network's there. What was left out or replaced, each without changing what inference computes:
#
# - `transformers`' PreTrainedModel and its config class (a plain `nn.Module`; the settings the
#   published weights were trained with are fixed below, as the repository's own `Config` sets them);
# - `timm`'s DropPath (identity at inference), `to_2tuple` and `trunc_normal_` (PyTorch's own);
# - `kornia`'s laplacian, the auxiliary classifier, the refiners, the stem layer, the other
#   backbones (VGG, ResNet, PVT) and every training-only path (losses, gradient labels, checkpointing);
# - `einops`' rearrange, written as the view and permute it stands for;
# - the attention mask's size computed in integers rather than tensors (a `torch.compile` workaround).
#
# Nothing here reads a file, the network or the environment: the caller builds the module, fills it
# from the weights and calls it.
#
# ------------------------------------------------------------------------------------------------
# BiRefNet — https://github.com/ZhengPeng7/BiRefNet
#
# MIT License
#
# Copyright (c) 2024 ZhengPeng
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# ------------------------------------------------------------------------------------------------
# The backbone, as BiRefNet carries it:
#
# Swin Transformer
# Copyright (c) 2021 Microsoft
# Licensed under The MIT License [see LICENSE for details]
# Written by Ze Liu, Yutong Lin, Yixuan Wei
# ------------------------------------------------------------------------------------------------

from __future__ import annotations

import math

import torch
import torch.nn.functional as F  # noqa: N812 - as the original names it
from torch import nn
from torchvision.ops import deform_conv2d

#: The side a picture is resized to before the network sees it, and the normalisation it is given:
#: what the published weights were trained at (the repository's `Config.size`, its README's usage).
SIZE = 1024
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# The settings the published weights were trained with (the repository's `Config`): a Swin-L
# backbone run at the picture's size and at half of it, its outputs joined (`mul_scl_ipt: cat`);
# three context features (`cxt_num: 3`); one squeeze block; decoder blocks with deformable ASPP;
# the picture's own patches fed to each decoder stage (`dec_ipt`, `dec_ipt_split`); gradient
# attention at each stage (`out_ref`); batch normalisation (`batch_size` 4 > 1).
_LATERAL = [1536 * 2, 768 * 2, 384 * 2, 192 * 2]
_CONTEXT = _LATERAL[1:][::-1][-3:]
_INTER = 64


# --- the Swin Transformer backbone ---


class Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c)


def window_reverse(windows: torch.Tensor, window_size: int, h: int, w: int) -> torch.Tensor:
    b = int(windows.shape[0] / (h * w / window_size / window_size))
    x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)


class WindowAttention(nn.Module):
    """Window-based multi-head self attention with a relative position bias."""

    def __init__(self, dim: int, window_size: tuple[int, int], num_heads: int) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))
        coords = torch.stack(torch.meshgrid([torch.arange(window_size[0]), torch.arange(window_size[1])], indexing="ij"))
        flat = torch.flatten(coords, 1)
        relative = (flat[:, :, None] - flat[:, None, :]).permute(1, 2, 0).contiguous()
        relative[:, :, 0] += window_size[0] - 1
        relative[:, :, 1] += window_size[1] - 1
        relative[:, :, 0] *= 2 * window_size[1] - 1
        self.register_buffer("relative_position_index", relative.sum(-1))
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b_, n, c = x.shape
        qkv = self.qkv(x).reshape(b_, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q * self.scale) @ k.transpose(-2, -1)
        area = self.window_size[0] * self.window_size[1]
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(area, area, -1)
        attn = attn + bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        if mask is not None:
            windows = mask.shape[0]
            attn = attn.view(b_ // windows, windows, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)
        attn = self.softmax(attn)
        return self.proj((attn @ v).transpose(1, 2).reshape(b_, n, c))


class SwinTransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, window_size: int, shift_size: int) -> None:
        super().__init__()
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, window_size=(window_size, window_size), num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * 4.0))
        self.H: int = 0
        self.W: int = 0

    def forward(self, x: torch.Tensor, mask_matrix: torch.Tensor) -> torch.Tensor:
        b, length, c = x.shape
        h, w = self.H, self.W
        if length != h * w:
            raise ValueError("input feature has wrong size")
        shortcut = x
        x = self.norm1(x).view(b, h, w, c)
        pad_r = (self.window_size - w % self.window_size) % self.window_size
        pad_b = (self.window_size - h % self.window_size) % self.window_size
        x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        _, hp, wp, _ = x.shape
        if self.shift_size > 0:
            shifted = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = mask_matrix
        else:
            shifted, attn_mask = x, None
        windows = window_partition(shifted, self.window_size).view(-1, self.window_size * self.window_size, c)
        windows = self.attn(windows, mask=attn_mask).view(-1, self.window_size, self.window_size, c)
        shifted = window_reverse(windows, self.window_size, hp, wp)
        if self.shift_size > 0:
            x = torch.roll(shifted, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted
        if pad_r > 0 or pad_b > 0:
            x = x[:, :h, :w, :].contiguous()
        x = shortcut + x.view(b, h * w, c)
        return x + self.mlp(self.norm2(x))


class PatchMerging(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, length, c = x.shape
        if length != h * w:
            raise ValueError("input feature has wrong size")
        x = x.view(b, h, w, c)
        if h % 2 == 1 or w % 2 == 1:
            x = F.pad(x, (0, 0, 0, w % 2, 0, h % 2))
        x = torch.cat([x[:, 0::2, 0::2, :], x[:, 1::2, 0::2, :], x[:, 0::2, 1::2, :], x[:, 1::2, 1::2, :]], -1)
        return self.reduction(self.norm(x.view(b, -1, 4 * c)))


class BasicLayer(nn.Module):
    def __init__(self, dim: int, depth: int, num_heads: int, window_size: int, downsample: bool) -> None:
        super().__init__()
        self.window_size = window_size
        self.shift_size = window_size // 2
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(dim, num_heads, window_size, 0 if i % 2 == 0 else window_size // 2)
            for i in range(depth)])
        self.downsample = PatchMerging(dim) if downsample else None

    def forward(self, x: torch.Tensor, h: int, w: int) -> tuple[torch.Tensor, int, int, torch.Tensor, int, int]:
        hp = int(math.ceil(h / self.window_size)) * self.window_size
        wp = int(math.ceil(w / self.window_size)) * self.window_size
        img_mask = torch.zeros((1, hp, wp, 1), device=x.device)
        slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
        count = 0
        for hs in slices:
            for ws in slices:
                img_mask[:, hs, ws, :] = count
                count += 1
        mask_windows = window_partition(img_mask, self.window_size).view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0).to(x.dtype)
        for block in self.blocks:
            block.H, block.W = h, w
            x = block(x, attn_mask)
        if self.downsample is not None:
            return x, h, w, self.downsample(x, h, w), (h + 1) // 2, (w + 1) // 2
        return x, h, w, x, h, w


class PatchEmbed(nn.Module):
    def __init__(self, patch_size: int, in_channels: int, embed_dim: int) -> None:
        super().__init__()
        self.patch_size = (patch_size, patch_size)
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.size()
        if w % self.patch_size[1] != 0:
            x = F.pad(x, (0, self.patch_size[1] - w % self.patch_size[1]))
        if h % self.patch_size[0] != 0:
            x = F.pad(x, (0, 0, 0, self.patch_size[0] - h % self.patch_size[0]))
        x = self.proj(x)
        wh, ww = x.size(2), x.size(3)
        x = self.norm(x.flatten(2).transpose(1, 2))
        return x.transpose(1, 2).view(-1, self.embed_dim, wh, ww)


class SwinTransformer(nn.Module):
    """Swin-L as BiRefNet builds it (`swin_v1_l`): patches of 4, embedding 192, depths 2, 2, 18, 2,
    heads 6, 12, 24, 48, windows of 12; no absolute position embedding; a norm on each output."""

    def __init__(self, embed_dim: int = 192, depths: tuple[int, ...] = (2, 2, 18, 2),
                 num_heads: tuple[int, ...] = (6, 12, 24, 48), window_size: int = 12) -> None:
        super().__init__()
        self.num_layers = len(depths)
        self.patch_embed = PatchEmbed(4, 3, embed_dim)
        self.layers = nn.ModuleList([
            BasicLayer(int(embed_dim * 2 ** i), depths[i], num_heads[i], window_size, i < self.num_layers - 1)
            for i in range(self.num_layers)])
        self.num_features = [int(embed_dim * 2 ** i) for i in range(self.num_layers)]
        for i in range(self.num_layers):
            self.add_module(f"norm{i}", nn.LayerNorm(self.num_features[i]))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x = self.patch_embed(x)
        wh, ww = x.size(2), x.size(3)
        x = x.flatten(2).transpose(1, 2)
        outs = []
        for i in range(self.num_layers):
            x_out, h, w, x, wh, ww = self.layers[i](x, wh, ww)
            x_out = getattr(self, f"norm{i}")(x_out)
            outs.append(x_out.view(-1, h, w, self.num_features[i]).permute(0, 3, 1, 2).contiguous())
        return tuple(outs)


# --- the decoder's blocks ---


class DeformableConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, padding: int) -> None:
        super().__init__()
        size = (kernel_size, kernel_size)
        self.padding = padding
        self.offset_conv = nn.Conv2d(in_channels, 2 * size[0] * size[1], kernel_size=size, stride=1,
                                     padding=padding, bias=True)
        self.modulator_conv = nn.Conv2d(in_channels, size[0] * size[1], kernel_size=size, stride=1,
                                        padding=padding, bias=True)
        self.regular_conv = nn.Conv2d(in_channels, out_channels, kernel_size=size, stride=1, padding=padding,
                                      bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        offset = self.offset_conv(x)
        modulator = 2.0 * torch.sigmoid(self.modulator_conv(x))
        return deform_conv2d(input=x, offset=offset, weight=self.regular_conv.weight, bias=self.regular_conv.bias,
                             padding=self.padding, mask=modulator, stride=(1, 1))


class _ASPPModuleDeformable(nn.Module):
    def __init__(self, in_channels: int, planes: int, kernel_size: int, padding: int) -> None:
        super().__init__()
        self.atrous_conv = DeformableConv2d(in_channels, planes, kernel_size=kernel_size, padding=padding)
        self.bn = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.atrous_conv(x)))


class ASPPDeformable(nn.Module):
    def __init__(self, in_channels: int, parallel_block_sizes: tuple[int, ...] = (1, 3, 7)) -> None:
        super().__init__()
        planes = 256
        self.aspp1 = _ASPPModuleDeformable(in_channels, planes, 1, padding=0)
        self.aspp_deforms = nn.ModuleList([
            _ASPPModuleDeformable(in_channels, planes, size, padding=size // 2) for size in parallel_block_sizes])
        self.global_avg_pool = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)),
                                             nn.Conv2d(in_channels, planes, 1, stride=1, bias=False),
                                             nn.BatchNorm2d(planes), nn.ReLU(inplace=True))
        self.conv1 = nn.Conv2d(planes * (2 + len(self.aspp_deforms)), in_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.aspp1(x)
        deformed = [aspp(x) for aspp in self.aspp_deforms]
        x5 = F.interpolate(self.global_avg_pool(x), size=x1.size()[2:], mode="bilinear", align_corners=True)
        return self.relu(self.bn1(self.conv1(torch.cat((x1, *deformed, x5), dim=1))))


class BasicDecBlk(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, _INTER, 3, 1, padding=1)
        self.relu_in = nn.ReLU(inplace=True)
        self.dec_att = ASPPDeformable(in_channels=_INTER)
        self.conv_out = nn.Conv2d(_INTER, out_channels, 3, 1, padding=1)
        self.bn_in = nn.BatchNorm2d(_INTER)
        self.bn_out = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu_in(self.bn_in(self.conv_in(x)))
        return self.bn_out(self.conv_out(self.dec_att(x)))


class BasicLatBlk(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, 1, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class SimpleConvs(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, inter_channels: int = 64) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, inter_channels, 3, 1, 1)
        self.conv_out = nn.Conv2d(inter_channels, out_channels, 3, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_out(self.conv1(x))


def image2patches(image: torch.Tensor, patch_ref: torch.Tensor) -> torch.Tensor:
    """`b c (hg h) (wg w) -> b (c hg wg) h w`, the grid read from `patch_ref`'s size."""
    grid_h, grid_w = image.shape[-2] // patch_ref.shape[-2], image.shape[-1] // patch_ref.shape[-1]
    b, c, height, width = image.shape
    h, w = height // grid_h, width // grid_w
    patches = image.view(b, c, grid_h, h, grid_w, w).permute(0, 1, 2, 4, 3, 5)
    return patches.reshape(b, c * grid_h * grid_w, h, w)


def _gradient_attention(channels: int) -> tuple[nn.Sequential, nn.Sequential, nn.Sequential]:
    """A stage's gradient convolutions, the prediction its training reads, and the attention it
    multiplies by: the three are in the weights, the middle one unused at inference."""
    return (nn.Sequential(nn.Conv2d(channels, 16, 3, 1, 1), nn.BatchNorm2d(16), nn.ReLU(inplace=True)),
            nn.Sequential(nn.Conv2d(16, 1, 1, 1, 0)), nn.Sequential(nn.Conv2d(16, 1, 1, 1, 0)))


class Decoder(nn.Module):
    def __init__(self, channels: list[int]) -> None:
        super().__init__()
        self.ipt_blk5 = SimpleConvs(2**10 * 3, channels[0] // 8)
        self.ipt_blk4 = SimpleConvs(2**8 * 3, channels[0] // 8)
        self.ipt_blk3 = SimpleConvs(2**6 * 3, channels[1] // 8)
        self.ipt_blk2 = SimpleConvs(2**4 * 3, channels[2] // 8)
        self.ipt_blk1 = SimpleConvs(2**0 * 3, channels[3] // 8)
        self.decoder_block4 = BasicDecBlk(channels[0] + channels[0] // 8, channels[1])
        self.decoder_block3 = BasicDecBlk(channels[1] + channels[0] // 8, channels[2])
        self.decoder_block2 = BasicDecBlk(channels[2] + channels[1] // 8, channels[3])
        self.decoder_block1 = BasicDecBlk(channels[3] + channels[2] // 8, channels[3] // 2)
        self.conv_out1 = nn.Sequential(nn.Conv2d(channels[3] // 2 + channels[3] // 8, 1, 1, 1, 0))
        self.lateral_block4 = BasicLatBlk(channels[1], channels[1])
        self.lateral_block3 = BasicLatBlk(channels[2], channels[2])
        self.lateral_block2 = BasicLatBlk(channels[3], channels[3])
        # Read by training alone (multi-scale supervision): in the weights, so kept.
        self.conv_ms_spvn_4 = nn.Conv2d(channels[1], 1, 1, 1, 0)
        self.conv_ms_spvn_3 = nn.Conv2d(channels[2], 1, 1, 1, 0)
        self.conv_ms_spvn_2 = nn.Conv2d(channels[3], 1, 1, 1, 0)
        self.gdt_convs_4, self.gdt_convs_pred_4, self.gdt_convs_attn_4 = _gradient_attention(channels[1])
        self.gdt_convs_3, self.gdt_convs_pred_3, self.gdt_convs_attn_3 = _gradient_attention(channels[2])
        self.gdt_convs_2, self.gdt_convs_pred_2, self.gdt_convs_attn_2 = _gradient_attention(channels[3])

    def _with_patches(self, features: torch.Tensor, x: torch.Tensor, block: nn.Module) -> torch.Tensor:
        patches = image2patches(x, patch_ref=features)
        return torch.cat((features, block(F.interpolate(patches, size=features.shape[2:], mode="bilinear",
                                                        align_corners=True))), 1)

    def forward(self, x: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor, x3: torch.Tensor,
                x4: torch.Tensor) -> torch.Tensor:
        p4 = self.decoder_block4(self._with_patches(x4, x, self.ipt_blk5))
        p4 = p4 * self.gdt_convs_attn_4(self.gdt_convs_4(p4)).sigmoid()
        _p3 = F.interpolate(p4, size=x3.shape[2:], mode="bilinear", align_corners=True) + self.lateral_block4(x3)
        p3 = self.decoder_block3(self._with_patches(_p3, x, self.ipt_blk4))
        p3 = p3 * self.gdt_convs_attn_3(self.gdt_convs_3(p3)).sigmoid()
        _p2 = F.interpolate(p3, size=x2.shape[2:], mode="bilinear", align_corners=True) + self.lateral_block3(x2)
        p2 = self.decoder_block2(self._with_patches(_p2, x, self.ipt_blk3))
        p2 = p2 * self.gdt_convs_attn_2(self.gdt_convs_2(p2)).sigmoid()
        _p1 = F.interpolate(p2, size=x1.shape[2:], mode="bilinear", align_corners=True) + self.lateral_block2(x1)
        _p1 = self.decoder_block1(self._with_patches(_p1, x, self.ipt_blk2))
        _p1 = F.interpolate(_p1, size=x.shape[2:], mode="bilinear", align_corners=True)
        return self.conv_out1(self._with_patches(_p1, x, self.ipt_blk1))


class BiRefNet(nn.Module):
    """The network, for inference: a normalised picture of `SIZE` × `SIZE` in, the foreground's
    logits at the same size out (one channel; its sigmoid is the mask)."""

    def __init__(self) -> None:
        super().__init__()
        self.bb = SwinTransformer()
        self.squeeze_module = nn.Sequential(BasicDecBlk(_LATERAL[0] + sum(_CONTEXT), _LATERAL[0]))
        self.decoder = Decoder(_LATERAL)

    def forward_enc(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x1, x2, x3, x4 = self.bb(x)
        _, _, h, w = x.shape
        half = self.bb(F.interpolate(x, size=(h // 2, w // 2), mode="bilinear", align_corners=True))
        x1, x2, x3, x4 = (torch.cat([full, F.interpolate(small, size=full.shape[2:], mode="bilinear",
                                                         align_corners=True)], dim=1)
                          for full, small in zip((x1, x2, x3, x4), half, strict=True))
        x4 = torch.cat((*[F.interpolate(f, size=x4.shape[2:], mode="bilinear", align_corners=True)
                          for f in (x1, x2, x3)][-len(_CONTEXT):], x4), dim=1)
        return x1, x2, x3, x4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2, x3, x4 = self.forward_enc(x)
        return self.decoder(x, x1, x2, x3, self.squeeze_module(x4))


def build() -> BiRefNet:
    """The network, its weights not yet filled: on whichever device is the default when called."""
    return BiRefNet()
