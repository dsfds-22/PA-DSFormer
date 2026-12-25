"""Seed-42 experiment architectures."""
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
import yaml

from sampling import PAXYZParallel


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_chans, embed_dim, kernel_size, stride, padding):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size, stride, padding)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = self.proj(x)
        b, c, h, w = x.shape
        x_tokens = x.flatten(2).transpose(1, 2)
        x_tokens = self.norm(x_tokens)
        x = x_tokens.transpose(1, 2).reshape(b, c, h, w)
        return x


class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x, h, w):
        b, n, c = x.shape
        x = x.transpose(1, 2).reshape(b, c, h, w)
        x = self.dwconv(x)
        return x.flatten(2).transpose(1, 2)


class Mlp(nn.Module):
    def __init__(self, dim, hidden_dim, drop=0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.dwconv = DWConv(hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x, h, w):
        x = self.fc1(x)
        x = self.dwconv(x, h, w)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class EfficientSelfAttention(nn.Module):
    def __init__(self, dim, num_heads, sr_ratio=1, qkv_bias=True, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim {dim} must be divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)

    def forward(self, x, h, w):
        b, n, c = x.shape
        q = self.q(x).reshape(b, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        if self.sr_ratio > 1:
            x_ = x.transpose(1, 2).reshape(b, c, h, w)
            x_ = self.sr(x_).reshape(b, c, -1).transpose(1, 2)
            x_ = self.norm(x_)
        else:
            x_ = x

        kv = self.kv(x_).reshape(b, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(b, n, c)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, sr_ratio=1, drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = EfficientSelfAttention(dim, num_heads, sr_ratio=sr_ratio, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop=drop)

    def forward(self, x, h, w):
        x = x + self.attn(self.norm1(x), h, w)
        x = x + self.mlp(self.norm2(x), h, w)
        return x


class MixVisionTransformerB1(nn.Module):
    def __init__(self, drop=0.0, variant="b1"):
        super().__init__()
        dims = [64, 128, 320, 512]
        variant = str(variant).lower()
        if variant == "b1":
            depths = [2, 2, 2, 2]
        else:
            raise ValueError(f"Unsupported SegFormer variant: {variant}")
        heads = [1, 2, 5, 8]
        sr_ratios = [8, 4, 2, 1]
        self.embed_dims = dims
        self.variant = variant

        self.patch_embed1 = OverlapPatchEmbed(3, dims[0], 7, 4, 3)
        self.patch_embed2 = OverlapPatchEmbed(dims[0], dims[1], 3, 2, 1)
        self.patch_embed3 = OverlapPatchEmbed(dims[1], dims[2], 3, 2, 1)
        self.patch_embed4 = OverlapPatchEmbed(dims[2], dims[3], 3, 2, 1)

        self.blocks1 = nn.ModuleList([TransformerBlock(dims[0], heads[0], sr_ratio=sr_ratios[0], drop=drop) for _ in range(depths[0])])
        self.blocks2 = nn.ModuleList([TransformerBlock(dims[1], heads[1], sr_ratio=sr_ratios[1], drop=drop) for _ in range(depths[1])])
        self.blocks3 = nn.ModuleList([TransformerBlock(dims[2], heads[2], sr_ratio=sr_ratios[2], drop=drop) for _ in range(depths[2])])
        self.blocks4 = nn.ModuleList([TransformerBlock(dims[3], heads[3], sr_ratio=sr_ratios[3], drop=drop) for _ in range(depths[3])])

    @staticmethod
    def run_stage(x, blocks):
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        for block in blocks:
            tokens = block(tokens, h, w)
        return tokens.transpose(1, 2).reshape(b, c, h, w)

    def forward(self, x):
        outs = []
        x = self.patch_embed1(x)
        x = self.run_stage(x, self.blocks1)
        outs.append(x)
        x = self.patch_embed2(x)
        x = self.run_stage(x, self.blocks2)
        outs.append(x)
        x = self.patch_embed3(x)
        x = self.run_stage(x, self.blocks3)
        outs.append(x)
        x = self.patch_embed4(x)
        x = self.run_stage(x, self.blocks4)
        outs.append(x)
        return outs


class SegFormerBandBaseline(nn.Module):
    def __init__(self, decoder_dim=256, dropout=0.1, variant="b1"):
        super().__init__()
        self.backbone = MixVisionTransformerB1(drop=dropout, variant=variant)
        dims = self.backbone.embed_dims
        self.proj = nn.ModuleList([nn.Conv2d(dim, decoder_dim, 1) for dim in dims])
        self.fuse = nn.Sequential(
            nn.Conv2d(decoder_dim * 4, decoder_dim, 1),
            nn.BatchNorm2d(decoder_dim),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
        )
        self.head = nn.Conv2d(decoder_dim, 1, 1)

    def fuse_backbone_features(self, feats):
        target_size = feats[0].shape[-2:]
        projected = []
        for feat, proj in zip(feats, self.proj):
            y = proj(feat)
            if y.shape[-2:] != target_size:
                y = F.interpolate(y, size=target_size, mode="bilinear", align_corners=False)
            projected.append(y)
        return self.fuse(torch.cat(projected, dim=1))

    def decode_features(self, x):
        return self.fuse_backbone_features(self.backbone(x))

    def forward(self, x):
        input_size = x.shape[-2:]
        x = self.decode_features(x)
        logits = self.head(x)
        logits = F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)
        return logits


class PADSFormer(SegFormerBandBaseline):
    def __init__(self, decoder_dim, dropout, variant, x_perspective, y_perspective,
                 z_fusion, z_dilation):
        super().__init__(decoder_dim, dropout, variant)
        if (x_perspective, y_perspective, z_fusion, z_dilation) != (
            "constant_1.0", "row_increasing", "parallel", 1
        ):
            raise ValueError("Expected the frozen A4 configuration")
        self.snake = PAXYZParallel(decoder_dim, 9, 1, "cuda", x_perspective,
                                   y_perspective, z_dilation=1, z_padding=1)

    def forward(self, x):
        size = x.shape[-2:]
        logits = self.head(self.snake(self.decode_features(x)))
        return F.interpolate(logits, size=size, mode="bilinear", align_corners=False)


def config(name):
    if name not in ("A0", "A4"):
        raise ValueError(name)
    return yaml.safe_load((Path(__file__).parent / "configs" / f"{name}.yaml").read_text("utf-8"))


def build_model(name):
    options = config(name)["model"].copy()
    options.pop("name")
    options.pop("pretrained_backbone")
    cls = SegFormerBandBaseline if name == "A0" else PADSFormer
    return cls(**options)


def load_model(name, weights, device):
    model = build_model(name)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
