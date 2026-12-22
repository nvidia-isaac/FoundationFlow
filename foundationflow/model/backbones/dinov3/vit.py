# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the DINOv3 License (see LICENSE.md in this directory).
# Modifications Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.

"""Minimal DINOv3 Vision Transformer — inference only.

Extracted from facebookresearch/dinov3 @ 6876159a11b4df116f30f667f8c9888617df0751, reduced to the
forward path FoundationFlow needs. State-dict keys match upstream exactly, so the released
checkpoints load with ``strict=True``.

Sources (upstream paths):
    dinov3/models/vision_transformer.py   DinoVisionTransformer
    dinov3/layers/attention.py            SelfAttention, LinearKMaskedBias, rope_apply
    dinov3/layers/block.py                SelfAttentionBlock
    dinov3/layers/rope_position_encoding.py, patch_embed.py, layer_scale.py, ffn_layers.py

Dropped, because the backbone is frozen and eval-only here: drop-path/sample-drop, masked-token
training path, the list/multi-crop forward, SwiGLU + RMSNorm variants (LVD-1689M ViT-B/L use
mlp + layernorm), the untied cls/patch and global/local norms (both False for LVD-1689M), the
classification head, and the training-only RoPE coordinate shift/jitter/rescale.

One deliberate deviation: upstream recomputes the RoPE sin/cos inside the block loop. In eval the
coordinate augmentations are disabled, so the result is identical every block — we compute it once.

Three details that silently corrupt features if missed:
  * token layout is ``[cls(1), storage(n_storage_tokens), patches]``
  * ``attn.qkv`` carries a ``bias_mask`` buffer that zeroes the key bias; it must be applied
  * positions are axial RoPE, so any H/W divisible by the patch size works with no interpolation
"""
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# (embed_dim, depth, num_heads) — LVD-1689M distilled backbones.
ARCHS = {
    "vits16": (384, 12, 6),
    "vitb16": (768, 12, 12),
    "vitl16": (1024, 24, 16),
}


def _rope_rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def _rope_apply(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    return (x * cos) + (_rope_rotate_half(x) * sin)


class RopePositionEmbedding(nn.Module):
    """Axial RoPE, no coordinate mixing, no learnable weights.

    ``periods`` is a persistent buffer restored from the checkpoint; ``base`` is kept only so the
    buffer can be reconstructed when instantiating without weights.
    """

    def __init__(self, embed_dim: int, num_heads: int, base: float = 100.0):
        super().__init__()
        d_head = embed_dim // num_heads
        assert d_head % 4 == 0, "RoPE needs head_dim divisible by 4"
        self.d_head = d_head
        self.base = base
        self.register_buffer("periods", torch.empty(d_head // 4), persistent=True)
        self.reset_parameters()

    def reset_parameters(self):
        n = self.d_head // 4
        self.periods.data = self.base ** (2 * torch.arange(n, dtype=torch.float32) / (self.d_head // 2))

    def forward(self, H: int, W: int):
        dd = {"device": self.periods.device, "dtype": torch.float32}
        # normalize_coords="separate": each axis scaled by its own extent.
        coords_h = torch.arange(0.5, H, **dd) / H
        coords_w = torch.arange(0.5, W, **dd) / W
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1)  # [H,W,2]
        coords = 2.0 * coords.flatten(0, 1) - 1.0                                        # [HW,2] in [-1,1]

        angles = 2 * math.pi * coords[:, :, None] / self.periods[None, None, :]           # [HW,2,D/4]
        angles = angles.flatten(1, 2).tile(2)                                             # [HW,D]
        return torch.sin(angles), torch.cos(angles)


class LinearKMaskedBias(nn.Linear):
    """nn.Linear whose bias is elementwise-masked. DINOv3 uses it to zero the *key* bias."""

    def __init__(self, in_features, out_features, bias=True):
        super().__init__(in_features, out_features, bias=bias)
        assert out_features % 3 == 0
        self.register_buffer("bias_mask", torch.full_like(self.bias, math.nan))

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight, self.bias * self.bias_mask.to(self.bias.dtype))


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.qkv = LinearKMaskedBias(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: Tensor, rope) -> Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
        q, k, v = (t.transpose(1, 2) for t in torch.unbind(qkv, 2))

        if rope is not None:
            sin, cos = rope
            prefix = N - sin.shape[-2]          # cls + storage tokens carry no position
            assert prefix >= 0
            dt = q.dtype
            q = torch.cat([q[:, :, :prefix], _rope_apply(q[:, :, prefix:].float(), sin, cos)], dim=-2).to(dt)
            k = torch.cat([k[:, :, :prefix], _rope_apply(k[:, :, prefix:].float(), sin, cos)], dim=-2).to(dt)

        x = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class LayerScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gamma


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class SelfAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn_ratio: float = 4.0, eps: float = 1e-5):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.attn = SelfAttention(dim, num_heads)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.mlp = Mlp(dim, int(dim * ffn_ratio))
        self.ls2 = LayerScale(dim)

    def forward(self, x: Tensor, rope) -> Tensor:
        x = x + self.ls1(self.attn(self.norm1(x), rope))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class DinoVisionTransformer(nn.Module):
    """Inference-only DINOv3 ViT returning selected patch-token feature maps."""

    def __init__(
        self,
        embed_dim: int = 1024,
        depth: int = 24,
        num_heads: int = 16,
        patch_size: int = 16,
        ffn_ratio: float = 4.0,
        n_storage_tokens: int = 4,
        rope_base: float = 100.0,
        norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.n_storage_tokens = n_storage_tokens
        self.n_prefix_tokens = 1 + n_storage_tokens

        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, embed_dim, patch_size, stride=patch_size)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.storage_tokens = nn.Parameter(torch.zeros(1, n_storage_tokens, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))  # unused; kept for strict load

        self.rope_embed = RopePositionEmbedding(embed_dim, num_heads, base=rope_base)
        self.blocks = nn.ModuleList(
            [SelfAttentionBlock(embed_dim, num_heads, ffn_ratio, norm_eps) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=norm_eps)

    def forward(self, x: Tensor, output_layers):
        """x: (B,3,H,W), ImageNet-normalized. H and W must be multiples of ``patch_size``."""
        B, _, H, W = x.shape
        p = self.patch_size
        if H % p or W % p:
            raise ValueError(f"input {H}x{W} is not a multiple of patch size {p}")
        h, w = H // p, W // p

        tokens = self.patch_embed.proj(x).flatten(2).transpose(1, 2)   # (B, hw, D)
        tokens = torch.cat(
            [self.cls_token.expand(B, -1, -1), self.storage_tokens.expand(B, -1, -1), tokens], dim=1
        )

        rope = self.rope_embed(h, w)   # eval: deterministic, so hoisted out of the block loop
        requested_layers = set(output_layers)
        out = {}
        for i, blk in enumerate(self.blocks):
            tokens = blk(tokens, rope)
            if i in requested_layers:
                patches = self.norm(tokens)[:, self.n_prefix_tokens:]
                out[i] = patches.reshape(B, h, w, self.embed_dim).permute(0, 3, 1, 2).contiguous()
        return [out[i] for i in output_layers]
