# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Qwen4 Vision Encoder (`Qwen4VisionModel`) for Kirin X90 Vision ViT V2 EPair/OMC export.

Matches HuggingFace `Qwen/Qwen4-35B-A3B` (`model.visual.*`) 1:1 across arbitrary even-merged
image resolutions (e.g. `384x384` -> `24x24` = 576 patches, `448x448` -> `28x28` = 784 patches,
`640x384` -> `24x40` = 960 patches, `512x512` -> `32x32` = 1024 patches, `768x768` -> `48x48`
= 2304 patches) using the 3-operator Vision ViT V2 fused suite:
- `VisionLayerNormLocalLM`: 12-row 3-pass unrolled FP32 LayerNorm (`eps=1e-6`).
- `VisionLinearLocalLM`: FP16 N=128 Panel-NZ Cube GEMM + FP32 K-chunk accumulation + FP32 bias
  + fused epilogue (`none`, `gelu_pytorch_tanh`, `gelu_exact`, or residual `add_src`) + zero-copy
  2x2 spatial merge (`row_div=4`).
- `VisionRopeAttnLocalLM`: fused FP32 2D axial RoPE + head transpose + 72->80 zero-pad +
  double-buffered L1-resident K/V bidirectional FlashAttention-2 with 128-lane FP16 OnlineSoftmax
  and hoisted FP32 online state.

Full 27-layer ViT + PatchMerger lowers to exactly 193 fused NPU operators (55 LayerNorm +
111 Linear + 27 RopeAttn) with zero Reshape/Transpose/Cast/Add/Gelu overhead and zero AICPU.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

PANEL_N = 128
FRAC = 16
ACT_NONE = 0
ACT_GELU_TANH = 1
ACT_GELU_EXACT = 2
ACT_ADD_SRC = 3
_DEFAULT_ATTN_SCALE = 72.0**-0.5


def pack_panel_nz_128(weight: torch.Tensor) -> torch.Tensor:
    """Pack row-major W[N, K] FP16 into Kirin X90 N=128 Panel-NZ [N//16, K//16, 16, 16]."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight [N, K], got {tuple(weight.shape)}")
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if n % PANEL_N != 0 or k % FRAC != 0:
        raise ValueError(
            f"Panel-NZ N=128 requires N%{PANEL_N}==0 and K%{FRAC}==0, got ({n}, {k})"
        )
    w16 = weight.detach().to(torch.float16).contiguous()
    return (
        w16.reshape(n // PANEL_N, PANEL_N // FRAC, FRAC, k // FRAC, FRAC)
        .permute(0, 3, 1, 2, 4)
        .contiguous()
        .reshape(n // FRAC, k // FRAC, FRAC, FRAC)
    )


def unpack_panel_nz_128(packed: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """Inverse of `pack_panel_nz_128`, returning row-major [N, K] FP16."""
    if n % PANEL_N != 0 or k % FRAC != 0:
        raise ValueError(
            f"Panel-NZ N=128 requires N%{PANEL_N}==0 and K%{FRAC}==0, got ({n}, {k})"
        )
    return (
        packed.contiguous()
        .reshape(n // PANEL_N, k // FRAC, PANEL_N // FRAC, FRAC, FRAC)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .reshape(n, k)
    )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


if not hasattr(torch.ops.cann_local_lm, "vision_layer_norm_local_lm"):

    @torch.library.custom_op(
        "cann_local_lm::vision_layer_norm_local_lm", mutates_args=()
    )
    def _vision_layer_norm(
        x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, epsilon: float = 1e-6
    ) -> torch.Tensor:
        return F.layer_norm(
            x.float(),
            (x.shape[-1],),
            gamma.float(),
            beta.float(),
            epsilon,
        ).to(x.dtype)

    @_vision_layer_norm.register_fake
    def _vision_layer_norm_fake(
        x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, epsilon: float = 1e-6
    ) -> torch.Tensor:
        del gamma, beta, epsilon
        return torch.empty_like(x)


if not hasattr(torch.ops.cann_local_lm, "vision_linear_local_lm"):

    @torch.library.custom_op("cann_local_lm::vision_linear_local_lm", mutates_args=())
    def _vision_linear(
        x: torch.Tensor,
        w_nz: torch.Tensor,
        bias: torch.Tensor,
        add_src: torch.Tensor | None = None,
        act_mode: int = ACT_NONE,
        row_div: int = 1,
    ) -> torch.Tensor:
        n_dim = int(bias.shape[0])
        k_dim = int(w_nz.numel()) // n_dim
        x_2d = x.reshape(-1, k_dim)
        w_2d = unpack_panel_nz_128(w_nz, n_dim, k_dim)
        y = F.linear(x_2d.float(), w_2d.float(), bias.float())
        if act_mode == ACT_GELU_TANH:
            y = F.gelu(y, approximate="tanh")
        elif act_mode == ACT_GELU_EXACT:
            y = F.gelu(y, approximate="none")
        elif act_mode == ACT_ADD_SRC:
            if add_src is None:
                raise ValueError(
                    "vision_linear_local_lm with act_mode=3 requires add_src"
                )
            y = y + add_src.float()
        return y.to(x.dtype)

    @_vision_linear.register_fake
    def _vision_linear_fake(
        x: torch.Tensor,
        w_nz: torch.Tensor,
        bias: torch.Tensor,
        add_src: torch.Tensor | None = None,
        act_mode: int = ACT_NONE,
        row_div: int = 1,
    ) -> torch.Tensor:
        del add_src, act_mode
        n_dim = bias.shape[0]
        k_dim = w_nz.numel() // n_dim
        m_out = (
            (x.shape[0] // 4)
            if (row_div == 4 and x.shape[1] * 4 == k_dim)
            else x.shape[0]
        )
        return x.new_empty((m_out, n_dim))


if not hasattr(torch.ops.cann_local_lm, "vision_rope_attn_local_lm"):

    @torch.library.custom_op(
        "cann_local_lm::vision_rope_attn_local_lm", mutates_args=()
    )
    def _vision_rope_attn(
        qkv: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        scale: float = _DEFAULT_ATTN_SCALE,
    ) -> torch.Tensor:
        seq_len = qkv.shape[0]
        num_heads = 16
        head_dim = 72
        qkv_f = qkv.float().reshape(seq_len, 3, num_heads, head_dim)
        q, k, v = qkv_f[:, 0], qkv_f[:, 1], qkv_f[:, 2]
        cos_f = rope_cos.float().reshape(seq_len, 1, head_dim)
        sin_f = rope_sin.float().reshape(seq_len, 1, head_dim)
        q = (q * cos_f + _rotate_half(q) * sin_f).to(qkv.dtype).float()
        k = (k * cos_f + _rotate_half(k) * sin_f).to(qkv.dtype).float()
        out = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            scale=scale,
        )
        return (
            out.squeeze(0)
            .transpose(0, 1)
            .reshape(seq_len, num_heads * head_dim)
            .to(qkv.dtype)
        )

    @_vision_rope_attn.register_fake
    def _vision_rope_attn_fake(
        qkv: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        scale: float = _DEFAULT_ATTN_SCALE,
    ) -> torch.Tensor:
        del rope_cos, rope_sin, scale
        return qkv.new_empty((qkv.shape[0], qkv.shape[1] // 3))


@dataclass
class Qwen4VisionConfig:
    depth: int = 27
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_heads: int = 16
    in_channels: int = 3
    patch_size: int = 16
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2
    out_hidden_size: int = 2048
    num_position_embeddings: int = 2304
    rope_theta: float = 10000.0
    grid_h: int = 24
    grid_w: int = 24

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def padded_intermediate_size(self) -> int:
        return ((self.intermediate_size + PANEL_N - 1) // PANEL_N) * PANEL_N

    @classmethod
    def from_dict(
        cls, d: dict, grid_h: int = 24, grid_w: int = 24
    ) -> "Qwen4VisionConfig":
        rope_params = d.get("rope_parameters") or {}
        return cls(
            depth=int(d.get("depth", 27)),
            hidden_size=int(d.get("hidden_size", 1152)),
            intermediate_size=int(d.get("intermediate_size", 4304)),
            num_heads=int(d.get("num_heads", 16)),
            in_channels=int(d.get("in_channels", 3)),
            patch_size=int(d.get("patch_size", 16)),
            spatial_merge_size=int(d.get("spatial_merge_size", 2)),
            temporal_patch_size=int(d.get("temporal_patch_size", 2)),
            out_hidden_size=int(d.get("out_hidden_size", 2048)),
            num_position_embeddings=int(d.get("num_position_embeddings", 2304)),
            rope_theta=float(rope_params.get("rope_theta", 10000.0)),
            grid_h=grid_h,
            grid_w=grid_w,
        )


def _vision_merge_order_coords(
    grid_h: int, grid_w: int, merge_size: int
) -> torch.Tensor:
    """Return `(grid_h * grid_w, 2)` `(h, w)` coordinates in 2x2 spatial merge block order."""
    if grid_h % merge_size != 0 or grid_w % merge_size != 0:
        raise ValueError(
            f"grid_h ({grid_h}) and grid_w ({grid_w}) must be divisible by merge_size ({merge_size})"
        )
    mh = grid_h // merge_size
    mw = grid_w // merge_size
    h_idx = (
        torch.arange(grid_h, dtype=torch.long)
        .view(mh, merge_size, 1, 1)
        .expand(mh, merge_size, mw, merge_size)
    )
    w_idx = (
        torch.arange(grid_w, dtype=torch.long)
        .view(1, 1, mw, merge_size)
        .expand(mh, merge_size, mw, merge_size)
    )
    h_ord = h_idx.permute(0, 2, 1, 3).reshape(-1)
    w_ord = w_idx.permute(0, 2, 1, 3).reshape(-1)
    return torch.stack([h_ord, w_ord], dim=-1)


def compute_vision_pos_embed(
    pos_embed_weight: torch.Tensor,
    grid_h: int,
    grid_w: int,
    merge_size: int = 2,
) -> torch.Tensor:
    """Bilinearly resample `(num_grid^2, D)` pos_embed to `(grid_h * grid_w, D)` in merge order."""
    num_pos, dim = pos_embed_weight.shape
    side = int(round(num_pos**0.5))
    grid_2d = (
        pos_embed_weight.float().reshape(side, side, dim).permute(2, 0, 1).unsqueeze(0)
    )
    resampled = (
        F.interpolate(
            grid_2d, size=(grid_h, grid_w), mode="bilinear", align_corners=True
        )
        .squeeze(0)
        .permute(1, 2, 0)
    )
    mh = grid_h // merge_size
    mw = grid_w // merge_size
    ordered = (
        resampled.reshape(mh, merge_size, mw, merge_size, dim)
        .permute(0, 2, 1, 3, 4)
        .reshape(grid_h * grid_w, dim)
    )
    return ordered.to(pos_embed_weight.dtype).contiguous()


def compute_vision_rotary_cos_sin(
    grid_h: int,
    grid_w: int,
    head_dim: int,
    merge_size: int = 2,
    rope_theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute axial 2D vision RoPE `(cos, sin)` of shape `(grid_h*grid_w, 1, head_dim)`."""
    spatial_dim = head_dim // 2
    inv_freq = 1.0 / (
        rope_theta
        ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim)
    )
    coords = _vision_merge_order_coords(grid_h, grid_w, merge_size).float()
    freqs = coords[..., None] * inv_freq
    freqs = freqs.flatten(1)
    angles = torch.cat([freqs, freqs], dim=-1)
    return angles.cos().unsqueeze(1).contiguous(), angles.sin().unsqueeze(
        1
    ).contiguous()


class _KirinLinear(nn.Module):
    """Linear layer backed by Kirin X90 `VisionLinearLocalLM` (N=128 Panel-NZ + FP32 bias + fused epilogue)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        act_mode: int = ACT_NONE,
        row_div: int = 1,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.act_mode = act_mode
        self.row_div = row_div
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, std=0.02)
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.float32))
        self.can_use_vit_v2 = (
            128 <= in_features <= 8192
            and in_features % PANEL_N == 0
            and 128 <= out_features <= 8192
            and out_features % PANEL_N == 0
        )
        self.register_buffer("weight_nz", None, persistent=False)

    def pack_weight_nz(self) -> None:
        if self.can_use_vit_v2:
            self.weight_nz = pack_panel_nz_128(self.weight)

    def forward(
        self, x: torch.Tensor, add_src: torch.Tensor | None = None
    ) -> torch.Tensor:
        if x.dtype == torch.float16 and self.can_use_vit_v2:
            w_nz = (
                self.weight_nz
                if self.weight_nz is not None
                else pack_panel_nz_128(self.weight)
            )
            return torch.ops.cann_local_lm.vision_linear_local_lm(
                x, w_nz, self.bias.float(), add_src, self.act_mode, self.row_div
            )
        x_2d = x.reshape(-1, self.in_features)
        y = F.linear(x_2d.float(), self.weight.float(), self.bias.float())
        if self.act_mode == ACT_GELU_TANH:
            y = F.gelu(y, approximate="tanh")
        elif self.act_mode == ACT_GELU_EXACT:
            y = F.gelu(y, approximate="none")
        elif self.act_mode == ACT_ADD_SRC:
            if add_src is None:
                raise ValueError("_KirinLinear with act_mode=3 requires add_src")
            y = y + add_src.float()
        return y.to(x.dtype)


class _KirinLayerNorm(nn.Module):
    """Exact FP32-accumulated LayerNorm backed by Kirin X90 `VisionLayerNormLocalLM`."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(dim, dtype=torch.float32))
        self.eps = eps
        self.can_use_vit_v2 = 64 <= dim <= 2048 and dim % 64 == 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.float16 and self.can_use_vit_v2:
            return torch.ops.cann_local_lm.vision_layer_norm_local_lm(
                x, self.weight.float(), self.bias.float(), self.eps
            )
        return F.layer_norm(
            x.float(),
            (x.shape[-1],),
            self.weight.float(),
            self.bias.float(),
            self.eps,
        ).to(x.dtype)


class Qwen4VisionMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        padded_inter = ((intermediate_size + PANEL_N - 1) // PANEL_N) * PANEL_N
        self.intermediate_size = intermediate_size
        self.padded_intermediate_size = padded_inter
        self.linear_fc1 = _KirinLinear(
            hidden_size, padded_inter, act_mode=ACT_GELU_TANH
        )
        self.linear_fc2 = _KirinLinear(padded_inter, hidden_size, act_mode=ACT_ADD_SRC)

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(self.linear_fc1(x), add_src=residual)


class Qwen4VisionAttention(nn.Module):
    """Fused QKV projection + `VisionRopeAttnLocalLM` (2D RoPE + 16x72 FA-2) + residual proj."""

    def __init__(self, config: Qwen4VisionConfig):
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.scaling = self.head_dim**-0.5
        self.can_use_vit_v2 = self.num_heads == 16 and self.head_dim == 72
        self.qkv = _KirinLinear(self.dim, 3 * self.dim, act_mode=ACT_NONE)
        self.proj = _KirinLinear(self.dim, self.dim, act_mode=ACT_ADD_SRC)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        qkv = self.qkv(hidden_states)
        if qkv.dtype == torch.float16 and self.can_use_vit_v2 and qkv.shape[0] % 4 == 0:
            attn_out = torch.ops.cann_local_lm.vision_rope_attn_local_lm(
                qkv, cos, sin, self.scaling
            )
        else:
            seq_len = qkv.shape[0]
            qkv_f = qkv.float().reshape(seq_len, 3, self.num_heads, self.head_dim)
            q, k, v = qkv_f[:, 0], qkv_f[:, 1], qkv_f[:, 2]
            cos_f = cos.float().reshape(seq_len, 1, self.head_dim)
            sin_f = sin.float().reshape(seq_len, 1, self.head_dim)
            q = q * cos_f + _rotate_half(q) * sin_f
            k = k * cos_f + _rotate_half(k) * sin_f
            out = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                k.transpose(0, 1).unsqueeze(0),
                v.transpose(0, 1).unsqueeze(0),
                scale=self.scaling,
            )
            attn_out = (
                out.squeeze(0).transpose(0, 1).reshape(seq_len, self.dim).to(qkv.dtype)
            )
        return self.proj(attn_out, add_src=residual)


class Qwen4VisionBlock(nn.Module):
    def __init__(self, config: Qwen4VisionConfig):
        super().__init__()
        self.norm1 = _KirinLayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = _KirinLayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen4VisionAttention(config)
        self.mlp = Qwen4VisionMLP(config.hidden_size, config.intermediate_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.attn(
            self.norm1(hidden_states), cos, sin, residual=hidden_states
        )
        hidden_states = self.mlp(self.norm2(hidden_states), residual=hidden_states)
        return hidden_states


class Qwen4VisionPatchMerger(nn.Module):
    """Spatial 2x2 patch merger with zero-copy `row_div=4` and exact `nn.GELU()` (`act_mode=2`)."""

    def __init__(self, config: Qwen4VisionConfig):
        super().__init__()
        self.merged_dim = config.hidden_size * (config.spatial_merge_size**2)
        self.norm = _KirinLayerNorm(config.hidden_size, eps=1e-6)
        self.linear_fc1 = _KirinLinear(
            self.merged_dim,
            self.merged_dim,
            act_mode=ACT_GELU_EXACT,
            row_div=config.spatial_merge_size**2,
        )
        self.linear_fc2 = _KirinLinear(
            self.merged_dim, config.out_hidden_size, act_mode=ACT_NONE, row_div=1
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(self.linear_fc1(self.norm(x)))


class Qwen4VisionModel(nn.Module):
    """Static-grid Qwen4 ViT V2 (`[grid_h*grid_w, 1536]` -> `[grid_h*grid_w//4, 2048]`)."""

    def __init__(self, config: Qwen4VisionConfig):
        super().__init__()
        self.config = config
        patch_flat = (
            config.in_channels
            * config.temporal_patch_size
            * config.patch_size
            * config.patch_size
        )
        num_patches = config.grid_h * config.grid_w
        self.patch_proj = _KirinLinear(
            patch_flat, config.hidden_size, act_mode=ACT_ADD_SRC
        )
        self.blocks = nn.ModuleList(
            [Qwen4VisionBlock(config) for _ in range(config.depth)]
        )
        self.merger = Qwen4VisionPatchMerger(config)

        head_dim = config.head_dim
        self.register_buffer(
            "static_pos_embed",
            torch.zeros(num_patches, config.hidden_size, dtype=torch.float16),
        )
        cos, sin = compute_vision_rotary_cos_sin(
            config.grid_h,
            config.grid_w,
            head_dim,
            merge_size=config.spatial_merge_size,
            rope_theta=config.rope_theta,
        )
        self.register_buffer(
            "rotary_cos", cos.squeeze(1).to(torch.float16).contiguous()
        )
        self.register_buffer(
            "rotary_sin", sin.squeeze(1).to(torch.float16).contiguous()
        )

    def pack_weights_for_npu(self) -> None:
        """Pack all eligible FP16 linear weights into Kirin X90 N=128 Panel-NZ layout."""
        for mod in self.modules():
            if isinstance(mod, _KirinLinear):
                mod.pack_weight_nz()

    def load_from_hf_state(
        self, state: dict[str, torch.Tensor], dtype: torch.dtype = torch.float16
    ) -> None:
        """Load HF `model.visual.*` tensors, keeping LayerNorm params & Linear biases in FP32."""
        # Preserve FP32 storage for LayerNorm gamma/beta and Linear biases even after `.to(torch.float16)`.
        for mod in self.modules():
            if isinstance(mod, _KirinLayerNorm):
                mod.weight.data = mod.weight.data.to(torch.float32)
                mod.bias.data = mod.bias.data.to(torch.float32)
            elif isinstance(mod, _KirinLinear):
                mod.weight.data = mod.weight.data.to(dtype)
                mod.bias.data = mod.bias.data.to(torch.float32)
                mod.weight_nz = None

        mapped: dict[str, torch.Tensor] = {}
        pos_w: torch.Tensor | None = None
        dim = self.config.hidden_size
        padded_inter = self.config.padded_intermediate_size
        for k, v in state.items():
            name = k[len("model.visual.") :] if k.startswith("model.visual.") else k
            if name == "patch_embed.proj.weight":
                mapped["patch_proj.weight"] = v.to(dtype).reshape(dim, -1).contiguous()
            elif name == "patch_embed.proj.bias":
                mapped["patch_proj.bias"] = v.to(torch.float32).contiguous()
            elif name == "pos_embed.weight":
                pos_w = v
            elif (
                name.endswith(".norm1.weight")
                or name.endswith(".norm1.bias")
                or name.endswith(".norm2.weight")
                or name.endswith(".norm2.bias")
                or name in ("merger.norm.weight", "merger.norm.bias")
            ):
                mapped[name] = v.to(torch.float32).contiguous()
            elif name.endswith(".mlp.linear_fc1.weight"):
                w_pad = torch.zeros((padded_inter, dim), dtype=dtype)
                w_pad[: v.shape[0], :] = v.to(dtype)
                mapped[name] = w_pad.contiguous()
            elif name.endswith(".mlp.linear_fc1.bias"):
                b_pad = torch.zeros((padded_inter,), dtype=torch.float32)
                b_pad[: v.shape[0]] = v.to(torch.float32)
                mapped[name] = b_pad.contiguous()
            elif name.endswith(".mlp.linear_fc2.weight"):
                w_pad = torch.zeros((dim, padded_inter), dtype=dtype)
                w_pad[:, : v.shape[1]] = v.to(dtype)
                mapped[name] = w_pad.contiguous()
            elif name.endswith(".bias"):
                mapped[name] = v.to(torch.float32).contiguous()
            else:
                mapped[name] = (
                    v.to(dtype) if v.is_floating_point() else v
                ).contiguous()

        if pos_w is not None:
            mapped["static_pos_embed"] = compute_vision_pos_embed(
                pos_w,
                self.config.grid_h,
                self.config.grid_w,
                merge_size=self.config.spatial_merge_size,
            ).to(dtype)

        missing, unexpected = self.load_state_dict(mapped, strict=False)
        non_buf_missing = [m for m in missing if m not in ("rotary_cos", "rotary_sin")]
        if non_buf_missing or unexpected:
            raise RuntimeError(
                f"Qwen4VisionModel state mismatch: missing={non_buf_missing}, unexpected={unexpected}"
            )

        # Re-cast registered buffers so FP32 golden references remain pure FP32.
        cos, sin = compute_vision_rotary_cos_sin(
            self.config.grid_h,
            self.config.grid_w,
            self.config.head_dim,
            merge_size=self.config.spatial_merge_size,
            rope_theta=self.config.rope_theta,
        )
        self.static_pos_embed = self.static_pos_embed.to(dtype)
        self.rotary_cos = cos.squeeze(1).to(dtype).contiguous()
        self.rotary_sin = sin.squeeze(1).to(dtype).contiguous()
        if dtype == torch.float16:
            self.pack_weights_for_npu()

    def forward(self, pixel_patches: torch.Tensor) -> torch.Tensor:
        x = self.patch_proj(pixel_patches, add_src=self.static_pos_embed)
        for blk in self.blocks:
            x = blk(x, self.rotary_cos, self.rotary_sin)
        return self.merger(x)


class Qwen4VisionWrapper(nn.Module):
    """Exportable static-grid Qwen4 ViT V2 wrapper (`[grid_h*grid_w, 1536]` -> `[merged, 2048]`)."""

    def __init__(self, vision_model: Qwen4VisionModel):
        super().__init__()
        self.vision_model = vision_model

    def get_sample_inputs(self) -> tuple[torch.Tensor]:
        cfg = self.vision_model.config
        dtype = self.vision_model.patch_proj.weight.dtype
        num_patches = cfg.grid_h * cfg.grid_w
        patch_flat = (
            cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size
        )
        return (torch.zeros(num_patches, patch_flat, dtype=dtype),)

    def forward(self, pixel_patches: torch.Tensor) -> torch.Tensor:
        return self.vision_model(pixel_patches)


class Qwen4VisionPart0Wrapper(nn.Module):
    """First half of static-grid Qwen4 ViT (`patch_proj + blocks[:split_idx]`) for multi-stream splitting."""

    def __init__(self, vision_model: Qwen4VisionModel, split_idx: int = 14):
        super().__init__()
        self.config = vision_model.config
        self.patch_proj = vision_model.patch_proj
        self.blocks = nn.ModuleList(list(vision_model.blocks[:split_idx]))
        self.register_buffer("static_pos_embed", vision_model.static_pos_embed)
        self.register_buffer("rotary_cos", vision_model.rotary_cos)
        self.register_buffer("rotary_sin", vision_model.rotary_sin)

    def get_sample_inputs(self) -> tuple[torch.Tensor]:
        cfg = self.config
        dtype = self.patch_proj.weight.dtype
        num_patches = cfg.grid_h * cfg.grid_w
        patch_flat = (
            cfg.in_channels * cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size
        )
        return (torch.zeros(num_patches, patch_flat, dtype=dtype),)

    def forward(self, pixel_patches: torch.Tensor) -> torch.Tensor:
        x = self.patch_proj(pixel_patches, add_src=self.static_pos_embed)
        for blk in self.blocks:
            x = blk(x, self.rotary_cos, self.rotary_sin)
        return x


class Qwen4VisionPart1Wrapper(nn.Module):
    """Second half of static-grid Qwen4 ViT (`blocks[split_idx:] + merger`) for multi-stream splitting."""

    def __init__(self, vision_model: Qwen4VisionModel, split_idx: int = 14):
        super().__init__()
        self.config = vision_model.config
        self.blocks = nn.ModuleList(list(vision_model.blocks[split_idx:]))
        self.merger = vision_model.merger
        self.register_buffer("rotary_cos", vision_model.rotary_cos)
        self.register_buffer("rotary_sin", vision_model.rotary_sin)

    def get_sample_inputs(self) -> tuple[torch.Tensor]:
        cfg = self.config
        dtype = (
            self.blocks[0].attn.qkv.weight.dtype
            if len(self.blocks) > 0
            else self.merger.linear_fc1.weight.dtype
        )
        num_patches = cfg.grid_h * cfg.grid_w
        return (torch.zeros(num_patches, cfg.hidden_size, dtype=dtype),)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        x = hidden_states
        for blk in self.blocks:
            x = blk(x, self.rotary_cos, self.rotary_sin)
        return self.merger(x)
