"""
transformer.py
==============
Two-component architecture for multiview feature encoding and decoding:
- MultiviewTransformer: Cross-view encoder with PRoPE / 2D RoPE position embeddings.
- PatchDecoderPrope: Geometry-aware decoder cross-attending with PRoPE.
- PatchDecoderPlucker: Decoder querying via Plücker ray embeddings and 2D RoPE.
"""

from __future__ import annotations

import math
from functools import partial
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask
    HAS_FLEX_ATTN = True
except ImportError:
    HAS_FLEX_ATTN = False

__all__ = [
    "MultiviewTransformer",
    "GQASelfAttention",
    "GQACrossAttention",
    "AdaLN",
    "PatchDecoderPrope",
    "PatchDecoderPlucker",
]

# ==============================================================================
# 1. PRoPE Primitives & 3D Geometry Transforms
# ==============================================================================

def _invert_SE3(T: torch.Tensor) -> torch.Tensor:
    r"""Closed-form inverse of a batch of SE(3) 4x4 rigid transformation matrices.

    Given a transformation matrix:
    .. math::
        T = \begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix} \in \mathrm{SE}(3)

    where :math:`R \in \mathrm{SO}(3)` and :math:`t \in \mathbb{R}^3`, its analytic inverse is:
    .. math::
        T^{-1} = \begin{bmatrix} R^T & -R^T t \\ 0 & 1 \end{bmatrix}

    Args:
        T: Batch of SE(3) transformation matrices of shape (..., 4, 4).

    Returns:
        Inverted SE(3) transformation matrices of shape (..., 4, 4).
    """
    Rinv = T[..., :3, :3].transpose(-1, -2)
    out = torch.zeros_like(T)
    out[..., :3, :3] = Rinv
    out[..., :3, 3] = -torch.einsum("...ij,...j->...i", Rinv, T[..., :3, 3])
    out[..., 3, 3] = 1.0
    return out


def _lift_K(K: torch.Tensor) -> torch.Tensor:
    r"""Lift a batch of 3x3 pinhole intrinsic matrices to homogeneous 4x4 form.

    Given pinhole intrinsic matrix:
    .. math::
        K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}

    its lifted 4x4 representation is:
    .. math::
        \tilde{K} = \begin{bmatrix}
            f_x & 0 & c_x & 0 \\
            0 & f_y & c_y & 0 \\
            0 & 0 & 1 & 0 \\
            0 & 0 & 0 & 1
        \end{bmatrix}

    Args:
        K: Pinhole camera intrinsic matrices of shape (..., 3, 3).

    Returns:
        Homogeneous 4x4 intrinsic matrices of shape (..., 4, 4).
    """
    out = torch.zeros(K.shape[:-2] + (4, 4), device=K.device, dtype=K.dtype)
    out[..., :3, :3] = K
    out[..., 3, 3] = 1.0
    return out


def _invert_K(K: torch.Tensor) -> torch.Tensor:
    r"""Analytic inverse of a batch of 3x3 pinhole intrinsic matrices (zero skew).

    Given zero-skew intrinsic matrix:
    .. math::
        K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}

    its closed-form inverse is:
    .. math::
        K^{-1} = \begin{bmatrix}
            1/f_x & 0 & -c_x/f_x \\
            0 & 1/f_y & -c_y/f_y \\
            0 & 0 & 1
        \end{bmatrix}

    Args:
        K: Pinhole camera intrinsic matrices of shape (..., 3, 3).

    Returns:
        Inverse intrinsic matrices of shape (..., 3, 3).
    """
    eps = 1e-5
    fx = K[..., 0, 0].clamp(min=eps)
    fy = K[..., 1, 1].clamp(min=eps)

    out = torch.zeros_like(K)
    out[..., 0, 0] = 1.0 / fx
    out[..., 1, 1] = 1.0 / fy
    out[..., 0, 2] = -K[..., 0, 2] / fx
    out[..., 1, 2] = -K[..., 1, 2] / fy
    out[..., 2, 2] = 1.0
    return out


def _normalize_Ks(Ks: torch.Tensor, W: int, H: int) -> torch.Tensor:
    r"""Normalize camera intrinsics to centered coordinate convention [-0.5, 0.5].

    Maps continuous image pixel coordinates :math:`(u, v) \in [0, W] \times [0, H]` to
    the normalized centered image plane :math:`(u', v') \in [-0.5, 0.5] \times [-0.5, 0.5]`:
    .. math::
        u' = \frac{u}{W} - 0.5, \quad v' = \frac{v}{H} - 0.5

    The transformed parameters are:
    .. math::
        f_x' = \frac{f_x}{W}, \quad f_y' = \frac{f_y}{H}, \quad c_x' = \frac{c_x}{W} - 0.5, \quad c_y' = \frac{c_y}{H} - 0.5

    Args:
        Ks: Intrinsic matrices in pixel units of shape (..., 3, 3).
        W: Image width in pixels.
        H: Image height in pixels.

    Returns:
        Normalized intrinsic matrices of shape (..., 3, 3).
    """
    K = Ks.clone()
    K[..., 0, 0] = Ks[..., 0, 0] / W
    K[..., 1, 1] = Ks[..., 1, 1] / H
    K[..., 0, 2] = Ks[..., 0, 2] / W - 0.5
    K[..., 1, 2] = Ks[..., 1, 2] / H - 0.5
    K[..., 2, 2] = 1.0
    return K


def _rope_precompute_coeffs(
    positions: torch.Tensor,
    freq_base: float,
    freq_scale: float,
    feat_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Precompute cosine and sine coefficients for Rotary Position Embeddings (RoPE).

    For position indices :math:`p` and frequency bands :math:`k \in \{0, \dots, \text{num\_freqs}-1\}`:
    .. math::
        \omega_k = \text{freq\_scale} \cdot (\text{freq\_base})^{-k / \text{num\_freqs}}
        \theta_{p, k} = p \cdot \omega_k

    Args:
        positions: 1D tensor of integer grid positions of shape (N,).
        freq_base: Base frequency for exponential progression (e.g., 1000.0).
        freq_scale: Multiplicative scaling factor for frequencies.
        feat_dim: Dimension of feature sub-vector (num_freqs = feat_dim // 2).

    Returns:
        Tuple of (cos, sin) tensors of shape (1, 1, N, num_freqs).
    """
    num_freqs = feat_dim // 2
    freqs = freq_scale * (
        freq_base
        ** (
            -torch.arange(num_freqs, device=positions.device, dtype=torch.float32)[None, None, None, :]
            / num_freqs
        )
    )
    angles = positions.float()[None, None, :, None] * freqs
    return torch.cos(angles), torch.sin(angles)


def _rope_apply_coeffs(
    feats: torch.Tensor,
    coeffs: Tuple[torch.Tensor, torch.Tensor],
    inverse: bool = False,
) -> torch.Tensor:
    r"""Apply 2D Givens rotation to feature pairs using precomputed RoPE coefficients.

    For 2D sub-vector :math:`(x, y)` and angle :math:`\theta`:
    Forward:
    .. math::
        \begin{bmatrix} x' \\ y' \end{bmatrix} =
        \begin{bmatrix} \cos\theta & \sin\theta \\ -\sin\theta & \cos\theta \end{bmatrix}
        \begin{bmatrix} x \\ y \end{bmatrix}
    Inverse:
    .. math::
        \begin{bmatrix} x' \\ y' \end{bmatrix} =
        \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}
        \begin{bmatrix} x \\ y \end{bmatrix}

    Args:
        feats: Feature tensor of shape (..., feat_dim).
        coeffs: Tuple of (cos, sin) precomputed coefficients.
        inverse: If True, applies transpose rotation matrix.

    Returns:
        Rotated features of same shape as feats.
    """
    cos, sin = coeffs
    if cos.shape[2] != feats.shape[2]:
        n = feats.shape[2] // cos.shape[2]
        cos = cos.repeat(1, 1, n, 1)
        sin = sin.repeat(1, 1, n, 1)
    cos = cos.to(feats.dtype)
    sin = sin.to(feats.dtype)
    x = feats[..., : feats.shape[-1] // 2]
    y = feats[..., feats.shape[-1] // 2 :]
    if not inverse:
        return torch.cat([cos * x + sin * y, -sin * x + cos * y], dim=-1)
    else:
        return torch.cat([cos * x - sin * y, sin * x + cos * y], dim=-1)


def _apply_tiled_projmat(feats: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    r"""Apply tiled 4x4 camera projection matrix to feature channels.

    Splits the head feature dimension into 4D coordinate sub-vectors and contracts
    with the camera transformation matrix :math:`M`:
    .. math::
        y_{...i} = \sum_j M_{ij} x_{...j}

    Followed by RMS normalization across the feature dimension for variance stabilization.

    Args:
        feats: Feature tensor of shape (B, num_heads, seq_len, head_dim).
        matrix: Projection / camera matrix of shape (B, num_cameras, 4, 4).

    Returns:
        Transformed feature tensor of shape (B, num_heads, seq_len, head_dim).
    """
    B, H, S, D = feats.shape
    cameras = matrix.shape[1]
    Dm = matrix.shape[-1]
    matrix = matrix.to(feats.dtype)
    out = torch.einsum(
        "bcij,bncpkj->bncpki",
        matrix,
        feats.reshape(B, H, cameras, S // cameras, D // Dm, Dm),
    ).reshape(feats.shape)
    return F.rms_norm(out, out.shape[-1:])


def _apply_block_diagonal(feats: torch.Tensor, func_size_pairs: list) -> torch.Tensor:
    """Apply a sequence of transformation functions block-diagonally along channel dimension."""
    funcs, sizes = zip(*func_size_pairs)
    blocks = torch.split(feats, list(sizes), dim=-1)
    return torch.cat([f(b) for f, b in zip(funcs, blocks)], dim=-1)


def _build_rope2d_fns(
    patches_x: int,
    patches_y: int,
    head_dim: int,
    device: torch.device,
) -> Tuple[Callable, Callable, Callable]:
    r"""Build standard 2D Rotary Position Embedding (RoPE) functions for patch grids.

    Encodes 2D spatial positions :math:`(x, y)` on a regular patch grid:
    .. math::
        x \in \{0, \dots, \text{patches\_x}-1\}, \quad y \in \{0, \dots, \text{patches\_y}-1\}

    The head dimension is partitioned equally between :math:`x` and :math:`y` coordinates:
    :math:`\text{dim}_x = \text{head\_dim} / 2` and :math:`\text{dim}_y = \text{head\_dim} / 2`.
    Position angles are generated using geometric frequency progressions:
    .. math::
        \omega_k = \text{freq\_scale} \cdot (\text{freq\_base})^{-k / (\text{num\_freqs})}

    Returns:
        Tuple of (apply_q, apply_kv, apply_o) callables for transforming queries,
        keys/values, and attention output.
    """
    assert head_dim % 4 == 0

    coeffs_x = _rope_precompute_coeffs(
        torch.tile(torch.arange(patches_x, device=device), (patches_y,)),
        freq_base=1000.0, freq_scale=1.5, feat_dim=head_dim // 2,
    )
    coeffs_y = _rope_precompute_coeffs(
        torch.repeat_interleave(torch.arange(patches_y, device=device), patches_x),
        freq_base=1000.0, freq_scale=1.5, feat_dim=head_dim // 2,
    )

    # For pure 2D RoPE the full head_dim is split evenly between x and y
    transforms = [
        (partial(_rope_apply_coeffs, coeffs=coeffs_x), head_dim // 2),
        (partial(_rope_apply_coeffs, coeffs=coeffs_y), head_dim // 2),
    ]
    transforms_inv = [
        (partial(_rope_apply_coeffs, coeffs=coeffs_x, inverse=True), head_dim // 2),
        (partial(_rope_apply_coeffs, coeffs=coeffs_y, inverse=True), head_dim // 2),
    ]

    apply_qkv = partial(_apply_block_diagonal, func_size_pairs=transforms)
    apply_o = partial(_apply_block_diagonal, func_size_pairs=transforms_inv)
    return apply_qkv, apply_qkv, apply_o


def _build_prope_fns(
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    image_width: int,
    image_height: int,
    patches_x: int,
    patches_y: int,
    head_dim: int,
) -> Tuple[Callable, Callable, Callable]:
    r"""Build 3D Projective Rotary Position Embedding (PRoPE) functions.

    PRoPE couples 3D camera geometry with 2D spatial position embeddings.
    Given normalized camera intrinsics :math:`\tilde{K}_n` and camera-to-world
    extrinsics :math:`T_{\text{c2w}} \in \mathrm{SE}(3)`:
    .. math::
        P = \tilde{K}_n \cdot T_{\text{c2w}}, \quad P^{-1} = T_{\text{c2w}}^{-1} \cdot \tilde{K}_n^{-1}

    The feature channels are split into projective geometry channels (size :math:`\text{head\_dim}/2`)
    and 2D spatial RoPE channels (size :math:`\text{head\_dim}/4` each for :math:`x` and :math:`y`):
    - Queries :math:`Q`: transformed by :math:`P^T` and forward 2D RoPE.
    - Keys :math:`K`: transformed by :math:`P^{-1}` and forward 2D RoPE.
    - Output projection :math:`O`: transformed by :math:`P` and inverse 2D RoPE.

    Dot-product attention :math:`Q K^T` geometrically encodes the relative projective
    epipolar geometry between different camera views.

    Args:
        viewmats: Camera-to-world matrices of shape (B, num_cameras, 4, 4).
        Ks: Intrinsic matrices in pixel units of shape (B, num_cameras, 3, 3).
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        patches_x: Number of patch columns.
        patches_y: Number of patch rows.
        head_dim: Attention head dimension (must be divisible by 4).

    Returns:
        Tuple of (apply_q, apply_kv, apply_o) transform functions.
    """
    assert head_dim % 4 == 0
    device = viewmats.device

    with torch.autocast(device_type="cuda", enabled=False):
        viewmats = viewmats.to(torch.float32)
        Ks = Ks.to(torch.float32)

        Kn = _normalize_Ks(Ks, image_width, image_height)
        P = torch.einsum("...ij,...jk->...ik", _lift_K(Kn), viewmats)
        P_inv = torch.einsum("...ij,...jk->...ik", _invert_SE3(viewmats), _lift_K(_invert_K(Kn)))
        P_T = P.transpose(-1, -2)

        coeffs_x = _rope_precompute_coeffs(
            torch.tile(torch.arange(patches_x, device=device), (patches_y,)),
            freq_base=1000.0, freq_scale=1.5, feat_dim=head_dim // 4,
        )
        coeffs_y = _rope_precompute_coeffs(
            torch.repeat_interleave(torch.arange(patches_y, device=device), patches_x),
            freq_base=1000.0, freq_scale=1.5, feat_dim=head_dim // 4,
        )

    transforms_q = [
        (partial(_apply_tiled_projmat, matrix=P_T), head_dim // 2),
        (partial(_rope_apply_coeffs, coeffs=coeffs_x), head_dim // 4),
        (partial(_rope_apply_coeffs, coeffs=coeffs_y), head_dim // 4),
    ]
    transforms_kv = [
        (partial(_apply_tiled_projmat, matrix=P_inv), head_dim // 2),
        (partial(_rope_apply_coeffs, coeffs=coeffs_x), head_dim // 4),
        (partial(_rope_apply_coeffs, coeffs=coeffs_y), head_dim // 4),
    ]
    transforms_o = [
        (partial(_apply_tiled_projmat, matrix=P), head_dim // 2),
        (partial(_rope_apply_coeffs, coeffs=coeffs_x, inverse=True), head_dim // 4),
        (partial(_rope_apply_coeffs, coeffs=coeffs_y, inverse=True), head_dim // 4),
    ]

    apply_q = partial(_apply_block_diagonal, func_size_pairs=transforms_q)
    apply_kv = partial(_apply_block_diagonal, func_size_pairs=transforms_kv)
    apply_o = partial(_apply_block_diagonal, func_size_pairs=transforms_o)
    return apply_q, apply_kv, apply_o


# ==============================================================================
# 2. Core Attention Modules
# ==============================================================================

class GQASelfAttention(nn.Module):
    """Grouped-Query Self-Attention module supporting optional RoPE/PRoPE."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_kv_heads: int,
        dropout: float = 0.0,
        is_pointwise: bool = False,
    ):
        super().__init__()
        self.is_pointwise = is_pointwise
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = embed_dim // num_heads
        self.group_size = num_heads // num_kv_heads
        self.dropout = dropout

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, num_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

    def _to_heads(self, x: torch.Tensor, n_heads: int) -> torch.Tensor:
        B, S, _ = x.shape
        return x.view(B, S, n_heads, self.head_dim).transpose(1, 2)

    def _expand_kv(self, x: torch.Tensor) -> torch.Tensor:
        B, kv_h, S, D = x.shape
        return x.unsqueeze(2).expand(B, kv_h, self.group_size, S, D).reshape(B, self.num_heads, S, D)

    def forward(
        self,
        x: torch.Tensor,
        num_register: int = 0,
        apply_q: Optional[Callable] = None,
        apply_kv: Optional[Callable] = None,
        apply_o: Optional[Callable] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, S, C = x.shape

        if self.is_pointwise:
            return x + self.out_proj(x)

        q = self._to_heads(self.q_proj(x), self.num_heads)
        k = self._to_heads(self.k_proj(x), self.num_kv_heads)
        v = self._to_heads(self.v_proj(x), self.num_kv_heads)

        if apply_q is not None:
            q_reg, q_img = q[:, :, :num_register], q[:, :, num_register:]
            k_reg, k_img = k[:, :, :num_register], k[:, :, num_register:]
            v_reg, v_img = v[:, :, :num_register], v[:, :, num_register:]

            q_img = apply_q(q_img)
            k_img = apply_kv(k_img)
            v_img = apply_kv(v_img)

            q = torch.cat([q_reg, q_img], dim=2)
            k = torch.cat([k_reg, k_img], dim=2)
            v = torch.cat([v_reg, v_img], dim=2)

        k = self._expand_kv(k)
        v = self._expand_kv(v)

        if HAS_FLEX_ATTN and type(mask).__name__ == "BlockMask":
            out = flex_attention(
                q, k, v,
                block_mask=mask,
            )
        else:
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=mask,
                dropout_p=self.dropout if self.training else 0.0,
            )

        if apply_o is not None:
            out_reg, out_img = out[:, :, :num_register], out[:, :, num_register:]
            out_img = apply_o(out_img)
            out = torch.cat([out_reg, out_img], dim=2)

        return self.out_proj(out.transpose(1, 2).contiguous().view(B, S, C))


class GQACrossAttention(nn.Module):
    """Grouped-Query Cross-Attention module supporting optional RoPE/PRoPE."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_kv_heads: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = embed_dim // num_heads
        self.group_size = num_heads // num_kv_heads
        self.dropout = dropout

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, num_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

    def _to_heads(self, x: torch.Tensor, n_heads: int) -> torch.Tensor:
        B, S, _ = x.shape
        return x.view(B, S, n_heads, self.head_dim).transpose(1, 2)

    def _expand_kv(self, x: torch.Tensor) -> torch.Tensor:
        B, kv_h, S, D = x.shape
        return x.unsqueeze(2).expand(B, kv_h, self.group_size, S, D).reshape(B, self.num_heads, S, D)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        num_register: int = 0,
        apply_q: Optional[Callable] = None,
        apply_kv: Optional[Callable] = None,
        apply_o: Optional[Callable] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, Sq, C = x.shape

        q = self._to_heads(self.q_proj(x), self.num_heads)
        k = self._to_heads(self.k_proj(context), self.num_kv_heads)
        v = self._to_heads(self.v_proj(context), self.num_kv_heads)

        if apply_q is not None:
            q_reg, q_img = q[:, :, :num_register], q[:, :, num_register:]
            q_img = apply_q(q_img)
            q = torch.cat([q_reg, q_img], dim=2)
            k = apply_kv(k)
            v = apply_kv(v)

        k = self._expand_kv(k)
        v = self._expand_kv(v)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
        )

        if apply_o is not None:
            out_reg, out_img = out[:, :, :num_register], out[:, :, num_register:]
            out_img = apply_o(out_img)
            out = torch.cat([out_reg, out_img], dim=2)

        return self.out_proj(out.transpose(1, 2).contiguous().view(B, Sq, C))


# ==============================================================================
# 3. Transformer Building Blocks
# ==============================================================================

class AdaLN(nn.Module):
    """Adaptive Layer Normalization block for conditional generation."""

    def __init__(self, embed_dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.linear = nn.Linear(cond_dim, 2 * embed_dim)
        nn.init.normal_(self.linear.weight, std=0.01)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale = self.linear(cond).chunk(2, dim=-1)
        return self.norm(x) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class _MLP(nn.Module):
    def __init__(self, embed_dim: int, expansion: int = 2, dropout: float = 0.0):
        super().__init__()
        hidden = embed_dim * expansion
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _EncoderBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_kv_heads: int,
        dropout: float = 0.0,
        is_pointwise: bool = False,
    ):
        super().__init__()
        self.norm_attn = nn.LayerNorm(embed_dim)
        self.attn = GQASelfAttention(embed_dim, num_heads, num_kv_heads, dropout, is_pointwise=is_pointwise)
        self.norm_mlp = nn.LayerNorm(embed_dim)
        self.mlp = _MLP(embed_dim, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        num_register: int = 0,
        apply_q: Optional[Callable] = None,
        apply_kv: Optional[Callable] = None,
        apply_o: Optional[Callable] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + self.attn(
            self.norm_attn(x),
            num_register=num_register,
            apply_q=apply_q, apply_kv=apply_kv, apply_o=apply_o,
            mask=mask,
        )
        x = x + self.mlp(self.norm_mlp(x))
        return x


class _DecoderBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_kv_heads: int,
        cond_dim: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.attn = GQACrossAttention(embed_dim, num_heads, num_kv_heads, dropout)
        self.norm_mlp = nn.LayerNorm(embed_dim)
        self.mlp = _MLP(embed_dim, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        cond: torch.Tensor,
        num_register: int = 0,
        apply_q: Optional[Callable] = None,
        apply_kv: Optional[Callable] = None,
        apply_o: Optional[Callable] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        nx = self.norm_q(x)
        x = x + self.attn(
            nx, self.norm_kv(context),
            num_register=num_register,
            apply_q=apply_q, apply_kv=apply_kv, apply_o=apply_o,
            mask=mask,
        )
        nx_mlp = self.norm_mlp(x)
        x = x + self.mlp(nx_mlp)
        return x


class _CrossAttnBlock(nn.Module):
    """Plain cross-attention block without pose conditioning."""

    def __init__(self, embed_dim: int, num_heads: int, num_kv_heads: int, dropout: float = 0.0):
        super().__init__()
        head_dim = embed_dim // num_heads
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.group_size = num_heads // num_kv_heads
        self.dropout = dropout

        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, num_kv_heads * head_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.norm_mlp = nn.LayerNorm(embed_dim)
        self.mlp = _MLP(embed_dim, dropout=dropout)

    def _to_heads(self, x: torch.Tensor, n: int) -> torch.Tensor:
        B, S, _ = x.shape
        return x.view(B, S, n, self.head_dim).transpose(1, 2)

    def _expand_kv(self, x: torch.Tensor) -> torch.Tensor:
        B, kv_h, S, D = x.shape
        return x.unsqueeze(2).expand(B, kv_h, self.group_size, S, D).reshape(B, self.num_heads, S, D)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        B, Sq, _ = x.shape
        q = self._to_heads(self.q_proj(self.norm_q(x)), self.num_heads)
        k = self._to_heads(self.k_proj(self.norm_kv(context)), self.num_kv_heads)
        v = self._to_heads(self.v_proj(self.norm_kv(context)), self.num_kv_heads)
        k = self._expand_kv(k)
        v = self._expand_kv(v)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        out = self.out_proj(out.transpose(1, 2).contiguous().view(B, Sq, -1))
        x = x + out
        x = x + self.mlp(self.norm_mlp(x))
        return x


# ==============================================================================
# 4. Multiview Components
# ==============================================================================

class MultiviewTransformer(nn.Module):
    """Multiview encoder transformer supporting PRoPE and 2D RoPE position embeddings.

    Encodes multi-camera patch token sequences into a globally contextualized
    multi-view feature representation.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_kv_heads: int,
        patches_x: int,
        patches_y: int,
        image_width: int,
        image_height: int,
        num_layers: int = 20,
        rope_mode: str = "rope2d",  # "prope" | "rope2d" | "none"
        num_register_tokens: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.patches_x = patches_x
        self.patches_y = patches_y
        self.image_width = image_width
        self.image_height = image_height
        self.num_register_tokens = num_register_tokens
        self.num_layers = num_layers
        self.head_dim = embed_dim // num_heads

        self.layers = nn.ModuleList([
            _EncoderBlock(embed_dim, num_heads, num_kv_heads, dropout)
            for _ in range(num_layers)
        ])

        self.rope_mode = rope_mode
        self.register_tokens = (
            nn.Parameter(torch.randn(1, num_register_tokens, embed_dim) * 0.02)
            if num_register_tokens > 0 else None
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        viewmats: torch.Tensor,
        Ks: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode multiview patch tokens.

        Args:
            x: Input patch tokens of shape (B, num_views, P, embed_dim).
            viewmats: Camera-to-world matrices of shape (B, num_views, 4, 4).
            Ks: Camera intrinsic matrices of shape (B, num_views, 3, 3).
            mask: Optional attention mask.

        Returns:
            Contextualized patch tokens of shape (B, num_views * P, embed_dim).
        """
        B, num_views = x.shape[:2]
        P = self.patches_x * self.patches_y

        x = x.reshape(B, num_views * P, -1)

        num_reg = 0
        if self.register_tokens is not None:
            regs = self.register_tokens.expand(B, -1, -1)
            x = torch.cat([regs, x], dim=1)
            num_reg = self.num_register_tokens

        prope_fns = None
        if self.rope_mode == "prope":
            prope_fns = _build_prope_fns(
                viewmats,
                Ks,
                self.image_width, self.image_height,
                self.patches_x, self.patches_y,
                self.head_dim,
            )
        elif self.rope_mode == "rope2d":
            prope_fns = _build_rope2d_fns(
                self.patches_x, self.patches_y,
                self.head_dim,
                device=x.device,
            )

        for layer in self.layers:
            apply_q = apply_kv = apply_o = None
            if prope_fns is not None:
                apply_q, apply_kv, apply_o = prope_fns
            x = layer(
                x,
                num_register=num_reg,
                apply_q=apply_q, apply_kv=apply_kv, apply_o=apply_o,
                mask=mask,
            )

        x = self.norm(x)

        if self.register_tokens is not None:
            x = x[:, num_reg:, :]

        return x


class PatchDecoderPrope(nn.Module):
    """Geometry-aware patch decoder cross-attending to reference views using PRoPE.

    Per-layer architecture:
        1. _DecoderBlock: PRoPE cross-attention to reference multiview context.
        2. _EncoderBlock: Self-attention with optional spatial k-NN / window mask.

    Receptive field is controlled by `self_attn_receptive_field`:
        - 1: pointwise / independent token processing.
        - window_size: local non-overlapping spatial window.
        - None: full global self-attention across all patches.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_kv_heads: int,
        patches_x: int,
        patches_y: int,
        image_width: int,
        image_height: int,
        num_layers: int = 8,
        num_register_tokens: int = 1,
        dropout: float = 0.0,
        self_attn_receptive_field: Optional[int] = 1,
    ):
        super().__init__()
        self.patches_x = patches_x
        self.patches_y = patches_y
        self.image_width = image_width
        self.image_height = image_height
        self.num_register_tokens = num_register_tokens
        self.num_layers = num_layers
        self.head_dim = embed_dim // num_heads

        self.base_query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        self.register_tokens = (
            nn.Parameter(torch.randn(1, num_register_tokens, embed_dim) * 0.02)
            if num_register_tokens > 0 else None
        )

        self.cond_mlp = nn.Sequential(
            nn.Linear(16 + 9, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

        self.cross_layers = nn.ModuleList([
            _DecoderBlock(embed_dim, num_heads, num_kv_heads, cond_dim=embed_dim, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.self_layers = nn.ModuleList([
            _EncoderBlock(
                embed_dim, num_heads, num_kv_heads, dropout=dropout,
                is_pointwise=(self_attn_receptive_field == 1),
            )
            for _ in range(num_layers)
        ])

        self.injection_gates = nn.ParameterList([
            nn.Parameter(torch.full((1, 1, embed_dim), 0.01))
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.self_attn_receptive_field = self_attn_receptive_field

        if HAS_FLEX_ATTN:
            self.self_attn_mask = None
        else:
            self.register_buffer(
                "self_attn_mask",
                self._build_block_mask(patches_x, patches_y, self_attn_receptive_field),
                persistent=False,
            )

    @staticmethod
    def _build_knn_mask(
        patches_x: int,
        patches_y: int,
        top_k: Optional[int],
    ) -> Optional[torch.Tensor]:
        """Build a [P, P] boolean mask where patch j is within top_k nearest neighbours of patch i."""
        if top_k is None:
            return None

        P = patches_x * patches_y
        ys = torch.arange(patches_y).repeat_interleave(patches_x)
        xs = torch.arange(patches_x).repeat(patches_y)
        coords = torch.stack([xs, ys], dim=-1).float()

        diff = coords.unsqueeze(0) - coords.unsqueeze(1)
        dists = (diff ** 2).sum(-1)

        k = min(top_k, P)
        _, indices = dists.topk(k, dim=-1, largest=False)

        mask = torch.zeros(P, P, dtype=torch.bool)
        mask.scatter_(1, indices, True)
        return mask

    @staticmethod
    def _build_block_mask(
        patches_x: int,
        patches_y: int,
        window_size: Optional[int],
    ) -> Optional[torch.Tensor]:
        """Build [P, P] boolean mask for non-overlapping window_size x window_size blocks."""
        if window_size is None:
            return None

        assert patches_x % window_size == 0
        assert patches_y % window_size == 0

        P = patches_x * patches_y
        rows = torch.arange(P) // patches_x
        cols = torch.arange(P) % patches_x

        block_row = rows // window_size
        block_col = cols // window_size
        block_id = block_row * (patches_x // window_size) + block_col

        same_block = block_id.unsqueeze(0) == block_id.unsqueeze(1)
        return same_block

    def _build_register_mask(
        self,
        num_reg: int,
        P: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Prepend full attention for register tokens to the spatial patch mask."""
        if self.self_attn_mask is None:
            return None

        total = num_reg + P
        full_mask = torch.zeros(total, total, dtype=torch.bool, device=device)
        full_mask[:num_reg, :] = True
        full_mask[:, :num_reg] = True
        full_mask[num_reg:, num_reg:] = self.self_attn_mask
        return full_mask

    def forward(
        self,
        context: torch.Tensor,
        target_viewmats: torch.Tensor,
        target_Ks: torch.Tensor,
        ref_viewmats: torch.Tensor,
        ref_Ks: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Decode target novel view patch features from reference multiview context.

        Args:
            context: Reference multiview context tokens of shape (B, S_ctx, embed_dim).
            target_viewmats: Target camera extrinsics of shape (B, 4, 4) or (B, 1, 4, 4).
            target_Ks: Target camera intrinsics of shape (B, 3, 3) or (B, 1, 3, 3).
            ref_viewmats: Reference camera extrinsics of shape (B, num_refs, 4, 4).
            ref_Ks: Reference camera intrinsics of shape (B, num_refs, 3, 3).
            mask: Optional attention mask.

        Returns:
            Tuple of (decoded_tokens, list_of_layer_intermediate_tokens).
        """
        B, P = context.shape[0], self.patches_x * self.patches_y

        cond = self.cond_mlp(torch.cat([target_viewmats.reshape(B, -1), target_Ks.reshape(B, -1)], dim=-1))

        x0 = self.base_query.expand(B, P, -1)
        x = x0

        num_reg = 0
        if self.register_tokens is not None:
            regs = self.register_tokens.expand(B, -1, -1)
            x = torch.cat([regs, x], dim=1)
            num_reg = self.num_register_tokens

        target_prope_fns = _build_prope_fns(
            target_viewmats, target_Ks,
            self.image_width, self.image_height,
            self.patches_x, self.patches_y, self.head_dim,
        )
        ref_prope_fns = _build_prope_fns(
            ref_viewmats, ref_Ks,
            self.image_width, self.image_height,
            self.patches_x, self.patches_y, self.head_dim,
        )

        if HAS_FLEX_ATTN:
            ws = self.self_attn_receptive_field
            if self.self_layers[0].attn.is_pointwise or ws is None:
                self_attn_mask = None
            else:
                if not hasattr(self, "_flex_mask") or self._flex_mask is None or getattr(self, "_flex_mask_device", None) != x.device:
                    spatial_mask = self._build_block_mask(self.patches_x, self.patches_y, ws).to(x.device)
                    total = num_reg + P
                    bool_mask = torch.zeros(total, total, dtype=torch.bool, device=x.device)
                    bool_mask[:num_reg, :] = True
                    bool_mask[:, :num_reg] = True
                    bool_mask[num_reg:, num_reg:] = spatial_mask

                    def mask_mod(b, h, q, kv):
                        return bool_mask[q, kv]

                    self._flex_mask = create_block_mask(mask_mod, 1, 1, total, total, device=x.device)
                    self._flex_mask_device = x.device
                self_attn_mask = self._flex_mask
        else:
            self_attn_mask = self._build_register_mask(num_reg, P, x.device)

        intermediate_features = []
        for cross_layer, self_layer in zip(self.cross_layers, self.self_layers):
            apply_q, _, apply_o = target_prope_fns
            _, apply_kv, _ = ref_prope_fns

            # 1. Cross-attend to reference context (geometry-aware)
            x = cross_layer(
                x,
                context, cond,
                num_register=num_reg,
                apply_q=apply_q, apply_kv=apply_kv, apply_o=apply_o,
                mask=mask,
            )

            # 2. Self-attend within spatial neighbourhood
            x = self_layer(x, mask=self_attn_mask)
            intermediate_features.append(x[:, num_reg:].clone())

        x = self.norm(x)

        if self.register_tokens is not None:
            x = x[:, num_reg:].clone()

        return x, intermediate_features


class PatchDecoderPlucker(nn.Module):
    """Patch decoder querying via 3D Plücker ray embeddings and 2D RoPE.

    Per-layer architecture:
        1. _DecoderBlock: Cross-attention to reference context with 2D RoPE.
        2. _EncoderBlock: Self-attention with optional spatial k-NN / window mask.

    Query tokens are initialized from the target view Plücker rays via an MLP.
    Reference view geometry is injected into the context tokens once before decoding
    via zero-initialized FiLM modulation conditioned on reference Plücker rays.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_kv_heads: int,
        patches_x: int,
        patches_y: int,
        image_width: int,
        image_height: int,
        num_layers: int = 8,
        num_register_tokens: int = 1,
        dropout: float = 0.0,
        self_attn_receptive_field: Optional[int] = 1,
    ):
        super().__init__()
        self.patches_x = patches_x
        self.patches_y = patches_y
        self.image_width = image_width
        self.image_height = image_height
        self.num_register_tokens = num_register_tokens
        self.num_layers = num_layers
        self.head_dim = embed_dim // num_heads

        # Initial query tokens are a function of the Plücker rays
        self.query_proj = nn.Sequential(
            nn.Linear(6, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.plucker_proj = self.query_proj

        # FiLM modulation of context from reference-view Plücker rays.
        # Zero-initialized final layer starts as identity transform (1.0 + 0) * context + 0.
        self.ray_film = nn.Sequential(
            nn.Linear(6, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, 2 * embed_dim),
        )
        nn.init.zeros_(self.ray_film[-1].weight)
        nn.init.zeros_(self.ray_film[-1].bias)

        self.register_tokens = (
            nn.Parameter(torch.randn(1, num_register_tokens, embed_dim) * 0.02)
            if num_register_tokens > 0 else None
        )

        self.cond_mlp = nn.Sequential(
            nn.Linear(16 + 9, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

        self.cross_layers = nn.ModuleList([
            _DecoderBlock(embed_dim, num_heads, num_kv_heads, cond_dim=embed_dim, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.self_layers = nn.ModuleList([
            _EncoderBlock(
                embed_dim, num_heads, num_kv_heads, dropout=dropout,
                is_pointwise=(self_attn_receptive_field == 1),
            )
            for _ in range(num_layers)
        ])

        self.injection_gates = nn.ParameterList([
            nn.Parameter(torch.full((1, 1, embed_dim), 0.01))
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.self_attn_receptive_field = self_attn_receptive_field

        if HAS_FLEX_ATTN:
            self.self_attn_mask = None
        else:
            self.register_buffer(
                "self_attn_mask",
                PatchDecoderPrope._build_block_mask(patches_x, patches_y, self_attn_receptive_field),
                persistent=False,
            )

    _build_knn_mask = staticmethod(PatchDecoderPrope._build_knn_mask)
    _build_block_mask = staticmethod(PatchDecoderPrope._build_block_mask)
    _build_register_mask = staticmethod(PatchDecoderPrope._build_register_mask)

    def _compute_plucker_rays_from_pose(self, viewmats: torch.Tensor, Ks: torch.Tensor) -> torch.Tensor:
        r"""Compute Plücker ray coordinates :math:`(m, d) \in \mathbb{R}^6` for patch centers.

        For a camera with camera-to-world rotation :math:`R \in \mathrm{SO}(3)` and translation
        :math:`t \in \mathbb{R}^3`, and intrinsic matrix :math:`K`:
        1. Ray direction in camera coordinates:
           .. math::
               d_{\text{cam}} = K^{-1} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}
        2. Normalized ray direction in world coordinates:
           .. math::
               d = \frac{R d_{\text{cam}}}{\|R d_{\text{cam}}\|_2}
        3. Ray origin :math:`o = t`.
        4. Plücker moment :math:`m = o \times d`.
        5. Plücker ray representation: :math:`r = [m, d] \in \mathbb{R}^6`.

        Supports leading shapes (B, 4, 4) / (B, 3, 3) or (B, V, 4, 4) / (B, V, 3, 3).

        Args:
            viewmats: Camera-to-world matrices of shape (B, 4, 4) or (B, V, 4, 4).
            Ks: Camera intrinsic matrices of shape (B, 3, 3) or (B, V, 3, 3).

        Returns:
            Plücker ray coordinates of shape (B, P, 6) or (B, V*P, 6).
        """
        if viewmats.ndim == 4 and viewmats.shape[1] > 1:
            B, V = viewmats.shape[0], viewmats.shape[1]
            rays_per_view = [
                self._compute_plucker_rays_from_pose(viewmats[:, v], Ks[:, v])
                for v in range(V)
            ]
            return torch.cat(rays_per_view, dim=1)  # (B, V*P, 6)

        if viewmats.ndim == 4:
            viewmats = viewmats.squeeze(1)
        if Ks.ndim == 4:
            Ks = Ks.squeeze(1)

        device = viewmats.device
        dtype = viewmats.dtype

        ys = torch.linspace(0.5, self.image_height - 0.5, self.patches_y, device=device, dtype=torch.float32)
        xs = torch.linspace(0.5, self.image_width - 0.5, self.patches_x, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        grid_x = grid_x.reshape(-1)
        grid_y = grid_y.reshape(-1)

        fx = Ks[:, 0, 0].clamp(min=1e-5).float()
        fy = Ks[:, 1, 1].clamp(min=1e-5).float()
        cx = Ks[:, 0, 2].float()
        cy = Ks[:, 1, 2].float()

        x_cam = (grid_x.unsqueeze(0) - cx.unsqueeze(-1)) / fx.unsqueeze(-1)
        y_cam = (grid_y.unsqueeze(0) - cy.unsqueeze(-1)) / fy.unsqueeze(-1)
        z_cam = torch.ones_like(x_cam)
        dirs_cam = torch.stack([x_cam, y_cam, z_cam], dim=-1)

        R = viewmats[:, :3, :3].float()
        t = viewmats[:, :3, 3].float()

        dirs_world = torch.einsum("bij,bpj->bpi", R, dirs_cam)
        dirs_world = F.normalize(dirs_world, p=2, dim=-1)

        origins = t.unsqueeze(1).expand(-1, self.patches_x * self.patches_y, -1)
        moments = torch.linalg.cross(origins, dirs_world)

        rays = torch.cat([moments, dirs_world], dim=-1).to(dtype)
        return rays

    def forward(
        self,
        context: torch.Tensor,
        target_viewmats: torch.Tensor,
        target_Ks: torch.Tensor,
        ref_viewmats: torch.Tensor,
        ref_Ks: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Decode target novel view patch features using Plücker ray conditioning.

        Args:
            context: Reference multiview context tokens of shape (B, S_ctx, embed_dim).
            target_viewmats: Target camera extrinsics of shape (B, 4, 4) or (B, 1, 4, 4).
            target_Ks: Target camera intrinsics of shape (B, 3, 3) or (B, 1, 3, 3).
            ref_viewmats: Reference camera extrinsics of shape (B, num_refs, 4, 4).
            ref_Ks: Reference camera intrinsics of shape (B, num_refs, 3, 3).
            mask: Optional attention mask.

        Returns:
            Tuple of (decoded_tokens, list_of_layer_intermediate_tokens).
        """
        B, P = context.shape[0], self.patches_x * self.patches_y

        target_rays = self._compute_plucker_rays_from_pose(target_viewmats, target_Ks)
        assert target_rays.shape[1] == P and target_rays.shape[2] == 6, (
            f"Expected target rays shape (B, {P}, 6), got {target_rays.shape}"
        )

        cond = self.cond_mlp(torch.cat([target_viewmats.reshape(B, -1), target_Ks.reshape(B, -1)], dim=-1))

        # Initialize queries from Plücker rays
        x0 = self.query_proj(target_rays)
        x = x0

        # Inject reference-view geometry into context via FiLM
        ref_rays = self._compute_plucker_rays_from_pose(ref_viewmats, ref_Ks)
        assert ref_rays.shape[1] == context.shape[1], (
            f"ref_rays seq len {ref_rays.shape[1]} does not match context seq len {context.shape[1]}."
        )
        scale, shift = self.ray_film(ref_rays).chunk(2, dim=-1)
        context = context * (1.0 + scale) + shift

        num_reg = 0
        if self.register_tokens is not None:
            regs = self.register_tokens.expand(B, -1, -1)
            x = torch.cat([regs, x], dim=1)
            num_reg = self.num_register_tokens

        rope2d_fns = _build_rope2d_fns(
            self.patches_x, self.patches_y,
            self.head_dim,
            device=x.device,
        )
        apply_q, apply_kv, apply_o = rope2d_fns

        if HAS_FLEX_ATTN:
            ws = self.self_attn_receptive_field
            if self.self_layers[0].attn.is_pointwise or ws is None:
                self_attn_mask = None
            else:
                if not hasattr(self, "_flex_mask") or self._flex_mask is None or getattr(self, "_flex_mask_device", None) != x.device:
                    spatial_mask = self._build_block_mask(self.patches_x, self.patches_y, ws).to(x.device)
                    total = num_reg + P
                    bool_mask = torch.zeros(total, total, dtype=torch.bool, device=x.device)
                    bool_mask[:num_reg, :] = True
                    bool_mask[:, :num_reg] = True
                    bool_mask[num_reg:, num_reg:] = spatial_mask

                    def mask_mod(b, h, q, kv):
                        return bool_mask[q, kv]

                    self._flex_mask = create_block_mask(mask_mod, 1, 1, total, total, device=x.device)
                    self._flex_mask_device = x.device
                self_attn_mask = self._flex_mask
        else:
            self_attn_mask = self._build_register_mask(num_reg, P, x.device)

        intermediate_features = []
        for cross_layer, self_layer in zip(self.cross_layers, self.self_layers):
            x = cross_layer(
                x,
                context, cond,
                num_register=num_reg,
                apply_q=apply_q, apply_kv=apply_kv, apply_o=apply_o,
                mask=mask,
            )

            x = self_layer(x, mask=self_attn_mask)
            intermediate_features.append(x[:, num_reg:].clone())

        x = self.norm(x)

        if self.register_tokens is not None:
            x = x[:, num_reg:].clone()

        return x, intermediate_features
