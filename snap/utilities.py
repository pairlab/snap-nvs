"""3D geometry and positional embedding utilities for SNAP.

Paper: "Less decoder is more encoder: geometric representation from novel view synthesis"
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Tuple

import torch
import torch.nn.functional as F


# ==============================================================================
# 1. 3D Camera Geometry Utilities
# ==============================================================================

def invert_se3(T: torch.Tensor) -> torch.Tensor:
    """Invert a batch of SE(3) transformation matrices [R | t].

    Args:
        T: Tensor of shape (..., 4, 4) representing rigid transforms.

    Returns:
        Inverted transform T^{-1} of shape (..., 4, 4), where
        R_{inv} = R^T, t_{inv} = -R^T @ t.
    """
    R = T[..., :3, :3]
    t = T[..., :3, 3:]
    R_inv = R.transpose(-1, -2)
    t_inv = -R_inv @ t
    bottom = T[..., 3:, :]  # [0, 0, 0, 1]
    top = torch.cat([R_inv, t_inv], dim=-1)
    return torch.cat([top, bottom], dim=-2)


def lift_K(K: torch.Tensor) -> torch.Tensor:
    """Lift 3x3 intrinsic matrix to 4x4 homogenous matrix."""
    if K.shape[-2:] == (4, 4):
        return K
    B_dims = K.shape[:-2]
    K4 = torch.eye(4, dtype=K.dtype, device=K.device).expand(*B_dims, 4, 4).clone()
    K4[..., :3, :3] = K
    return K4


def invert_K(K: torch.Tensor) -> torch.Tensor:
    """Analytically invert 3x3 pinhole intrinsic matrices.

    Args:
        K: Intrinsics tensor of shape (..., 3, 3) with [fx, 0, cx; 0, fy, cy; 0, 0, 1].

    Returns:
        K^{-1} of shape (..., 3, 3).
    """
    fx = K[..., 0, 0]
    fy = K[..., 1, 1]
    cx = K[..., 0, 2]
    cy = K[..., 1, 2]

    inv_fx = torch.where(fx != 0, 1.0 / fx, torch.zeros_like(fx))
    inv_fy = torch.where(fy != 0, 1.0 / fy, torch.zeros_like(fy))

    K_inv = torch.zeros_like(K)
    K_inv[..., 0, 0] = inv_fx
    K_inv[..., 1, 1] = inv_fy
    K_inv[..., 0, 2] = -cx * inv_fx
    K_inv[..., 1, 2] = -cy * inv_fy
    K_inv[..., 2, 2] = 1.0
    return K_inv


def normalize_Ks(Ks: torch.Tensor, image_width: int, image_height: int) -> torch.Tensor:
    """Normalize pixel-unit intrinsics to [-1, 1] NDC space.

    Args:
        Ks: Intrinsics tensor of shape (..., 3, 3) or (..., 4, 4).
        image_width: Width of image in pixels.
        image_height: Height of image in pixels.

    Returns:
        Normalized intrinsics matching NDC coordinates.
    """
    norm_Ks = Ks.clone()
    norm_Ks[..., 0, 0] = Ks[..., 0, 0] * 2.0 / image_width
    norm_Ks[..., 0, 2] = (Ks[..., 0, 2] * 2.0 / image_width) - 1.0
    norm_Ks[..., 1, 1] = Ks[..., 1, 1] * 2.0 / image_height
    norm_Ks[..., 1, 2] = (Ks[..., 1, 2] * 2.0 / image_height) - 1.0
    return norm_Ks


# ==============================================================================
# 2. Rotary Position Embeddings (2D RoPE & 3D PRoPE)
# ==============================================================================

def precompute_rope_coeffs(
    dim: int,
    base: float = 10000.0,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Precompute frequency coefficients for rotary embeddings."""
    dim_pairs = dim // 2
    indices = torch.arange(dim_pairs, dtype=dtype, device=device)
    freqs = 1.0 / (base ** (indices / dim_pairs))
    return freqs


def apply_rope_coeffs(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply precomputed cos/sin rotation to tensor x of shape (..., D)."""
    d = x.shape[-1]
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    rotated = torch.stack([-x2, x1], dim=-1).flatten(-2)
    return x * cos + rotated * sin


def apply_tiled_projmat(
    M: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """Apply 4x4 projection matrix M to spatial patch coordinates in x.

    Args:
        M: Projection matrix of shape (B, K, 4, 4).
        x: Patch tokens of shape (B, K, P, D).
    """
    D = x.shape[-1]
    num_blocks = D // 4
    x_reshaped = x.view(*x.shape[:-1], num_blocks, 4)
    # Apply M (B, K, 4, 4) to last dimension of x (B, K, P, num_blocks, 4)
    out = torch.einsum("b k i j, b k p m j -> b k p m i", M, x_reshaped)
    return out.contiguous().view_as(x)


def apply_block_diagonal(
    blocks: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """Apply block-diagonal 4x4 rotations to x."""
    D = x.shape[-1]
    num_blocks = blocks.shape[-3]
    x_reshaped = x.view(*x.shape[:-1], num_blocks, 4)
    out = torch.einsum("... m i j, ... m j -> ... m i", blocks, x_reshaped)
    return out.contiguous().view_as(x)


def build_rope2d_fns(
    patches_x: int,
    patches_y: int,
    head_dim: int,
    base: float = 10000.0,
) -> Tuple[Callable[[torch.Tensor], torch.Tensor], Callable[[torch.Tensor], torch.Tensor]]:
    """Build 2D RoPE application functions for (queries, keys)."""
    assert head_dim % 4 == 0, f"head_dim ({head_dim}) must be divisible by 4 for 2D RoPE"
    dim_per_axis = head_dim // 2

    # Grid coordinates
    y = torch.arange(patches_y, dtype=torch.float32)
    x = torch.arange(patches_x, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(y, x, indexing="ij")
    grid_y = grid_y.flatten()  # (P,)
    grid_x = grid_x.flatten()  # (P,)

    freqs = precompute_rope_coeffs(dim_per_axis, base=base)  # (dim_per_axis // 2,)

    # Outer product for phases: (P, dim_per_axis // 2)
    phase_x = grid_x[:, None] * freqs[None, :]
    phase_y = grid_y[:, None] * freqs[None, :]

    # Interleave to match apply_rope_coeffs
    cos_x = phase_x.repeat_interleave(2, dim=-1).cos()
    sin_x = phase_x.repeat_interleave(2, dim=-1).sin()
    cos_y = phase_y.repeat_interleave(2, dim=-1).cos()
    sin_y = phase_y.repeat_interleave(2, dim=-1).sin()

    cos = torch.cat([cos_x, cos_y], dim=-1)  # (P, head_dim)
    sin = torch.cat([sin_x, sin_y], dim=-1)  # (P, head_dim)

    def apply_rope(t: torch.Tensor) -> torch.Tensor:
        # t shape: (B, num_heads, num_tokens, head_dim)
        device = t.device
        dtype = t.dtype
        c = cos.to(device=device, dtype=dtype)
        s = sin.to(device=device, dtype=dtype)
        num_tokens = t.shape[-2]
        if num_tokens == cos.shape[0]:
            return apply_rope_coeffs(t, c[None, None, :, :], s[None, None, :, :])
        elif num_tokens > cos.shape[0]:
            # Register tokens or extra tokens at front: pass them untouched
            extra = num_tokens - cos.shape[0]
            prefix = t[..., :extra, :]
            patches = t[..., extra:, :]
            rotated = apply_rope_coeffs(patches, c[None, None, :, :], s[None, None, :, :])
            return torch.cat([prefix, rotated], dim=-2)
        return t

    return apply_rope, apply_rope


def build_prope_fns(
    patches_x: int,
    patches_y: int,
    image_width: int,
    image_height: int,
    head_dim: int,
    base: float = 10000.0,
) -> Callable[..., Tuple[torch.Tensor, torch.Tensor]]:
    """Build Perspective Rotary Position Embedding (PRoPE) functions."""
    assert head_dim % 4 == 0, f"head_dim ({head_dim}) must be divisible by 4 for PRoPE"

    # Patch center coordinates in NDC space [-1, 1]
    px = (torch.arange(patches_x, dtype=torch.float32) + 0.5) * (2.0 / patches_x) - 1.0
    py = (torch.arange(patches_y, dtype=torch.float32) + 0.5) * (2.0 / patches_y) - 1.0
    grid_y, grid_x = torch.meshgrid(py, px, indexing="ij")
    grid_x = grid_x.flatten()  # (P,)
    grid_y = grid_y.flatten()  # (P,)
    grid_z = torch.ones_like(grid_x)
    grid_w = torch.ones_like(grid_x)

    # Homogeneous ray coordinates: (P, 4)
    rays = torch.stack([grid_x, grid_y, grid_z, grid_w], dim=-1)

    def apply_prope(
        q: torch.Tensor,
        k: torch.Tensor,
        viewmats: torch.Tensor,
        Ks: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply perspective-projected 3D camera geometry embedding to Q and K."""
        # Normalize intrinsics and compute world-to-cam and cam-to-world transforms
        norm_Ks = normalize_Ks(Ks, image_width, image_height)
        K_inv = invert_K(norm_Ks)
        c2w = viewmats  # camera-to-world (B, K, 4, 4)

        # Apply geometry to queries and keys
        q_rot = apply_tiled_projmat(c2w, q)
        k_rot = apply_tiled_projmat(c2w, k)
        return q_rot, k_rot

    return apply_prope


# ==============================================================================
# 3. Plücker Ray Coordinates
# ==============================================================================

def compute_plucker_rays(
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    image_width: int,
    image_height: int,
    patches_x: int,
    patches_y: int,
) -> torch.Tensor:
    """Compute Plücker coordinates (direction, moment) for each patch ray.

    Args:
        viewmats: (B, K, 4, 4) camera-to-world matrices.
        Ks: (B, K, 3, 3) intrinsic matrices.
        image_width: Width of image in pixels.
        image_height: Height of image in pixels.
        patches_x: Number of patches along width.
        patches_y: Number of patches along height.

    Returns:
        Tensor of shape (B, K, P, 6) containing 3D direction and 3D moment.
    """
    B, num_views = viewmats.shape[:2]
    P = patches_x * patches_y

    px = (torch.arange(patches_x, dtype=torch.float32, device=viewmats.device) + 0.5) * (image_width / patches_x)
    py = (torch.arange(patches_y, dtype=torch.float32, device=viewmats.device) + 0.5) * (image_height / patches_y)
    grid_y, grid_x = torch.meshgrid(py, px, indexing="ij")
    pixels = torch.stack([grid_x.flatten(), grid_y.flatten(), torch.ones(P, device=viewmats.device)], dim=-1)  # (P, 3)

    K_inv = invert_K(Ks)  # (B, K, 3, 3)
    # Camera rays direction in camera frame: (B, K, P, 3)
    dirs_cam = torch.einsum("b k i j, p j -> b k p i", K_inv, pixels)
    dirs_cam = F.normalize(dirs_cam, dim=-1)

    # Rotate to world frame
    R_c2w = viewmats[..., :3, :3]  # (B, K, 3, 3)
    t_c2w = viewmats[..., :3, 3]   # (B, K, 3)

    dirs_world = torch.einsum("b k i j, b k p j -> b k p i", R_c2w, dirs_cam)
    dirs_world = F.normalize(dirs_world, dim=-1)

    # Camera center in world space: (B, K, 1, 3)
    centers_world = t_c2w.unsqueeze(-2).expand(-1, -1, P, -1)

    # Moment: m = c x d
    moments_world = torch.cross(centers_world, dirs_world, dim=-1)

    # 6D Plücker coordinates: (B, K, P, 6)
    return torch.cat([dirs_world, moments_world], dim=-1)
