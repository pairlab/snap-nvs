"""SNAP: Spatial Network for Geometric Representation Learning.

From the paper:
"Less decoder is more encoder: geometric representation from novel view synthesis"

This module defines:
    - SNAPEncoder: The core multi-view geometric representation encoder.
    - SNAPDecoder: Lightweight geometric novel-view decoder (PRoPE or Plücker ray conditioning).
    - SNAPModel: Full end-to-end architecture (encoder + decoder + featurizer).
    - Factory and checkpoint loading utilities.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from snap.transformer import MultiviewTransformer, PatchDecoderPrope, PatchDecoderPlucker
from snap.featurizers import (
    BaseFeaturizer,
    TimmDinoFeaturizer,
    SigLIP2Featurizer,
    TimmMAEFeaturizer,
    TimmSamViTFeaturizer,
    TimmConvNeXtFeaturizer,
    ResNetFeaturizer,
)
from snap.utilities import invert_se3, lift_K, invert_K, normalize_Ks


# ==============================================================================
# Checkpoint Introspection
# ==============================================================================

def infer_config_from_ckpt(ckpt_path: str, num_heads: int = 16, verbose: bool = False) -> Dict[str, Any]:
    """Read shape-sensitive hyperparameters from a SNAP or MultiviewNVS checkpoint.

    Inferred keys:
        embed_dim           : from input_proj.weight (out_features)
        feat_dim            : from input_proj.weight (in_features)
        encoder_num_layers  : block count in encoder.layers
        num_kv_heads        : from encoder attention projection shapes
        encoder_num_registers : register tokens count in encoder (0 if absent)

    Args:
        ckpt_path: Path to checkpoint file (.pt or .ckpt).
        num_heads: Number of attention heads (default 16).
        verbose: If True, prints inferred configuration.

    Returns:
        Dictionary of inferred architecture hyperparameters.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = ckpt.get("state_dict", ckpt)

    # Invert projection dimension
    if "input_proj.weight" in state:
        embed_dim = state["input_proj.weight"].shape[0]
        feat_dim = state["input_proj.weight"].shape[1]
    else:
        # Fallback defaults
        embed_dim = 1024
        feat_dim = 768

    # Count encoder layers
    encoder_layers = {
        int(k.split(".")[2])
        for k in state
        if k.startswith("encoder.layers.") and k.split(".")[2].isdigit()
    }
    encoder_num_layers = len(encoder_layers) if encoder_layers else 16

    head_dim = embed_dim // num_heads
    k_proj_key = "encoder.layers.0.attn.k_proj.weight"
    if k_proj_key in state:
        num_kv_heads = state[k_proj_key].shape[0] // head_dim
    else:
        num_kv_heads = max(1, num_heads // 2)

    encoder_num_registers = (
        state["encoder.register_tokens"].shape[1]
        if "encoder.register_tokens" in state else 0
    )

    cfg = {
        "embed_dim": embed_dim,
        "feat_dim": feat_dim,
        "encoder_num_layers": encoder_num_layers,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "encoder_num_registers": encoder_num_registers,
    }

    if verbose:
        print("[SNAP / infer_config_from_ckpt]")
        for k, v in cfg.items():
            print(f"  {k:<24s} = {v}")
    return cfg


# ==============================================================================
# SNAPEncoder
# ==============================================================================

class SNAPEncoder(nn.Module):
    """SNAP Geometric Representation Encoder.

    Encodes multi-view RGB images with camera geometry (extrinsics and intrinsics)
    into high-capacity 3D-aware latent representations.

    Architecture:
        1. Frozen 2D Vision Backbone (e.g. DINOv2, SigLIP2) extracting 2D patch features.
        2. Linear input projection to latent embedding dimension.
        3. Multiview Transformer with cross-view geometric attention and 2D/3D RoPE.

    Forward:
        rgb      : (B, K, C, H, W)  Images in [0, 255] (uint8) or [0, 1] (float32).
        viewmats : (B, K, 4, 4)     Camera-to-world (c2w) SE(3) transformation matrices.
        Ks       : (B, K, 3, 3)     Pinhole camera intrinsic matrices in pixel units.
        return_per_view : bool      If True, returns (B, K, P, d). Else (B, K*P, d).
    """

    def __init__(
        self,
        featurizer: nn.Module,
        input_proj: nn.Module,
        encoder: MultiviewTransformer,
        embed_dim: int = 1024,
        patch_size: int = 16,
    ):
        super().__init__()
        self.featurizer = featurizer
        self.input_proj = input_proj
        self.encoder = encoder
        self.embed_dim = embed_dim
        self.d = embed_dim
        self.patch_size = patch_size
        self.P = encoder.patches_x * encoder.patches_y

    @staticmethod
    def _fix_K(Ks: torch.Tensor) -> torch.Tensor:
        """Replace all-zero padded camera intrinsics with identity to avoid division by zero."""
        zero_mask = (Ks[..., 0, 0] == 0) & (Ks[..., 1, 1] == 0)
        if zero_mask.any():
            eye = torch.eye(3, dtype=Ks.dtype, device=Ks.device)
            Ks = Ks.clone()
            Ks[zero_mask] = eye
        return Ks

    def to_per_view(self, patch_tokens: torch.Tensor, num_views: int) -> torch.Tensor:
        """Reshape flattened multi-view tokens (B, K*P, d) -> (B, K, P, d)."""
        B, KP, d = patch_tokens.shape
        P = KP // num_views
        return patch_tokens.view(B, num_views, P, d)

    def forward(
        self,
        rgb: torch.Tensor,
        viewmats: torch.Tensor,
        Ks: torch.Tensor,
        return_per_view: bool = False,
    ) -> torch.Tensor:
        """Extract multi-view spatial representations.

        Args:
            rgb: Tensor of shape (B, K, C, H, W).
            viewmats: Camera-to-world poses of shape (B, K, 4, 4).
            Ks: Camera intrinsic matrices of shape (B, K, 3, 3).
            return_per_view: If True, returns (B, K, P, d); otherwise (B, K*P, d).

        Returns:
            Latent representation tensor.
        """
        B, K, C, H, W = rgb.shape
        Ks = self._fix_K(Ks)

        # 1. 2D Feature extraction across all views
        with torch.no_grad():
            rgb_flat = rgb.view(B * K, C, H, W)
            features = self.featurizer(rgb_flat)  # (B*K, P, feat_dim)

        # 2. Project to latent embedding space
        tokens = self.input_proj(features)  # (B*K, P, embed_dim)
        tokens = tokens.view(B, K, self.P, self.embed_dim)

        # 3. Multiview Transformer geometric encoding
        context = self.encoder(tokens, viewmats, Ks)  # (B, K*P, embed_dim)

        if return_per_view:
            return self.to_per_view(context, K)
        return context


# ==============================================================================
# SNAPDecoder
# ==============================================================================

class SNAPDecoder(nn.Module):
    """SNAP Geometric Novel View Decoder.

    Implements the core paper insight: "Less decoder is more encoder".
    A lightweight decoder querying reference view representations to synthesize
    novel target view features.

    Supported modes:
        - "prope"   : Perspective Rotary Position Embedding cross-attention (default).
        - "plucker" : Plücker ray embedding cross-attention with 2D RoPE.
    """

    def __init__(
        self,
        embed_dim: int = 1024,
        num_heads: int = 16,
        num_kv_heads: int = 8,
        patches_x: int = 16,
        patches_y: int = 16,
        image_width: int = 256,
        image_height: int = 256,
        num_layers: int = 8,
        decoder_type: str = "prope",
        self_attn_receptive_field: Optional[int] = 1,
        num_register_tokens: int = 0,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.decoder_type = decoder_type
        if decoder_type == "prope":
            self.decoder = PatchDecoderPrope(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                patches_x=patches_x,
                patches_y=patches_y,
                image_width=image_width,
                image_height=image_height,
                num_layers=num_layers,
                num_register_tokens=num_register_tokens,
                dropout=dropout,
                self_attn_receptive_field=self_attn_receptive_field,
            )
        elif decoder_type == "plucker":
            self.decoder = PatchDecoderPlucker(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                patches_x=patches_x,
                patches_y=patches_y,
                image_width=image_width,
                image_height=image_height,
                num_layers=num_layers,
                num_register_tokens=num_register_tokens,
                dropout=dropout,
                self_attn_receptive_field=self_attn_receptive_field,
            )
        else:
            raise ValueError(f"Unknown decoder_type: {decoder_type}. Choose 'prope' or 'plucker'.")

    def forward(
        self,
        context: torch.Tensor,
        ref_viewmats: torch.Tensor,
        ref_Ks: torch.Tensor,
        target_viewmat: torch.Tensor,
        target_K: torch.Tensor,
    ) -> torch.Tensor:
        """Decode target view features conditioned on multiview reference context."""
        return self.decoder(context, ref_viewmats, ref_Ks, target_viewmat, target_K)


# ==============================================================================
# SNAPModel (End-to-End Architecture)
# ==============================================================================

class SNAPModel(nn.Module):
    """Full SNAP Novel View Synthesis & Representation Model.

    Combines:
        - Featurizer (frozen vision backbone)
        - SNAPEncoder (Multiview Transformer)
        - SNAPDecoder (Geometric novel view decoder)
        - Out-projection back to featurizer space
    """

    def __init__(
        self,
        image_size: int = 256,
        patch_size: int = 16,
        embed_dim: int = 1024,
        num_heads: int = 16,
        num_kv_heads: int = 8,
        encoder_num_layers: int = 16,
        decoder_num_layers: int = 8,
        decoder_type: str = "prope",
        encoder_rope_mode: str = "rope2d",
        encoder_num_registers: int = 8,
        decoder_num_registers: int = 0,
        spatial_receptive_field: Optional[int] = 1,
        featurizer_type: str = "dino",
        dropout: float = 0.05,
    ):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.patches_x = image_size // patch_size
        self.patches_y = image_size // patch_size
        self.P = self.patches_x * self.patches_y

        # 1. Vision Backbone Featurizer
        if featurizer_type == "dino":
            self.featurizer = TimmDinoFeaturizer(freeze=True)
            self.feat_dim = 768
        elif featurizer_type == "siglip2":
            self.featurizer = SigLIP2Featurizer(freeze=True)
            self.feat_dim = 768
        elif featurizer_type == "mae":
            self.featurizer = TimmMAEFeaturizer(freeze=True)
            self.feat_dim = 768
        elif featurizer_type == "sam":
            self.featurizer = TimmSamViTFeaturizer(freeze=True)
            self.feat_dim = 768
        elif featurizer_type == "convnext":
            self.featurizer = TimmConvNeXtFeaturizer(freeze=True)
            self.feat_dim = 512
        elif featurizer_type == "resnet":
            self.featurizer = ResNetFeaturizer(freeze=True)
            self.feat_dim = 1024
        else:
            raise ValueError(f"Unknown featurizer_type: {featurizer_type}")

        # 2. Linear projections
        self.input_proj = nn.Linear(self.feat_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, self.feat_dim)

        # 3. Multiview Transformer Encoder
        encoder_module = MultiviewTransformer(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            patches_x=self.patches_x,
            patches_y=self.patches_y,
            image_width=image_size,
            image_height=image_size,
            num_layers=encoder_num_layers,
            rope_mode=encoder_rope_mode,
            num_register_tokens=encoder_num_registers,
            dropout=dropout,
        )

        # Wrap into SNAPEncoder
        self.snap_encoder = SNAPEncoder(
            featurizer=self.featurizer,
            input_proj=self.input_proj,
            encoder=encoder_module,
            embed_dim=embed_dim,
            patch_size=patch_size,
        )

        # 4. SNAPDecoder
        self.snap_decoder = SNAPDecoder(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            patches_x=self.patches_x,
            patches_y=self.patches_y,
            image_width=image_size,
            image_height=image_size,
            num_layers=decoder_num_layers,
            decoder_type=decoder_type,
            self_attn_receptive_field=spatial_receptive_field,
            num_register_tokens=decoder_num_registers,
            dropout=dropout,
        )

    def encode(
        self,
        rgb: torch.Tensor,
        viewmats: torch.Tensor,
        Ks: torch.Tensor,
        return_per_view: bool = False,
    ) -> torch.Tensor:
        """Run only the SNAPEncoder to extract geometric representations."""
        return self.snap_encoder(rgb, viewmats, Ks, return_per_view=return_per_view)

    def forward(
        self,
        ref_rgb: torch.Tensor,
        ref_viewmats: torch.Tensor,
        ref_Ks: torch.Tensor,
        target_viewmat: torch.Tensor,
        target_K: torch.Tensor,
    ) -> torch.Tensor:
        """Novel view feature synthesis forward pass.

        Args:
            ref_rgb: (B, K_ref, C, H, W) reference views.
            ref_viewmats: (B, K_ref, 4, 4) reference camera-to-world poses.
            ref_Ks: (B, K_ref, 3, 3) reference intrinsics.
            target_viewmat: (B, 4, 4) or (B, 1, 4, 4) target camera-to-world pose.
            target_K: (B, 3, 3) or (B, 1, 3, 3) target intrinsics.

        Returns:
            Synthesized target features (B, P_target, feat_dim).
        """
        if target_viewmat.ndim == 3:
            target_viewmat = target_viewmat.unsqueeze(1)
        if target_K.ndim == 3:
            target_K = target_K.unsqueeze(1)

        # 1. Encode reference views into 3D geometric representation
        context = self.snap_encoder(ref_rgb, ref_viewmats, ref_Ks, return_per_view=False)

        # 2. Decode novel target view conditioned on context
        decoded_tokens = self.snap_decoder(
            context, ref_viewmats, ref_Ks, target_viewmat, target_K
        )  # (B, P, embed_dim)

        # 3. Project to target feature space
        predicted_features = self.out_proj(decoded_tokens)
        return predicted_features


# ==============================================================================
# Model Builders
# ==============================================================================

def build_snap_encoder(
    ckpt_path: Optional[str] = None,
    image_size: int = 256,
    rope_mode: str = "rope2d",
    num_heads: int = 16,
    num_layers: Optional[int] = None,
    embed_dim: Optional[int] = None,
    featurizer_type: str = "dino",
    device: Union[str, torch.device] = "cpu",
    verbose: bool = False,
) -> SNAPEncoder:
    """Build a SNAPEncoder instance, optionally loading pretrained weights.

    Args:
        ckpt_path: Path to checkpoint. If None, initializes randomly.
        image_size: Input image resolution (default 256).
        rope_mode: "rope2d" or "prope".
        num_heads: Number of attention heads (default 16).
        num_layers: Number of transformer layers (inferred if ckpt_path given).
        embed_dim: Embedding dimension (inferred if ckpt_path given).
        featurizer_type: Backbone featurizer ("dino", "siglip2", etc.).
        device: Device to place the model on.
        verbose: Verbosity flag.

    Returns:
        Configured SNAPEncoder in eval mode.
    """
    if ckpt_path is not None:
        cfg = infer_config_from_ckpt(ckpt_path, num_heads=num_heads, verbose=verbose)
        embed_dim = cfg["embed_dim"]
        feat_dim = cfg["feat_dim"]
        num_layers = cfg["encoder_num_layers"]
        num_kv_heads = cfg["num_kv_heads"]
        num_register_tokens = cfg["encoder_num_registers"]
    else:
        embed_dim = embed_dim or 1024
        num_layers = num_layers or 16
        num_kv_heads = max(1, num_heads // 2)
        num_register_tokens = 8

    factories = {
        "dino": TimmDinoFeaturizer,
        "siglip2": SigLIP2Featurizer,
        "resnet": ResNetFeaturizer,
        "mae": TimmMAEFeaturizer,
        "sam": TimmSamViTFeaturizer,
        "convnext": TimmConvNeXtFeaturizer,
    }
    if featurizer_type not in factories:
        raise ValueError(f"Unknown featurizer {featurizer_type!r}; choose from {tuple(factories)}")
    featurizer = factories[featurizer_type](freeze=True)
    if ckpt_path is None:
        feat_dim = featurizer.embed_dim
    elif feat_dim != featurizer.embed_dim:
        raise ValueError(
            f"Checkpoint feature width {feat_dim} does not match {featurizer_type} "
            f"backbone width {featurizer.embed_dim}; select the training featurizer"
        )

    input_proj = nn.Linear(feat_dim, embed_dim)

    patch_size = 16
    patches_x = image_size // patch_size
    patches_y = image_size // patch_size

    encoder = MultiviewTransformer(
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        patches_x=patches_x,
        patches_y=patches_y,
        image_width=image_size,
        image_height=image_size,
        num_layers=num_layers,
        rope_mode=rope_mode,
        num_register_tokens=num_register_tokens,
        dropout=0.0,
    )

    model = SNAPEncoder(
        featurizer=featurizer,
        input_proj=input_proj,
        encoder=encoder,
        embed_dim=embed_dim,
        patch_size=patch_size,
    )

    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state = ckpt.get("state_dict", ckpt)
        # Decoder weights are not needed for encoder-only inference.
        encoder_state = {
            k: v for k, v in state.items()
            if k.startswith(("featurizer.", "encoder.", "input_proj."))
        }
        model.load_state_dict(encoder_state, strict=True)
        if verbose:
            print(f"Loaded complete encoder checkpoint from {ckpt_path}")

    model = model.to(device)
    model.eval()
    return model


def build_snap_model(
    image_size: int = 256,
    embed_dim: int = 1024,
    encoder_num_layers: int = 16,
    decoder_num_layers: int = 8,
    decoder_type: str = "prope",
    device: Union[str, torch.device] = "cpu",
) -> SNAPModel:
    """Build complete SNAP model for novel view synthesis."""
    model = SNAPModel(
        image_size=image_size,
        embed_dim=embed_dim,
        encoder_num_layers=encoder_num_layers,
        decoder_num_layers=decoder_num_layers,
        decoder_type=decoder_type,
    )
    return model.to(device)
