"""Standalone inference and feature extraction script for SNAPEncoder.

Paper: "Less decoder is more encoder: geometric representation from novel view synthesis"

Usage:
    # 1. Feature extraction on synthetic views (smoke test / demonstration):
    python -m snap.inference --synthetic --device cpu

    # 2. Extract features from a trained SNAP checkpoint:
    python -m snap.inference --ckpt /path/to/checkpoint.pt --input_path /path/to/views.pt --output_path ./features.pt
"""

from __future__ import annotations

import argparse

import torch

from snap.model import SNAPEncoder, build_snap_encoder
from snap.dataset.loaders import SyntheticMultiViewDataset


def extract_features(
    encoder: SNAPEncoder,
    rgb: torch.Tensor,
    viewmats: torch.Tensor,
    Ks: torch.Tensor,
    return_per_view: bool = True,
) -> torch.Tensor:
    """Extract spatial latent tokens from multiview inputs using SNAPEncoder.

    Args:
        encoder: Configured SNAPEncoder instance.
        rgb: Tensor of shape (B, K, C, H, W) in uint8 [0, 255] or float32 [0, 1].
        viewmats: Tensor of shape (B, K, 4, 4) containing camera-to-world (c2w) matrices.
        Ks: Tensor of shape (B, K, 3, 3) containing camera intrinsics.
        return_per_view: If True, returns tokens reshaped to (B, K, P, d).
                         If False, returns flattened multiview tokens (B, K*P, d).

    Returns:
        Latent spatial representations tensor.
    """
    encoder.eval()
    with torch.no_grad():
        return encoder(rgb, viewmats, Ks, return_per_view=return_per_view)


def load_input_tensors(
    input_path: str, image_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load a tensor-only batch containing images, c2w poses, and pixel intrinsics."""
    batch = torch.load(input_path, map_location="cpu", weights_only=True)
    if not isinstance(batch, dict):
        raise ValueError("Input must be a dictionary containing images, c2w, and k tensors.")
    for key in ("images", "c2w", "k"):
        if key not in batch or not isinstance(batch[key], torch.Tensor):
            raise ValueError(f"Input must contain a '{key}' tensor.")
    images, c2w, intrinsics = batch["images"], batch["c2w"], batch["k"]
    if images.ndim != 5 or images.shape[2:] != (3, image_size, image_size):
        raise ValueError(
            f"'images' must have shape (B, V, 3, {image_size}, {image_size}); "
            f"got {tuple(images.shape)}. Resize images and adjust intrinsics before saving."
        )
    batch_size, views = images.shape[:2]
    if batch_size < 1 or views < 1:
        raise ValueError("'images' must contain at least one batch item and one view.")
    if c2w.shape != (batch_size, views, 4, 4):
        raise ValueError("'c2w' must have shape (B, V, 4, 4), matching images.")
    if intrinsics.shape != (batch_size, views, 3, 3):
        raise ValueError("'k' must have shape (B, V, 3, 3), matching images.")
    if images.dtype != torch.uint8 and not images.is_floating_point():
        raise ValueError("'images' must be uint8 in [0, 255] or floating point in [0, 1].")
    if not c2w.is_floating_point() or not intrinsics.is_floating_point():
        raise ValueError("'c2w' and 'k' must be floating-point tensors.")
    if images.is_floating_point():
        images = images.float()
    return images.contiguous(), c2w.float(), intrinsics.float()


def build_toy_encoder(
    embed_dim: int = 256,
    num_heads: int = 8,
    num_layers: int = 4,
    image_size: int = 128,
    device: str = "cpu",
) -> SNAPEncoder:
    """Build a lightweight SNAPEncoder with random weights for testing without downloading backbones."""
    from snap.transformer import MultiviewTransformer
    import torch.nn as nn

    patch_size = 16
    patches_x = image_size // patch_size
    patches_y = image_size // patch_size
    feat_dim = 128

    class ToyFeaturizer(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, feat_dim, kernel_size=patch_size, stride=patch_size)

        def forward(self, x):
            # (B*K, C, H, W) -> (B*K, feat_dim, H', W') -> (B*K, P, feat_dim)
            if x.dtype == torch.uint8:
                x = x.float() / 255.0
            feat = self.conv(x)
            return feat.flatten(2).transpose(1, 2)

    featurizer = ToyFeaturizer()
    input_proj = nn.Linear(feat_dim, embed_dim)

    encoder = MultiviewTransformer(
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_kv_heads=num_heads // 2,
        patches_x=patches_x,
        patches_y=patches_y,
        image_width=image_size,
        image_height=image_size,
        num_layers=num_layers,
        rope_mode="rope2d",
        num_register_tokens=2,
        dropout=0.0,
    )

    enc = SNAPEncoder(
        featurizer=featurizer,
        input_proj=input_proj,
        encoder=encoder,
        embed_dim=embed_dim,
        patch_size=patch_size,
    )
    enc.to(device)
    enc.eval()
    return enc


def main():
    parser = argparse.ArgumentParser(
        description="SNAP Feature Extraction (Less decoder is more encoder)"
    )
    parser.add_argument("--ckpt", type=str, default=None, help="Path to SNAP checkpoint (.pt / .ckpt)")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true", help="Run self-contained smoke test on synthetic views")
    source.add_argument("--input_path", type=str, help="Tensor-only .pt file containing images, c2w, and k")
    parser.add_argument("--image_size", type=int, default=256, help="Image resolution (default: 256)")
    parser.add_argument("--rope_mode", type=str, default="rope2d", choices=["rope2d", "prope"])
    parser.add_argument("--num_heads", type=int, default=16, help="Number of attention heads")
    parser.add_argument(
        "--featurizer", default="dino",
        choices=["dino", "siglip2", "resnet", "mae", "sam", "convnext"],
        help="Backbone used when training the checkpoint",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_path", type=str, default=None, help="Output .pt path; required for tensor-input extraction")
    args = parser.parse_args()
    if not args.synthetic:
        if args.output_path is None:
            parser.error("--output_path is required with --input_path")
        if args.image_size <= 0 or args.image_size % 16 != 0:
            parser.error("--image_size must be a positive multiple of 16")
        rgb, viewmats, Ks = load_input_tensors(args.input_path, args.image_size)

    print("[SNAP Inference] Initializing...")

    if args.synthetic:
        print("[SNAP Inference] Running synthetic verification...")
        enc = build_toy_encoder(image_size=128, device=args.device)

        # Generate synthetic batch
        ds = SyntheticMultiViewDataset(num_samples=2, num_views=4, image_size=(128, 128))
        sample = ds[0]
        rgb = sample["rgb"].unsqueeze(0).to(args.device)      # (1, K, 3, H, W)
        viewmats = sample["pose"].unsqueeze(0).to(args.device) # (1, K, 4, 4)
        Ks = sample["K"].unsqueeze(0).to(args.device)          # (1, K, 3, 3)

        # Extract multi-view spatial representations
        tokens = extract_features(enc, rgb, viewmats, Ks, return_per_view=True)
        print(f"[SNAP Inference] Successfully extracted spatial tokens: shape {tokens.shape}")
        print(f"[SNAP Inference] Batch={tokens.shape[0]}, Views={tokens.shape[1]}, Patches={tokens.shape[2]}, EmbedDim={tokens.shape[3]}")

        # Test with identity poses
        id_viewmats = torch.eye(4, device=args.device).view(1, 1, 4, 4).expand_as(viewmats)
        id_tokens = extract_features(enc, rgb, id_viewmats, Ks, return_per_view=True)
        print(f"[SNAP Inference] Identity-pose extraction succeeded: shape {id_tokens.shape}")

        if args.output_path:
            torch.save({"tokens": tokens.cpu(), "id_tokens": id_tokens.cpu()}, args.output_path)
            print(f"[SNAP Inference] Saved features to {args.output_path}")

        print("[SNAP Inference] Synthetic verification complete: PASS")
        return

    # The encoder builder infers transformer dimensions from a supplied checkpoint.
    if args.ckpt is None:
        print("[SNAP Inference] No checkpoint supplied; transformer weights are randomly initialized.")
    else:
        print(f"[SNAP Inference] Loading SNAPEncoder from checkpoint: {args.ckpt}")
    enc = build_snap_encoder(
        ckpt_path=args.ckpt,
        image_size=args.image_size,
        rope_mode=args.rope_mode,
        num_heads=args.num_heads,
        featurizer_type=args.featurizer,
        device=args.device,
        verbose=True,
    )

    print(f"[SNAP Inference] Model ready on device '{args.device}'. Encoder embed_dim={enc.embed_dim}, patch_size={enc.patch_size}.")
    tokens = extract_features(
        enc,
        rgb.to(args.device),
        viewmats.to(args.device),
        Ks.to(args.device),
        return_per_view=True,
    )
    torch.save({"tokens": tokens.cpu()}, args.output_path)
    print(f"[SNAP Inference] Saved spatial tokens {tuple(tokens.shape)} to {args.output_path}")


if __name__ == "__main__":
    main()
