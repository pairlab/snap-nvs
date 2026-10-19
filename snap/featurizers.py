"""
featurizers.py
==============
Dense patch featurizers for multi-view image encoding.
Extracts spatial patch tokens of shape (B, P, D) from 2D images.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T

__all__ = [
    "BaseFeaturizer",
    "ResNetFeaturizer",
    "TimmDinoFeaturizer",
    "TimmMAEFeaturizer",
    "TimmSamViTFeaturizer",
    "TimmConvNeXtFeaturizer",
    "SigLIP2Featurizer",
]


def _get_norm(mean: tuple, std: tuple, size: int) -> T.Compose:
    """Standard bilinear resize to (size, size) followed by normalization."""
    return T.Compose([
        T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR, antialias=False),
        T.Normalize(mean=mean, std=std),
    ])


class BaseFeaturizer(nn.Module):
    """Abstract base class for dense spatial patch featurizers.

    Converts input image batches of shape (B, C, H, W) into dense patch tokens (B, P, D),
    where P = (H / patch_size) * (W / patch_size) and D is the backbone feature dimension.
    """

    def __init__(self, patch_size: int, embed_dim: int):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim

    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        """Standardizes input image range to float32 in [0, 1].

        Accepts uint8 tensors in [0, 255] or float tensors in [0, 1].
        """
        if x.dtype == torch.uint8:
            return x.float() / 255.0
        return x.float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract spatial patch tokens.

        Args:
            x: Input images of shape (B, C, H, W).

        Returns:
            Patch tokens of shape (B, P, D).
        """
        raise NotImplementedError("Subclasses must implement forward().")


class ResNetFeaturizer(BaseFeaturizer):
    """ResNet-50 truncated at Layer 3 (stride 16).

    Outputs spatial feature grid flattened to patch tokens of shape (B, P, 1024),
    where P = (H/16) * (W/16) = 256 for 256x256 input.
    """

    def __init__(self, freeze: bool = True):
        super().__init__(patch_size=16, embed_dim=1024)
        try:
            from torchvision.models import resnet50, ResNet50_Weights
            r = resnet50(weights=ResNet50_Weights.DEFAULT)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load ResNet-50 backbone: {e}. "
                "Ensure torchvision is installed and network access is available for downloading weights."
            ) from e

        self.backbone = nn.Sequential(
            r.conv1, r.bn1, r.relu, r.maxpool,
            r.layer1, r.layer2, r.layer3,
        )
        self.freeze = freeze
        if freeze:
            self.backbone.eval()
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.norm = _get_norm((0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze:
            self.backbone.eval()
        x = self.norm(self._prepare(x))  # (B, 3, 256, 256)
        with torch.set_grad_enabled(not self.freeze):
            f = self.backbone(x)  # (B, 1024, 16, 16)
        return f.flatten(2).transpose(1, 2)  # (B, P, 1024)


class TimmDinoFeaturizer(BaseFeaturizer):
    """Dense patch feature extractor using DINOv2 / DINOv3 via timm.

    Strips prefix tokens (CLS, registers) automatically via forward_intermediates
    to return only spatial patch tokens (B, P, D).
    """

    def __init__(
        self,
        model_name: str = "vit_base_patch16_dinov3.lvd1689m",
        freeze: bool = True,
        extract_layer: int = 11,
    ):
        super().__init__(patch_size=16, embed_dim=768)
        try:
            import timm
        except ImportError as e:
            raise RuntimeError(
                "Package `timm` is required for TimmDinoFeaturizer. "
                "Install it via `pip install timm`."
            ) from e

        try:
            self.model = timm.create_model(model_name, pretrained=True, num_classes=0)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load pretrained timm model '{model_name}': {e}. "
                "Check model name, internet connectivity, or local cache."
            ) from e

        self.freeze = freeze
        self.extract_layer = extract_layer

        if self.freeze:
            self.model.eval()
            for p in self.model.parameters():
                p.requires_grad = False

        cfg = timm.data.resolve_model_data_config(self.model)
        self.norm = _get_norm(cfg["mean"], cfg["std"], 256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze:
            self.model.eval()

        x = self.norm(self._prepare(x))  # (B, 3, 256, 256)

        with torch.set_grad_enabled(not self.freeze):
            _, intermediates = self.model.forward_intermediates(
                x,
                indices=[self.extract_layer],
                norm=True,
                output_fmt="NLC",
                return_prefix_tokens=False,
            )
            return intermediates[0]  # (B, P, D)


class TimmMAEFeaturizer(BaseFeaturizer):
    """MAE ViT-Base adapted for 256px input via timm.

    timm interpolates the pretrained 224px positional embeddings to 256px
    at model-creation time via `img_size=256`. Strips CLS tokens and returns
    spatial patch tokens (16x16 grid -> P=256).
    """

    def __init__(
        self,
        model_name: str = "hf_hub:timm/vit_base_patch16_224.mae",
        freeze: bool = True,
        extract_layer: int = 11,
    ):
        super().__init__(patch_size=16, embed_dim=768)
        try:
            import timm
        except ImportError as e:
            raise RuntimeError(
                "Package `timm` is required for TimmMAEFeaturizer. "
                "Install it via `pip install timm`."
            ) from e

        try:
            self.model = timm.create_model(
                model_name,
                pretrained=True,
                num_classes=0,
                img_size=256,
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load pretrained MAE model '{model_name}': {e}. "
                "Check model name, internet connectivity, or local cache."
            ) from e

        self.freeze = freeze
        self.extract_layer = extract_layer

        if self.freeze:
            self.model.eval()
            for p in self.model.parameters():
                p.requires_grad = False

        cfg = timm.data.resolve_model_data_config(self.model)
        self.norm = _get_norm(cfg["mean"], cfg["std"], 256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze:
            self.model.eval()

        x = self.norm(self._prepare(x))  # (B, 3, 256, 256)

        with torch.set_grad_enabled(not self.freeze):
            _, intermediates = self.model.forward_intermediates(
                x,
                indices=[self.extract_layer],
                norm=True,
                output_fmt="NLC",
                return_prefix_tokens=False,
            )
            return intermediates[0]  # (B, P=256, D=768)


class TimmSamViTFeaturizer(BaseFeaturizer):
    """SAM ViT-B with pre-interpolated positional embeddings for 256px input."""

    def __init__(self, model_name: str = "samvit_base_patch16.sa1b", freeze: bool = True):
        super().__init__(patch_size=16, embed_dim=768)
        try:
            import timm
        except ImportError as e:
            raise RuntimeError(
                "Package `timm` is required for TimmSamViTFeaturizer. "
                "Install it via `pip install timm`."
            ) from e

        try:
            self.model = timm.create_model(model_name, pretrained=True, num_classes=0)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load pretrained SAM ViT model '{model_name}': {e}. "
                "Check model name, internet connectivity, or local cache."
            ) from e

        # Pre-interpolate pos_embed from 1024 (64x64) to 256 (16x16)
        try:
            pe = self.model.pos_embed.data.permute(0, 3, 1, 2)  # (1, D, 64, 64)
            pe = F.interpolate(pe, size=(16, 16), mode="bicubic", align_corners=False)
            self.model.pos_embed = nn.Parameter(pe.permute(0, 2, 3, 1))  # (1, 16, 16, D)
        except Exception as e:
            raise RuntimeError(f"Failed to interpolate SAM pos_embed to 16x16: {e}") from e

        self.freeze = freeze
        if freeze:
            self.model.eval()
            for p in self.model.parameters():
                p.requires_grad = False
        self.norm = _get_norm((0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze:
            self.model.eval()
        x = self.norm(self._prepare(x))
        with torch.set_grad_enabled(not self.freeze):
            x = self.model.patch_embed(x) + self.model.pos_embed  # (B, 16, 16, D)
            for blk in self.model.blocks:
                x = blk(x)
        return x.flatten(1, 2)  # (B, P, D)


class TimmConvNeXtFeaturizer(BaseFeaturizer):
    """ConvNeXt-Base: Stage 3 features (stride 16)."""

    def __init__(self, model_name: str = "convnext_base.fb_in22k_ft_in1k", freeze: bool = True):
        super().__init__(patch_size=16, embed_dim=512)
        try:
            import timm
        except ImportError as e:
            raise RuntimeError(
                "Package `timm` is required for TimmConvNeXtFeaturizer. "
                "Install it via `pip install timm`."
            ) from e

        try:
            self.model = timm.create_model(model_name, pretrained=True, features_only=True, out_indices=[2])
        except Exception as e:
            raise RuntimeError(
                f"Failed to load pretrained ConvNeXt model '{model_name}': {e}. "
                "Check model name, internet connectivity, or local cache."
            ) from e

        self.freeze = freeze
        if freeze:
            self.model.eval()
            for p in self.model.parameters():
                p.requires_grad = False
        cfg = timm.data.resolve_model_data_config(self.model)
        self.norm = _get_norm(cfg["mean"], cfg["std"], 256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze:
            self.model.eval()
        x = self.norm(self._prepare(x))
        with torch.set_grad_enabled(not self.freeze):
            f = self.model(x)[0]  # (B, 512, 16, 16)
        return f.flatten(2).transpose(1, 2)  # (B, P, D)


class SigLIP2Featurizer(BaseFeaturizer):
    """SigLIP2 256px: Native patch sequence feature extraction."""

    def __init__(self, model_name: str = "google/siglip2-base-patch16-256", freeze: bool = True):
        super().__init__(patch_size=16, embed_dim=768)
        try:
            from transformers import SiglipVisionModel, SiglipImageProcessor
        except ImportError as e:
            raise RuntimeError(
                "Package `transformers` is required for SigLIP2Featurizer. "
                "Install it via `pip install transformers`."
            ) from e

        try:
            self.model = SiglipVisionModel.from_pretrained(model_name)
            ip = SiglipImageProcessor.from_pretrained(model_name)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load SigLIP2 backbone '{model_name}': {e}. "
                "Check model name, internet connectivity, or local cache."
            ) from e

        self.freeze = freeze
        if freeze:
            self.model.eval()
            for p in self.model.parameters():
                p.requires_grad = False
        self.norm = _get_norm(ip.image_mean, ip.image_std, 256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze:
            self.model.eval()
        x = self.norm(self._prepare(x))
        with torch.set_grad_enabled(not self.freeze):
            out = self.model(pixel_values=x)
            return out.last_hidden_state  # (B, P, D)
