"""SNAP: Spatial Network for Geometric Representation Learning.

Paper: "Less decoder is more encoder: geometric representation from novel view synthesis"
"""

from snap.model import (
    SNAPEncoder,
    SNAPDecoder,
    SNAPModel,
    build_snap_encoder,
    build_snap_model,
    infer_config_from_ckpt,
)
from snap.transformer import (
    MultiviewTransformer,
    PatchDecoderPrope,
    PatchDecoderPlucker,
    GQASelfAttention,
    GQACrossAttention,
    AdaLN,
)
from snap.featurizers import (
    BaseFeaturizer,
    TimmDinoFeaturizer,
    SigLIP2Featurizer,
    TimmMAEFeaturizer,
    TimmSamViTFeaturizer,
    TimmConvNeXtFeaturizer,
    ResNetFeaturizer,
)
from snap.dataset import (
    MultiViewDatasetABC,
    BaseH5Reader,
    DL3DVReader,
    DL3VReader,
    SyntheticMultiViewDataset,
    MultiViewDataModule,
    dynamic_k_collate,
)

__all__ = [
    # Core Models
    "SNAPEncoder",
    "SNAPDecoder",
    "SNAPModel",
    "build_snap_encoder",
    "build_snap_model",
    "infer_config_from_ckpt",
    # Transformers & Decoders
    "MultiviewTransformer",
    "PatchDecoderPrope",
    "PatchDecoderPlucker",
    "GQASelfAttention",
    "GQACrossAttention",
    "AdaLN",
    # Featurizers
    "BaseFeaturizer",
    "TimmDinoFeaturizer",
    "SigLIP2Featurizer",
    "TimmMAEFeaturizer",
    "TimmSamViTFeaturizer",
    "TimmConvNeXtFeaturizer",
    "ResNetFeaturizer",
    # Dataloader
    "MultiViewDatasetABC",
    "BaseH5Reader",
    "DL3DVReader",
    "DL3VReader",
    "SyntheticMultiViewDataset",
    "MultiViewDataModule",
    "dynamic_k_collate",
]
