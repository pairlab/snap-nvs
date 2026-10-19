"""
train.py
========
PyTorch Lightning training script for Multiview Feature Reconstruction.

Supports single-GPU, multi-GPU DDP via torchrun, and CPU fallback.
Resumable state is persisted to <run_dir>/state.json after every epoch.
"""

from __future__ import annotations

import os
import sys
import math
import json
import shutil
import signal
import time
import argparse
import dataclasses
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
import pytorch_lightning as pl
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
    Callback,
)
from einops import rearrange

try:
    import wandb
except ImportError:
    wandb = None

from snap.dataset.loaders import (
    CONTEXT_COUNT_STRATEGIES,
    DEFAULT_WINDOW_SIZE,
    VIEW_SAMPLING_STRATEGIES,
    MultiViewDataModule,
    get_optimal_workers,
)
from snap.transformer import (
    MultiviewTransformer,
    PatchDecoderPrope,
    PatchDecoderPlucker,
)
from snap.featurizers import (
    ResNetFeaturizer,
    TimmDinoFeaturizer,
    TimmMAEFeaturizer,
    TimmSamViTFeaturizer,
    TimmConvNeXtFeaturizer,
    SigLIP2Featurizer,
)

# Global stop flag for graceful interrupt handling
_stop_requested = False


# ==============================================================================
# Run State (persisted to disk as JSON)
# ==============================================================================
@dataclasses.dataclass
class RunState:
    """Persisted training state tracker for resumable training runs.

    Attributes:
        completed_epochs: Number of epochs that have been fully completed and saved.
        wandb_run_id: Fixed W&B run ID so all epochs share a unified dashboard run.
        recovery_ckpt: Path to the checkpoint for the most recent completed epoch.
        max_epochs: Total target training epochs.
    """

    completed_epochs: int = 0
    wandb_run_id: Optional[str] = None
    recovery_ckpt: Optional[str] = None
    max_epochs: int = 15

    @classmethod
    def load(cls, run_dir: Path) -> "RunState":
        p = run_dir / "state.json"
        if p.exists():
            try:
                data = json.loads(p.read_text())
                return cls(**data)
            except Exception as e:
                print(f"[RunState] Warning: Failed to load {p} ({e}). Starting fresh state.")
        return cls()

    def save(self, run_dir: Path) -> None:
        p = run_dir / "state.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(dataclasses.asdict(self), indent=2))


# ==============================================================================
# EMA Callback
# ==============================================================================
class EMACallback(Callback):
    """Maintains an exponential moving average (EMA) of trainable parameters.

    Swaps EMA weights in during validation, restores them afterward.
    EMA params are stored in the Lightning checkpoint so they survive restarts.
    """

    def __init__(self, decay: float = 0.999):
        super().__init__()
        self.decay = decay
        self.ema_params = None
        self.original_params = None
        self._last_global_step = -1

    def _init_or_move(self, pl_module):
        trainable = [p for p in pl_module.parameters() if p.requires_grad]
        if self.ema_params is None:
            self.ema_params = [p.clone().detach() for p in trainable]
        else:
            self.ema_params = [
                ema_p.to(p.device) if ema_p.device != p.device else ema_p
                for ema_p, p in zip(self.ema_params, trainable)
            ]

    def on_fit_start(self, trainer, pl_module):
        self._init_or_move(pl_module)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.global_step == self._last_global_step:
            return
        self._last_global_step = trainer.global_step
        self._init_or_move(pl_module)
        with torch.no_grad():
            for ema_p, p in zip(
                self.ema_params,
                (p for p in pl_module.parameters() if p.requires_grad),
            ):
                ema_p.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)

    def on_validation_start(self, trainer, pl_module):
        self._init_or_move(pl_module)
        trainable = [p for p in pl_module.parameters() if p.requires_grad]
        self.original_params = [p.detach().clone() for p in trainable]
        with torch.no_grad():
            for ema_p, p in zip(self.ema_params, trainable):
                p.copy_(ema_p)

    def on_validation_end(self, trainer, pl_module):
        if self.original_params is None:
            return
        with torch.no_grad():
            for orig_p, p in zip(
                self.original_params,
                (p for p in pl_module.parameters() if p.requires_grad),
            ):
                p.copy_(orig_p)
        self.original_params = None

    def on_save_checkpoint(self, trainer, pl_module, checkpoint):
        checkpoint["ema_params"] = self.ema_params

    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        if "ema_params" in checkpoint:
            self.ema_params = checkpoint["ema_params"]


# ==============================================================================
# Main Lightning Module
# ==============================================================================
class MultiviewNVSModule(pl.LightningModule):
    """Lightning Module for novel view feature synthesis from multiview inputs."""

    def __init__(
        self,
        image_size: int = 256,
        patch_size: int = 16,
        embed_dim: int = 1024,
        num_heads: int = 16,
        num_kv_heads: int = 8,
        lr: float = 1e-4,
        weight_decay: float = 0.02,
        total_training_steps: int = 500_000,
        encoder_rope_mode: str = "rope2d",
        encoder_num_layers: int = 16,
        decoder_type: str = "prope",
        decoder_num_layers: int = 8,
        spatial_receptive_field: int = 1,
        encoder_num_registers: int = 8,
        decoder_num_registers: int = 0,
        featurizer_type: str = "dino",
        use_gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["total_training_steps"])
        self._total_training_steps = total_training_steps

        self.image_size = image_size
        self.patch_size = patch_size
        self.patches_x = image_size // patch_size
        self.patches_y = image_size // patch_size
        self.P = self.patches_x * self.patches_y

        # Featurizer (frozen)
        if featurizer_type == "resnet":
            self.featurizer = ResNetFeaturizer(freeze=True)
            self.feat_dim = 1024
        elif featurizer_type == "dino":
            self.featurizer = TimmDinoFeaturizer(freeze=True)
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
        elif featurizer_type == "siglip2":
            self.featurizer = SigLIP2Featurizer(freeze=True)
            self.feat_dim = 768
        else:
            raise ValueError(f"Unknown featurizer_type: {featurizer_type}")

        self.input_proj = nn.Linear(self.feat_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, self.feat_dim)

        self.encoder = MultiviewTransformer(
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
            dropout=0.05,
        )
        if decoder_type == "prope":
            self.decoder = PatchDecoderPrope(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                patches_x=self.patches_x,
                patches_y=self.patches_y,
                image_width=image_size,
                image_height=image_size,
                num_layers=decoder_num_layers,
                self_attn_receptive_field=spatial_receptive_field,
                num_register_tokens=decoder_num_registers,
                dropout=0.05,
            )
        elif decoder_type == "plucker":
            self.decoder = PatchDecoderPlucker(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                patches_x=self.patches_x,
                patches_y=self.patches_y,
                image_width=image_size,
                image_height=image_size,
                num_layers=decoder_num_layers,
                self_attn_receptive_field=spatial_receptive_field,
                num_register_tokens=decoder_num_registers,
                dropout=0.05,
            )
        else:
            raise ValueError(f"Unknown decoder_type: {decoder_type}")

        self.validation_step_outputs = []

        if use_gradient_checkpointing:
            from torch.utils.checkpoint import checkpoint_wrapper

            _ckpt = lambda m: checkpoint_wrapper(m, preserve_rng_state=False)
            self.encoder.layers = nn.ModuleList([_ckpt(l) for l in self.encoder.layers])
            self.decoder.cross_layers = nn.ModuleList([_ckpt(l) for l in self.decoder.cross_layers])
            self.decoder.self_layers = nn.ModuleList([_ckpt(l) for l in self.decoder.self_layers])

    def configure_optimizers(self):
        opt_params = (
            list(self.input_proj.parameters())
            + list(self.out_proj.parameters())
            + list(self.encoder.parameters())
            + list(self.decoder.parameters())
        )
        optimizer = torch.optim.AdamW(
            opt_params,
            lr=self.hparams.lr,
            betas=(0.9, 0.95),
            weight_decay=self.hparams.weight_decay,
            eps=1e-8,
        )

        def lr_lambda(current_step: int) -> float:
            warmup_steps = 2000
            total_steps = self._total_training_steps
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            progress = float(current_step - warmup_steps) / float(
                max(1, total_steps - warmup_steps)
            )
            return max(0.1, 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0))))

        scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    def _build_attention_masks(
        self, ref_mask: torch.Tensor, num_registers: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, K = ref_mask.shape
        patch_mask = (
            ref_mask.unsqueeze(-1).expand(B, K, self.P).reshape(B, K * self.P)
        )
        reg_mask = torch.ones(
            B, num_registers, dtype=torch.bool, device=self.device
        )
        enc_mask = torch.cat([reg_mask, patch_mask], dim=1)
        enc_mask = (
            enc_mask.unsqueeze(1).unsqueeze(2).expand(-1, -1, -1, -1).contiguous()
        )
        dec_mask = (
            patch_mask.unsqueeze(1).unsqueeze(2).expand(-1, -1, -1, -1).contiguous()
        )
        return enc_mask, dec_mask

    def _validate_batch(self, batch: dict) -> bool:
        for key in ("ref_pose", "ref_K", "target_pose", "target_K"):
            t = batch[key].float()
            if torch.isnan(t).any() or torch.isinf(t).any():
                print(
                    f"[WARNING] Bad input in '{key}' from dataset: {batch.get('dataset_name', 'unknown')}"
                )
                return False
        return True

    def _compute_spatial_gradients(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        grid = rearrange(
            features, "b (h w) d -> b d h w",
            h=self.patches_y, w=self.patches_x,
        )
        dy = grid[:, :, 1:, :] - grid[:, :, :-1, :]
        dx = grid[:, :, :, 1:] - grid[:, :, :, :-1]
        return dx, dy

    def _l1_and_grad_loss(
        self, pred: torch.Tensor, gt: torch.Tensor, grad_weight: float = 0.5
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        loss_feat = torch.abs(pred - gt).mean()
        gt_dx, gt_dy = self._compute_spatial_gradients(gt)
        pred_dx, pred_dy = self._compute_spatial_gradients(pred)
        loss_grad = (
            torch.abs(pred_dx - gt_dx).mean()
            + torch.abs(pred_dy - gt_dy).mean()
        )
        return loss_feat + grad_weight * loss_grad, loss_feat, loss_grad

    def forward(self, batch: dict) -> Tuple[torch.Tensor, torch.Tensor]:
        B, K, C, H, W = batch["ref_rgb"].shape
        num_targets = batch["target_rgb"].shape[1]
        ref_pose = batch["ref_pose"].float()
        ref_K = batch["ref_K"].float()
        target_pose = batch["target_pose"].float()
        target_K = batch["target_K"].float()

        # Replace degenerate intrinsics with identity
        ref_K = torch.where(
            (ref_K[..., 0, 0] == 0).unsqueeze(-1).unsqueeze(-1),
            torch.eye(3, device=self.device).expand_as(ref_K),
            ref_K,
        )
        target_K = torch.where(
            (target_K[..., 0, 0] == 0).unsqueeze(-1).unsqueeze(-1),
            torch.eye(3, device=self.device).expand_as(target_K),
            target_K,
        )

        # Featurizer (frozen)
        with torch.no_grad():
            ref_rgb_flat = batch["ref_rgb"].reshape(B * K, C, H, W)
            all_rgb = torch.cat([ref_rgb_flat, batch["target_rgb"].flatten(0, 1)], dim=0)
            all_feat = self.featurizer(all_rgb)
            ref_feat = all_feat[: B * K]
            gt_target_feat = all_feat[B * K :].unflatten(0, (B, num_targets))

        # Encoder
        ref_embed = self.input_proj(ref_feat).reshape(
            B, K, self.P, self.hparams.embed_dim
        )
        enc_mask, dec_mask = self._build_attention_masks(
            batch["ref_mask"], self.encoder.num_register_tokens
        )
        context = self.encoder(
            x=ref_embed, viewmats=ref_pose, Ks=ref_K, mask=enc_mask
        )

        # Decode each target against the same encoded context.
        predictions = []
        for t in range(num_targets):
            embed, _ = self.decoder(
                context=context,
                target_viewmats=target_pose[:, t : t + 1],
                target_Ks=target_K[:, t : t + 1],
                ref_viewmats=ref_pose,
                ref_Ks=ref_K,
                mask=dec_mask,
            )
            predictions.append(self.out_proj(embed))
        pred = predictions[0].unsqueeze(1) if num_targets == 1 else torch.stack(predictions, dim=1)
        return pred, gt_target_feat

    def step(self, batch: dict, batch_idx: int, phase: str = "train"):
        if not self._validate_batch(batch):
            return sum(p.sum() * 0 for p in self.parameters() if p.requires_grad)

        pred_feat, gt_feat = self(batch)
        gt_norm = F.normalize(gt_feat, p=2, dim=-1, eps=1e-6)
        pred_norm = F.normalize(pred_feat, p=2, dim=-1, eps=1e-6)

        loss, loss_feat, loss_grad = self._l1_and_grad_loss(
            pred_norm.flatten(0, 1), gt_norm.flatten(0, 1)
        )

        if torch.isnan(loss):
            print(f"[WARNING] NaN loss encountered from dataset: {batch.get('dataset_name', 'unknown')}")
            return None

        self.log(f"{phase}/loss", loss, sync_dist=True, prog_bar=True)
        self.log(f"{phase}/loss_feat", loss_feat, sync_dist=True)
        self.log(f"{phase}/loss_grad", loss_grad, sync_dist=True)

        if phase == "val" and batch_idx == 0 and isinstance(self.logger, WandbLogger):
            self.validation_step_outputs.append({
                "ref_rgb": batch["ref_rgb"],
                "target_rgb": batch["target_rgb"][:, 0],
                "ref_mask": batch["ref_mask"],
                "gt_feat": gt_norm[:, 0].detach(),
                "pred_feat": pred_norm[:, 0].detach(),
                "dataset_name": batch.get("dataset_name", "dl3dv"),
            })

        return loss

    def training_step(self, batch: dict, batch_idx: int):
        return self.step(batch, batch_idx, phase="train")

    def validation_step(self, batch: dict, batch_idx: int):
        return self.step(batch, batch_idx, phase="val")

    def _features_to_pca(self, gt_features: torch.Tensor, pred_features: torch.Tensor):
        B, P, D = gt_features.shape
        gt_flat = gt_features.reshape(-1, D)
        mean = gt_flat.mean(dim=0, keepdim=True)
        gt_centered = gt_flat - mean
        _, _, V = torch.pca_lowrank(gt_centered, q=3)

        pred_flat = pred_features.reshape(-1, D)
        gt_proj = torch.matmul(gt_centered, V)
        pred_proj = torch.matmul(pred_flat - mean, V)

        def normalize_proj(proj):
            p_min = proj.min(dim=0, keepdim=True)[0]
            p_max = proj.max(dim=0, keepdim=True)[0]
            return (proj - p_min) / (p_max - p_min + 1e-5)

        gt_norm = normalize_proj(gt_proj).reshape(B, P, 3)
        pred_norm = normalize_proj(pred_proj).reshape(B, P, 3)

        def to_img(x):
            img = rearrange(
                x, "b (h w) c -> b c h w",
                h=self.patches_y, w=self.patches_x,
            )
            return F.interpolate(
                img,
                size=(self.image_size, self.image_size),
                mode="bicubic",
                align_corners=False,
            ).clamp(0.0, 1.0)

        return to_img(gt_norm), to_img(pred_norm)

    def on_validation_epoch_end(self):
        if not self.validation_step_outputs or wandb is None or not isinstance(self.logger, WandbLogger):
            return

        data = self.validation_step_outputs[0]
        self.validation_step_outputs.clear()

        gt_pca, pred_pca = self._features_to_pca(data["gt_feat"], data["pred_feat"])
        B, K, C, H, W = data["ref_rgb"].shape
        log_images = []
        for i in range(min(B, 4)):
            valid_k = int(data["ref_mask"][i].sum().item())
            row = [data["ref_rgb"][i, k].float() / 255.0 for k in range(valid_k)]
            while len(row) < K:
                row.append(torch.zeros(C, H, W, device=self.device))

            blank = torch.ones(C, H, int(W * 0.1), device=self.device)
            target = data["target_rgb"][i].float() / 255.0
            row += [blank, target, blank, gt_pca[i], pred_pca[i]]

            row_tensor = torch.clamp(torch.cat(row, dim=2), 0.0, 1.0)
            dname = data["dataset_name"][i] if isinstance(data["dataset_name"], list) else data["dataset_name"]
            log_images.append(
                wandb.Image(
                    row_tensor.cpu().numpy().transpose(1, 2, 0),
                    caption=f"{dname} | Refs -> Target -> GT PCA -> Pred PCA",
                )
            )

        self.logger.experiment.log({
            "val/reconstructions": log_images,
            "global_step": self.global_step,
        })

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        model_state = self.state_dict()
        ckpt_state = checkpoint["state_dict"]

        param_names = {n for n, _ in self.named_parameters()}
        merged = dict(model_state)
        dropped_params, dropped_bufs = [], []
        new_params, new_bufs = [], []

        for k, v in ckpt_state.items():
            if k in model_state and v.shape == model_state[k].shape:
                merged[k] = v
            else:
                (dropped_params if k in param_names else dropped_bufs).append(k)

        for k in model_state:
            if k not in ckpt_state:
                (new_params if k in param_names else new_bufs).append(k)

        if dropped_params:
            print(f"[on_load_checkpoint] Skipped {len(dropped_params)} parameter keys.")
        if new_params:
            print(f"[on_load_checkpoint] Initialized {len(new_params)} new parameter keys from scratch.")

        checkpoint["state_dict"] = merged

        if new_params or dropped_params:
            print("[on_load_checkpoint] Parameter set changed — resetting optimizer and scheduler state.")
            checkpoint["optimizer_states"] = []
            checkpoint["lr_schedulers"] = []
            checkpoint.pop("ema_params", None)


# ==============================================================================
# CLI and Execution Setup
# ==============================================================================
def _handle_shutdown(signum, frame):
    global _stop_requested
    print(f"\n[train.py] Received signal {signum}. Will complete epoch and exit cleanly.")
    _stop_requested = True


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Multiview Feature Reconstruction Training")

    # Run directories and identity
    p.add_argument(
        "--run_dir",
        type=Path,
        default=Path("./runs/default"),
        help="Experiment directory containing checkpoints and state.json.",
    )
    p.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Human-readable run name. Defaults to the run_dir folder name.",
    )

    # Training parameters
    p.add_argument("--max_epochs", type=int, default=15)
    p.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Per-device batch size.",
    )
    p.add_argument(
        "--accumulate_grad_batches",
        type=int,
        default=1,
        help="Gradient accumulation steps.",
    )
    p.add_argument(
        "--target_effective_batch",
        type=int,
        default=256,
        help="Target effective batch size (batch_size * devices * accum_steps).",
    )
    p.add_argument("--num_workers", type=int, default=get_optimal_workers())
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--max_k", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument(
        "--encoder_rope_mode",
        type=str,
        default="rope2d",
        choices=["none", "rope2d", "prope"],
    )
    p.add_argument(
        "--decoder_type",
        type=str,
        default="prope",
        choices=["prope", "plucker"],
    )
    p.add_argument("--encoder_num_layers", type=int, default=16)
    p.add_argument("--decoder_num_layers", type=int, default=8)
    p.add_argument("--spatial_receptive_field", type=int, default=1)
    p.add_argument("--encoder_num_registers", type=int, default=8)
    p.add_argument("--decoder_num_registers", type=int, default=0)
    p.add_argument(
        "--featurizer",
        type=str,
        default="dino",
        choices=["resnet", "dino", "mae", "sam", "convnext", "siglip2"],
    )
    p.add_argument("--use_gradient_checkpointing", action="store_true")
    p.add_argument("--limit_train_batches", type=int, default=1000)
    p.add_argument("--limit_val_batches", type=int, default=100)

    # Dataset arguments
    p.add_argument(
        "--synthetic",
        action="store_true",
        help="Train immediately on synthetic multi-view data without needing external datasets.",
    )
    p.add_argument(
        "--dl3dv_dir",
        type=str,
        default="data/dl3dv",
        help="Path to DL3DV HDF5 dataset directory.",
    )
    p.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Alias for dataset directory.",
    )
    p.add_argument("--view_sampling", choices=VIEW_SAMPLING_STRATEGIES, default="stratified")
    p.add_argument("--window_size", type=int, default=DEFAULT_WINDOW_SIZE, help="Window length in stored frames.")
    p.add_argument("--num_targets", type=int, default=1, help="Held-out target views per DL3DV sample.")
    p.add_argument("--k_strategy", choices=CONTEXT_COUNT_STRATEGIES, default="linear")

    # Runtime and infrastructure
    p.add_argument(
        "--accelerator",
        type=str,
        default="auto",
        choices=["auto", "gpu", "cpu"],
    )
    p.add_argument("--devices", type=str, default="auto")
    p.add_argument("--precision", type=str, default=None)
    p.add_argument("--no_wandb", action="store_true", help="Disable W&B logging.")
    p.add_argument("--no_compile", action="store_true", help="Disable torch.compile.")

    return p


# ==============================================================================
# Main Execution Loop
# ==============================================================================
def main():
    args = build_parser().parse_args()
    pl.seed_everything(0)

    signal.signal(signal.SIGINT, _handle_shutdown)
    signal.signal(signal.SIGTERM, _handle_shutdown)

    global_rank = int(os.environ.get("RANK", 0))
    is_rank_zero = (global_rank == 0)

    run_dir: Path = args.run_dir
    if is_rank_zero:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    state = RunState.load(run_dir)
    state.max_epochs = args.max_epochs

    if state.completed_epochs >= state.max_epochs:
        if is_rank_zero:
            print(
                f"[train.py] Training already complete "
                f"({state.completed_epochs}/{state.max_epochs} epochs). Exiting."
            )
        sys.exit(0)

    ckpt_dir = run_dir / "checkpoints"

    # Data module
    dl3dv_path = args.data_dir or args.dl3dv_dir
    datamodule = MultiViewDataModule(
        data_dir=dl3dv_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=(args.image_size, args.image_size),
        max_k=args.max_k,
        use_synthetic=args.synthetic,
        view_sampling=args.view_sampling,
        window_size=args.window_size,
        num_targets=args.num_targets,
        k_strategy=args.k_strategy,
    )

    # Model definition
    total_training_steps = args.max_epochs * args.limit_train_batches
    model = MultiviewNVSModule(
        image_size=args.image_size,
        patch_size=16,
        embed_dim=1024,
        num_heads=16,
        num_kv_heads=8,
        lr=args.lr,
        total_training_steps=total_training_steps,
        encoder_rope_mode=args.encoder_rope_mode,
        encoder_num_layers=args.encoder_num_layers,
        decoder_type=args.decoder_type,
        decoder_num_layers=args.decoder_num_layers,
        spatial_receptive_field=args.spatial_receptive_field,
        encoder_num_registers=args.encoder_num_registers,
        decoder_num_registers=args.decoder_num_registers,
        featurizer_type=args.featurizer,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
    )

    # Hardware detection and optimizations
    if torch.cuda.is_available() and args.accelerator != "cpu":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        if not args.no_compile:
            try:
                model.encoder = torch.compile(model.encoder, mode="default", dynamic=True)
                model.decoder = torch.compile(model.decoder, mode="default", dynamic=True)
                model.featurizer = torch.compile(model.featurizer, mode="default", dynamic=True)
            except Exception as e:
                print(f"[train.py] torch.compile skipped: {e}")

    # Callbacks
    checkpoint_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        save_top_k=0,
        save_last=True,
        every_n_epochs=1,
        filename="epoch-{epoch:04d}",
    )
    lr_monitor = LearningRateMonitor(logging_interval="step")
    ema_cb = EMACallback(decay=0.999)

    # Logger
    wandb_logger = None
    if not args.no_wandb and wandb is not None and os.environ.get("WANDB_MODE") != "disabled":
        wandb_run_name = args.run_name if args.run_name else run_dir.name
        try:
            wandb_logger = WandbLogger(
                id=state.wandb_run_id,
                resume="allow",
                project="pair-nvs",
                name=wandb_run_name,
                log_model=False,
                save_dir=str(run_dir),
                settings=wandb.Settings(start_method="thread"),
            )
            if is_rank_zero:
                wandb_logger.log_hyperparams({
                    "featurizer": args.featurizer,
                    "decoder_type": args.decoder_type,
                })
        except Exception as e:
            print(f"[train.py] WandB initialization bypassed: {e}")
            wandb_logger = None

    # Accelerator, devices, and strategy determination
    if args.accelerator != "auto":
        accelerator = args.accelerator
    else:
        accelerator = "gpu" if torch.cuda.is_available() else "cpu"

    if args.devices != "auto":
        try:
            devices = int(args.devices)
        except ValueError:
            devices = args.devices
    else:
        devices = "auto"

    num_gpus = torch.cuda.device_count() if (torch.cuda.is_available() and accelerator != "cpu") else 0
    strategy = "ddp_find_unused_parameters_true" if num_gpus > 1 else "auto"

    if args.precision:
        precision = args.precision
    elif torch.cuda.is_available() and accelerator != "cpu":
        precision = "bf16-mixed" if torch.cuda.is_bf16_supported() else "16-mixed"
    else:
        precision = "32-true"

    def make_trainer(epoch_to_train: int) -> pl.Trainer:
        return pl.Trainer(
            max_epochs=epoch_to_train + 1,
            limit_train_batches=args.limit_train_batches,
            limit_val_batches=args.limit_val_batches,
            logger=wandb_logger,
            callbacks=[checkpoint_cb, lr_monitor, ema_cb],
            precision=precision,
            accelerator=accelerator,
            devices=devices,
            strategy=strategy,
            accumulate_grad_batches=args.accumulate_grad_batches,
            gradient_clip_val=0.5,
            log_every_n_steps=max(1, min(8, args.limit_train_batches)),
        )

    if is_rank_zero:
        print("\n[train.py] Configuration:")
        for k, v in sorted(vars(args).items()):
            print(f"  {k:28s} : {v}")
        print(f"  {'accelerator':28s} : {accelerator}")
        print(f"  {'precision':28s} : {precision}")
        print(f"  {'strategy':28s} : {strategy}\n")

    # Multi-epoch loop
    while state.completed_epochs < state.max_epochs:
        if _stop_requested:
            if is_rank_zero:
                print("[train.py] Stop requested before epoch start. Exiting cleanly.")
            sys.exit(0)

        epoch_to_train = state.completed_epochs
        ckpt_path = state.recovery_ckpt
        if ckpt_path and not Path(ckpt_path).exists():
            if is_rank_zero:
                print(f"[train.py] Recovery checkpoint '{ckpt_path}' not found. Starting from scratch.")
            ckpt_path = None

        if is_rank_zero:
            print(f"\n[train.py] Starting Epoch {epoch_to_train + 1}/{state.max_epochs}")

        trainer = make_trainer(epoch_to_train)
        trainer.fit(model, datamodule=datamodule, ckpt_path=ckpt_path)

        # Post-epoch bookkeeping
        next_epoch_count = state.completed_epochs + 1
        new_ckpt_path = ckpt_dir / f"epoch_{epoch_to_train:04d}.ckpt"

        if is_rank_zero:
            last_ckpt = ckpt_dir / "last.ckpt"
            if last_ckpt.exists():
                tmp_path = new_ckpt_path.with_suffix(".ckpt.tmp")
                shutil.copy2(last_ckpt, tmp_path)
                tmp_path.rename(new_ckpt_path)
                if state.recovery_ckpt:
                    old_path = Path(state.recovery_ckpt)
                    if old_path.exists() and old_path.resolve() != new_ckpt_path.resolve():
                        old_path.unlink(missing_ok=True)
                last_ckpt.unlink(missing_ok=True)

            state.completed_epochs = next_epoch_count
            state.recovery_ckpt = str(new_ckpt_path)
            state.save(run_dir)
            print(f"[train.py] Epoch {state.completed_epochs} complete and saved.")

        if not is_rank_zero:
            state.completed_epochs = next_epoch_count
            state.recovery_ckpt = str(new_ckpt_path)

        if torch.distributed.is_initialized():
            torch.distributed.barrier()

        if _stop_requested:
            if is_rank_zero:
                print("[train.py] Stop requested after epoch completion. Exiting cleanly.")
            sys.exit(0)

    if is_rank_zero:
        print("[train.py] All epochs complete. Training finished.")
    sys.exit(0)


if __name__ == "__main__":
    main()
