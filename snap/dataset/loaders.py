"""
loaders.py
==========
Multiview dataset readers, synthetic datasets, collate functions, and PyTorch Lightning DataModule.
"""

from __future__ import annotations

import os
import sys
import math
import time
import random
import argparse
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Disables network file locking overhead for HDF5
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, IterableDataset
import pytorch_lightning as pl

# ==============================================================================
# Constants & Defaults
# ==============================================================================
DEFAULT_DL3DV_DIR = os.environ.get("DL3DV_DATA_DIR", "./data/dl3dv")
DEFAULT_IMAGE_SIZE = (256, 256)
DEFAULT_WINDOW_SIZE = 16
VIEW_SAMPLING_STRATEGIES = ("stratified", "fixed_window", "full_sequence")
CONTEXT_COUNT_STRATEGIES = ("linear", "uniform", "full")


# ==============================================================================
# 1. Geometry & Sampling Utilities
# ==============================================================================
def get_optimal_workers() -> int:
    """Safely computes the number of available CPUs for data loading."""
    try:
        num_cpus = len(os.sched_getaffinity(0))
    except (AttributeError, NotImplementedError):
        num_cpus = os.cpu_count() or 4
    return max(1, min(num_cpus - 1, 16))


def adjust_intrinsics_resize(
    K: np.ndarray, old_h: int, old_w: int, new_h: int, new_w: int
) -> np.ndarray:
    """Rescales pinhole intrinsics matrix K when an image is resized."""
    scale_x, scale_y = new_w / old_w, new_h / old_h
    K_new = K.copy()
    K_new[0, 0] *= scale_x
    K_new[1, 1] *= scale_y
    K_new[0, 2] *= scale_x
    K_new[1, 2] *= scale_y
    return K_new


def ensure_4x4(pose_matrix: np.ndarray) -> np.ndarray:
    """Ensures pose matrices have shape (..., 4, 4) with [0, 0, 0, 1] bottom row."""
    if pose_matrix.shape[-2:] == (3, 4):
        if pose_matrix.ndim == 2:
            bottom_row = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
            return np.concatenate([pose_matrix, bottom_row], axis=0)
        else:
            N = pose_matrix.shape[0]
            bottom_row = np.array([[[0.0, 0.0, 0.0, 1.0]]] * N, dtype=np.float32)
            return np.concatenate([pose_matrix, bottom_row], axis=1)
    return pose_matrix


def _sample_view_indices(
    num_views: int, total_frames: int, strategy: str, window_size: int
) -> List[int]:
    if strategy == "full_sequence":
        return random.sample(range(total_frames), num_views)

    width = min(window_size, total_frames)
    start = random.randrange(total_frames - width + 1)
    if strategy == "fixed_window":
        return random.sample(range(start, start + width), num_views)

    # Draw from disjoint temporal bins, then randomize the target/context assignment.
    indices = [
        random.randrange(start + i * width // num_views, start + (i + 1) * width // num_views)
        for i in range(num_views)
    ]
    random.shuffle(indices)
    return indices


def _validate_view_sampling(strategy: str, window_size: int, num_views: int) -> None:
    if strategy not in VIEW_SAMPLING_STRATEGIES:
        raise ValueError(f"Unknown DL3DV view sampling strategy: {strategy}")
    if strategy != "full_sequence" and window_size < num_views:
        raise ValueError(f"window_size must be at least {num_views} for {strategy}")


def get_k_distribution(strategy: str = "full", max_k: int = 4) -> int:
    """Returns number of reference frames sampled according to strategy."""
    if strategy == "full":
        return max_k
    if strategy == "uniform":
        return random.randint(1, max_k)
    weights = list(range(1, max_k + 1))
    return random.choices(range(1, max_k + 1), weights=weights, k=1)[0]


def read_h5_indices(h5_dataset: Any, indices: List[int]) -> np.ndarray:
    """Reads indexed rows from an HDF5 dataset efficiently."""
    shape = h5_dataset.shape
    if len(shape) == 2 and shape in [(3, 3), (3, 4), (4, 4)]:
        return np.stack([h5_dataset[:]] * len(indices))

    min_idx, max_idx = min(indices), max(indices)
    if max_idx - min_idx + 1 == len(indices):
        return h5_dataset[min_idx : max_idx + 1][[idx - min_idx for idx in indices]]

    out = np.empty((len(indices),) + shape[1:], dtype=h5_dataset.dtype)
    for i, idx in enumerate(indices):
        out[i] = h5_dataset[idx]
    return out


def fast_resize_rgb(rgb_np: np.ndarray, size: Tuple[int, int] = DEFAULT_IMAGE_SIZE) -> np.ndarray:
    """Resizes a batch of RGB images (N, H, W, C) using OpenCV."""
    if rgb_np.shape[1:3] == size:
        return rgb_np
    N, H, W, C = rgb_np.shape
    resized = np.empty((N, size[0], size[1], C), dtype=rgb_np.dtype)
    for i in range(N):
        resized[i] = cv2.resize(rgb_np[i], (size[1], size[0]), interpolation=cv2.INTER_LINEAR)
    return resized

# ==============================================================================
# 2. Abstract Base Class & Dataset Readers
# ==============================================================================
class MultiViewDatasetABC(Dataset, ABC):
    """Abstract Base Class defining the contract for multiview datasets.

    Subclasses must implement:
        __len__() -> int
        __getitem__(index: int) -> dict
            Expected keys in returned dict:
                - 'rgb': (K, C, H, W) torch.Tensor (uint8 [0, 255] or float32 [0, 1])
                - 'K': (K, 3, 3) torch.Tensor (camera intrinsics)
                - 'pose' or 'c2w': (K, 4, 4) torch.Tensor (camera-to-world matrices)
            Optional keys:
                - 'target_rgb': (C, H, W) or (T, C, H, W) torch.Tensor
                - 'target_K': (3, 3) or (T, 3, 3) torch.Tensor
                - 'target_pose': (4, 4) or (T, 4, 4) torch.Tensor
                - 'ref_rgb': (K_ref, C, H, W) torch.Tensor
                - 'ref_K': (K_ref, 3, 3) torch.Tensor
                - 'ref_pose': (K_ref, 4, 4) torch.Tensor
                - 'dataset_name': str
    """

    @abstractmethod
    def __len__(self) -> int:
        pass

    @abstractmethod
    def __getitem__(self, index: int) -> Dict[str, Any]:
        pass


class BaseH5Reader:
    """Base reader for HDF5 multiview sequences."""

    def __init__(
        self,
        file_path: Union[str, Path],
        image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    ):
        self.file_path = str(file_path)
        self.image_size = image_size
        self.h5_file = None
        self.keys_cache: Dict[str, Any] = {}

    def _get_file(self):
        if self.h5_file is None:
            self.h5_file = h5py.File(self.file_path, "r", swmr=True)
        return self.h5_file

    def get_keys(self, group: Optional[str] = None) -> List[str]:
        f = self._get_file()
        grp = f if group is None else f[group]
        cache_key = "/" if group is None else group
        if cache_key not in self.keys_cache:
            self.keys_cache[cache_key] = list(grp.keys())
        return self.keys_cache[cache_key]

    def process_rgb_K(
        self, rgb: np.ndarray, K: np.ndarray
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Standardizes image resolution, datatypes, and adjusts intrinsics."""
        if rgb.dtype != np.uint8:
            rgb = (rgb * 255).astype(np.uint8)

        old_h, old_w = rgb.shape[1], rgb.shape[2]
        new_h, new_w = self.image_size

        if (old_h, old_w) != (new_h, new_w):
            rgb = fast_resize_rgb(rgb, (new_h, new_w))
            K = np.array([adjust_intrinsics_resize(k, old_h, old_w, new_h, new_w) for k in K])

        rgb_t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(0, 3, 1, 2)
        K_t = torch.from_numpy(np.ascontiguousarray(K)).float()
        return rgb_t, K_t

    def close(self):
        if self.h5_file is not None:
            try:
                self.h5_file.close()
            except Exception:
                pass
            self.h5_file = None


class DL3DVReader(BaseH5Reader):
    """Reader for DL3DV format HDF5 files."""

    def __init__(
        self,
        file_path: Union[str, Path],
        image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
        window_size: int = DEFAULT_WINDOW_SIZE,
        view_sampling: str = "stratified",
    ):
        super().__init__(file_path, image_size=image_size)
        self.window_size = window_size
        self.view_sampling = view_sampling

    def sample(self, num_refs: int, num_targets: int = 1) -> Dict[str, torch.Tensor]:
        """Return distinct views with the targets first, then the context."""
        if num_refs < 1 or num_targets < 1:
            raise ValueError("num_refs and num_targets must both be positive")
        num_views = num_refs + num_targets
        _validate_view_sampling(self.view_sampling, self.window_size, num_views)
        f = self._get_file()
        total_frames = f["rgb"].shape[0]
        if total_frames < num_views:
            raise ValueError(f"{self.file_path}: need {num_views} frames, found {total_frames}")
        indices = _sample_view_indices(num_views, total_frames, self.view_sampling, self.window_size)

        rgb = read_h5_indices(f["rgb"], indices)
        K = read_h5_indices(f["intrinsics"], indices)
        ext = ensure_4x4(read_h5_indices(f["extrinsics"], indices))

        rgb_t, K_t = self.process_rgb_K(rgb, K)
        return {"rgb": rgb_t, "K": K_t, "pose": torch.from_numpy(ext).float()}


# Alias DL3VReader for backwards compatibility
DL3VReader = DL3DVReader


# ==============================================================================
# 3. Synthetic Multi-View Dataset
# ==============================================================================
class SyntheticMultiViewDataset(MultiViewDatasetABC):
    """Generates synthetic multi-view data with orbiting cameras and 3D colored primitives.

    Used for testing, standalone benchmarking, and quick verification without needing
    external HDF5 files.
    """

    def __init__(
        self,
        num_samples: int = 1000,
        num_views: int = 4,
        image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
        radius: float = 2.2,
        seed: Optional[int] = None,
        split: str = "train",
        normalize_extrinsics: bool = True,
    ):
        super().__init__()
        self.num_samples = num_samples
        self.num_views = max(2, num_views)
        self.image_size = image_size
        self.radius = radius
        self.seed = seed if seed is not None else (0 if split == "train" else 42)
        self.split = split
        self.normalize_extrinsics = normalize_extrinsics

    def __len__(self) -> int:
        return self.num_samples

    def _render_scene(
        self, sample_idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        H, W = self.image_size
        K_views = self.num_views
        rng = np.random.RandomState((self.seed + sample_idx) % (2**31))

        # Standard pinhole intrinsics
        fx = fy = float(W)
        cx = W / 2.0
        cy = H / 2.0
        K = torch.tensor(
            [
                [fx, 0.0, cx],
                [0.0, fy, cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        ).unsqueeze(0).repeat(K_views, 1, 1)

        # 3D Scene primitives: 3-5 spheres with random colors and positions
        num_spheres = 3
        centers = []
        radii = []
        colors = []
        for _ in range(num_spheres):
            centers.append(
                torch.tensor(
                    [
                        rng.uniform(-0.4, 0.4),
                        rng.uniform(-0.3, 0.3),
                        rng.uniform(-0.3, 0.3),
                    ],
                    dtype=torch.float32,
                )
            )
            radii.append(float(rng.uniform(0.25, 0.45)))
            colors.append(
                torch.tensor(
                    [
                        rng.uniform(60, 240),
                        rng.uniform(60, 240),
                        rng.uniform(60, 240),
                    ],
                    dtype=torch.float32,
                )
            )

        light_dir = F.normalize(torch.tensor([0.5, 1.0, 1.0], dtype=torch.float32), dim=0)

        # Orbiting camera poses on sphere of radius self.radius
        poses = []
        base_azimuth = rng.uniform(0.0, 2.0 * math.pi)
        for i in range(K_views):
            azimuth = base_azimuth + 2.0 * math.pi * (i / K_views) + float(rng.uniform(-0.1, 0.1))
            elevation = float(rng.uniform(-0.35, 0.35))
            cam_pos = torch.tensor(
                [
                    self.radius * math.cos(elevation) * math.sin(azimuth),
                    -self.radius * math.sin(elevation),
                    self.radius * math.cos(elevation) * math.cos(azimuth),
                ],
                dtype=torch.float32,
            )

            target = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
            up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32)

            z = F.normalize(target - cam_pos, dim=0)  # camera forward
            x = F.normalize(torch.linalg.cross(z, up), dim=0)  # camera right
            y = torch.linalg.cross(z, x)  # camera down

            c2w = torch.eye(4, dtype=torch.float32)
            c2w[:3, 0] = x
            c2w[:3, 1] = y
            c2w[:3, 2] = z
            c2w[:3, 3] = cam_pos
            poses.append(c2w)

        poses = torch.stack(poses, dim=0)  # (K_views, 4, 4)

        # Vectorized ray-sphere intersection rendering
        ys = torch.linspace(0.5, H - 0.5, H, dtype=torch.float32)
        xs = torch.linspace(0.5, W - 0.5, W, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

        dirs_cam = torch.stack(
            [
                (grid_x - cx) / fx,
                (grid_y - cy) / fy,
                torch.ones_like(grid_x),
            ],
            dim=-1,
        )  # (H, W, 3)

        images = []
        for v in range(K_views):
            R = poses[v, :3, :3]
            t = poses[v, :3, 3]
            dirs_world = F.normalize(dirs_cam @ R.T, dim=-1)  # (H, W, 3)
            origin = t.unsqueeze(0).unsqueeze(0).expand(H, W, 3)

            closest_depth = torch.full((H, W), float("inf"))
            # Textured / gradient background
            bg_grad = (grid_y / H).unsqueeze(-1) * 35.0 + 25.0
            pixel_color = bg_grad.repeat(1, 1, 3)

            for c, r, col in zip(centers, radii, colors):
                oc = origin - c
                b = (dirs_world * oc).sum(dim=-1)
                c_val = (oc * oc).sum(dim=-1) - (r * r)
                disc = b * b - c_val
                mask = disc > 0
                sqrt_disc = torch.sqrt(torch.relu(disc))
                d1 = -b - sqrt_disc
                hit = mask & (d1 > 0) & (d1 < closest_depth)
                if hit.any():
                    closest_depth = torch.where(hit, d1, closest_depth)
                    hit_pos = origin + d1.unsqueeze(-1) * dirs_world
                    normal = F.normalize(hit_pos - c, dim=-1)
                    shading = (
                        torch.clamp((normal * light_dir).sum(dim=-1, keepdim=True), min=0.0)
                        * 0.7
                        + 0.3
                    )
                    pixel_color = torch.where(hit.unsqueeze(-1), col * shading, pixel_color)

            img = pixel_color.clamp(0, 255).to(torch.uint8).permute(2, 0, 1)  # (3, H, W)
            images.append(img)

        images = torch.stack(images, dim=0)  # (K_views, 3, H, W)
        return images, K, poses

    def __getitem__(self, index: int) -> Dict[str, Any]:
        images, K, poses = self._render_scene(index)

        # Pose normalization relative to first reference view (view 1)
        if self.normalize_extrinsics and images.shape[0] > 1:
            ref0_inv = torch.linalg.inv(poses[1])
            norm_poses = ref0_inv @ poses
            translations = norm_poses[:, :3, 3]
            max_dist = torch.max(torch.linalg.norm(translations, dim=-1))
            if max_dist > 1e-6:
                norm_poses[:, :3, 3] = norm_poses[:, :3, 3] * (1.35 / max_dist)
            poses = norm_poses

        target_rgb = images[0]
        target_K = K[0]
        target_pose = poses[0]
        ref_rgb = images[1:]
        ref_K = K[1:]
        ref_pose = poses[1:]

        return {
            "rgb": images,
            "K": K,
            "pose": poses,
            "c2w": poses,
            "target_rgb": target_rgb,
            "target_K": target_K,
            "target_pose": target_pose,
            "ref_rgb": ref_rgb,
            "ref_K": ref_K,
            "ref_pose": ref_pose,
            "dataset_name": "synthetic",
        }


# ==============================================================================
# 4. DL3DV Stream Dataset
# ==============================================================================
class DL3DVDataset(IterableDataset):
    """Iterable dataset streaming multiview samples from DL3DV HDF5 files."""

    def __init__(
        self,
        dirs: List[Union[str, Path]],
        image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
        max_k: int = 4,
        k_strategy: str = "linear",
        split: str = "train",
        val_split_ratio: float = 0.2,
        train_fraction: float = 1.0,
        normalize_extrinsics: bool = True,
        window_size: int = DEFAULT_WINDOW_SIZE,
        view_sampling: str = "stratified",
        num_targets: int = 1,
    ):
        super().__init__()
        if max_k < 1 or num_targets < 1:
            raise ValueError("max_k and num_targets must both be positive")
        if k_strategy not in CONTEXT_COUNT_STRATEGIES:
            raise ValueError(f"Unknown context count strategy: {k_strategy}")
        _validate_view_sampling(view_sampling, window_size, max_k + num_targets)
        self.image_size = image_size
        self.max_k = max_k
        self.k_strategy = k_strategy
        self.normalize_extrinsics = normalize_extrinsics
        self.window_size = window_size
        self.view_sampling = view_sampling
        self.num_targets = num_targets

        valid_extensions = {".h5", ".hdf5", ".hdf"}
        files = []
        for d in dirs:
            dir_path = Path(d)
            if dir_path.exists() and dir_path.is_dir():
                found_files = sorted(
                    [
                        str(p)
                        for p in dir_path.rglob("*")
                        if p.suffix.lower() in valid_extensions
                    ]
                )
                files.extend(found_files)

        if not files:
            raise FileNotFoundError(f"No valid H5 files found in directories: {dirs}")

        # Deterministic train/val partition
        random.Random(0).shuffle(files)
        total_files = len(files)
        split_idx = max(1, int(total_files * (1.0 - val_split_ratio)))
        if split == "train":
            split_files = files[:split_idx]
            if train_fraction < 1.0:
                n_keep = max(1, int(len(split_files) * train_fraction))
                split_files = split_files[:n_keep]
            print(
                f"  [DL3DV] train files: {len(split_files)}/{total_files} "
                f"(train_fraction={train_fraction})"
            )
        elif split == "val":
            split_files = files[split_idx:]
            print(f"  [DL3DV] val files: {len(split_files)}/{total_files}")
        else:
            split_files = files

        if not split_files:
            raise ValueError(f"No files allocated for split: {split}")

        self.files = split_files

    def __iter__(self):
        cv2.setNumThreads(0)
        torch.set_num_threads(1)

        seed = torch.initial_seed() + int(os.environ.get("RANK", "0")) * 2**32
        random.seed(seed)

        available_files = list(self.files)
        reader = None
        try:
            while available_files:
                file_index = random.randrange(len(available_files))
                file_path = available_files[file_index]
                if reader is None or reader.file_path != file_path:
                    if reader is not None:
                        reader.close()
                    reader = DL3DVReader(file_path, self.image_size, self.window_size, self.view_sampling)

                total_frames = reader._get_file()["rgb"].shape[0]
                if total_frames < self.max_k + self.num_targets:
                    available_files[file_index] = available_files[-1]
                    available_files.pop()
                    continue

                k = get_k_distribution(self.k_strategy, self.max_k)
                data = reader.sample(num_refs=k, num_targets=self.num_targets)
                first_ref = self.num_targets

                poses = data["pose"]
                if self.normalize_extrinsics and poses.shape[0] > 1:
                    ref0_inv = torch.linalg.inv(poses[first_ref])
                    poses = ref0_inv @ poses
                    translations = poses[:, :3, 3]
                    dists = torch.linalg.norm(translations, dim=-1)
                    max_dist = torch.max(dists)
                    if max_dist > 1e-6:
                        poses[:, :3, 3] *= 1.35 / max_dist
                data["pose"] = poses

                yield {
                    "dataset_name": "dl3dv",
                    "rgb": data["rgb"],
                    "K": data["K"],
                    "pose": data["pose"],
                    "c2w": data["pose"],
                    "ref_rgb": data["rgb"][first_ref:],
                    "target_rgb": data["rgb"][:first_ref],
                    "ref_K": data["K"][first_ref:],
                    "target_K": data["K"][:first_ref],
                    "ref_pose": data["pose"][first_ref:],
                    "target_pose": data["pose"][:first_ref],
                }
            raise ValueError(f"No DL3DV scenes have at least {self.max_k + self.num_targets} frames")
        finally:
            if reader is not None:
                reader.close()


# Alias MixtureDataset for backwards compatibility
MixtureDataset = DL3DVDataset


# ==============================================================================
# 5. Collate Function
# ==============================================================================
def dynamic_k_collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collates a list of multiview dictionaries into a padded batch.

    Supports variable context counts and a fixed number of targets per batch.
    """
    B = len(batch)

    ref_rgbs = []
    ref_Ks = []
    ref_poses = []
    target_rgbs = []
    target_Ks = []
    target_poses = []
    dataset_names = []

    for item in batch:
        dataset_names.append(item.get("dataset_name", "dl3dv"))

        if "ref_rgb" in item and "target_rgb" in item:
            ref_rgbs.append(item["ref_rgb"])
            ref_Ks.append(item["ref_K"])
            ref_poses.append(item["ref_pose"])
            single_target = item["target_rgb"].ndim == 3
            target_rgbs.append(item["target_rgb"].unsqueeze(0) if single_target else item["target_rgb"])
            target_Ks.append(item["target_K"].unsqueeze(0) if single_target else item["target_K"])
            target_poses.append(item["target_pose"].unsqueeze(0) if single_target else item["target_pose"])
        elif "rgb" in item:
            rgb = item["rgb"]
            K = item["K"]
            pose = item.get("pose", item.get("c2w"))
            target_rgbs.append(rgb[:1])
            target_Ks.append(K[:1])
            target_poses.append(pose[:1])
            ref_rgbs.append(rgb[1:])
            ref_Ks.append(K[1:])
            ref_poses.append(pose[1:])
        else:
            raise KeyError(f"Batch item missing required keys: {list(item.keys())}")

    max_k = max([r.shape[0] for r in ref_rgbs])
    _, C, H, W = ref_rgbs[0].shape

    target_rgb = torch.stack(target_rgbs)
    target_K = torch.stack(target_Ks)
    target_pose = torch.stack(target_poses)

    ref_rgb = torch.zeros((B, max_k, C, H, W), dtype=target_rgb.dtype)
    ref_K = torch.zeros((B, max_k, 3, 3), dtype=torch.float32)
    ref_pose = torch.zeros((B, max_k, 4, 4), dtype=torch.float32)
    ref_mask = torch.zeros((B, max_k), dtype=torch.bool)

    for b in range(B):
        k = ref_rgbs[b].shape[0]
        ref_rgb[b, :k] = ref_rgbs[b]
        ref_K[b, :k] = ref_Ks[b]
        ref_pose[b, :k] = ref_poses[b]
        ref_mask[b, :k] = True

    assert ref_mask.any(dim=1).all(), "Batch contains an item with zero valid reference views"

    return {
        "dataset_name": dataset_names,
        "target_rgb": target_rgb,
        "ref_rgb": ref_rgb,
        "target_K": target_K,
        "ref_K": ref_K,
        "target_pose": target_pose,
        "ref_pose": ref_pose,
        "ref_mask": ref_mask,
    }


# ==============================================================================
# 6. Lightning DataModule
# ==============================================================================
class MultiViewDataModule(pl.LightningDataModule):
    """PyTorch Lightning DataModule for multiview training and evaluation.

    Supports DL3DV HDF5 files or an explicit synthetic smoke-test dataset.
    """

    def __init__(
        self,
        data_dir: Optional[Union[str, Path]] = None,
        config: Optional[dict] = None,
        batch_size: int = 8,
        num_workers: Optional[int] = None,
        image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
        max_k: int = 4,
        val_split_ratio: float = 0.2,
        k_strategy: str = "linear",
        train_fraction: float = 1.0,
        use_synthetic: bool = False,
        synthetic_samples: int = 1000,
        view_sampling: str = "stratified",
        window_size: int = DEFAULT_WINDOW_SIZE,
        num_targets: int = 1,
    ):
        super().__init__()
        self.data_dir = data_dir or DEFAULT_DL3DV_DIR
        self.config = config
        self.batch_size = batch_size
        self.num_workers = num_workers if num_workers is not None else get_optimal_workers()
        self.image_size = image_size
        self.max_k = max_k
        self.val_split_ratio = val_split_ratio
        self.k_strategy = k_strategy
        self.train_fraction = train_fraction
        self.use_synthetic = use_synthetic
        self.synthetic_samples = synthetic_samples
        self.view_sampling = view_sampling
        self.window_size = window_size
        self.num_targets = num_targets
        self.train_dataset = None
        self.val_dataset = None

    def _resolve_dl3dv_dirs(self) -> List[str]:
        if self.config is not None:
            dirs = []
            for k, v in self.config.items():
                if isinstance(v, dict) and "dirs" in v:
                    dirs.extend(v["dirs"])
            if dirs:
                return dirs

        if self.data_dir:
            return [str(self.data_dir)]
        return []

    def setup(self, stage: Optional[str] = None):
        if self.use_synthetic:
            if self.num_targets != 1:
                raise ValueError("Synthetic training requires num_targets=1")
            self.train_dataset = SyntheticMultiViewDataset(
                num_samples=self.synthetic_samples,
                num_views=self.max_k + 1,
                image_size=self.image_size,
                split="train",
            )
            self.val_dataset = SyntheticMultiViewDataset(
                num_samples=max(10, self.synthetic_samples // 5),
                num_views=self.max_k + 1,
                image_size=self.image_size,
                split="val",
            )
        else:
            dirs = self._resolve_dl3dv_dirs()
            self.train_dataset = DL3DVDataset(
                dirs=dirs,
                image_size=self.image_size,
                max_k=self.max_k,
                k_strategy=self.k_strategy,
                split="train",
                val_split_ratio=self.val_split_ratio,
                train_fraction=self.train_fraction,
                view_sampling=self.view_sampling,
                window_size=self.window_size,
                num_targets=self.num_targets,
            )
            self.val_dataset = DL3DVDataset(
                dirs=dirs,
                image_size=self.image_size,
                max_k=self.max_k,
                k_strategy=self.k_strategy,
                split="val",
                val_split_ratio=self.val_split_ratio,
                view_sampling=self.view_sampling,
                window_size=self.window_size,
                num_targets=self.num_targets,
            )

    def train_dataloader(self):
        is_iterable = isinstance(self.train_dataset, IterableDataset)
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            collate_fn=dynamic_k_collate,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=(self.num_workers > 0),
            shuffle=(not is_iterable),
        )

    def val_dataloader(self):
        is_iterable = isinstance(self.val_dataset, IterableDataset)
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=max(0, self.num_workers // 2),
            collate_fn=dynamic_k_collate,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=(self.num_workers // 2 > 0),
            shuffle=False,
        )


# Alias MixtureDataModule for backwards compatibility
MixtureDataModule = MultiViewDataModule


# ==============================================================================
# 7. Execution Entry Point
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test and benchmark MultiView loaders")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=get_optimal_workers())
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--max_k", type=int, default=4)
    parser.add_argument("--dl3dv_dir", type=str, default=DEFAULT_DL3DV_DIR)
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic dataset")
    args = parser.parse_args()

    dm = MultiViewDataModule(
        data_dir=args.dl3dv_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=(args.image_size, args.image_size),
        max_k=args.max_k,
        use_synthetic=args.synthetic,
    )
    dm.setup()
    loader = dm.train_dataloader()
    batch = next(iter(loader))
    print(f"Collate test successful! Batch keys: {list(batch.keys())}")
    print(f"  target_rgb shape: {batch['target_rgb'].shape}")
    print(f"  ref_rgb shape:    {batch['ref_rgb'].shape}")
    print(f"  ref_mask shape:   {batch['ref_mask'].shape}")
