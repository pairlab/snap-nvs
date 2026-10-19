<h1 align="center">Less Decoder is More Encoder:<br>Geometric Representation Learning from Novel View Synthesis</h1>

<p align="center">
  Keerthi Kaashyap · Dennis Anthony · Akshay Krishnan · Nhi Ngoc Nguyen ·<br>
  Jeremy Collins · James Hays · Shreyas Kousik · Animesh Garg
</p>

<p align="center"><b>NeurIPS 2026</b></p>

<p align="center">
  <a href="https://arxiv.org/pdf/2610.03717"><img alt="Paper" src="https://img.shields.io/badge/Paper-arXiv-B31B1B"></a>
  <a href="https://snap-nvs.github.io/"><img alt="Project Website" src="https://img.shields.io/badge/Project-Website-0366D6"></a>
  <a href="https://huggingface.co/Arbitrary-2912/snap-nvs"><img alt="Weights on Hugging Face" src="https://img.shields.io/badge/Weights-Hugging%20Face-FFD21E"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-2EA043"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#results">Results</a> ·
  <a href="#pretrained-weights">Weights</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#inference">Inference</a> ·
  <a href="#train-on-dl3dv">Training</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="assets/architecture.jpg" alt="SNAP architecture: a multi-view encoder maps context frames to a scene latent Z; during training, a PRoPE cross-attention patch predictor decodes Z at a target camera into the target view's featurizer features." width="100%">
</p>

---

## Overview

**SNAP** is the official PyTorch implementation of the paper. It is a self-supervised encoder–decoder for novel view synthesis in feature space: instead of reconstructing RGB pixels, it predicts the target view's frozen patch features. After training, the decoder is discarded and the frozen encoder is evaluated on visual localization, pose estimation, point correspondence, depth estimation, and robot manipulation.

The figure shows the paper configuration. The encoder uses 2D RoPE and does not use camera parameters; only the decoder is conditioned on context and target cameras. The optional PRoPE encoder is a separate configuration.

<details>
<summary>Module map</summary>

```text
Reference images
      |
      v
+---------------------------------------------------------------+
| SNAPEncoder: frozen 2D backbone -> input projection           |
|              -> multiview transformer (2D RoPE)               |
+---------------------------------------------------------------+
      |
      | Multiview spatial tokens
      v
+---------------------------------------------------------------+
| SNAPDecoder: local PRoPE cross-attention (RF = 1 x 1)         | <-- Reference poses + intrinsics
|                                                               | <-- Target poses + intrinsics
+---------------------------------------------------------------+
      |
      v
Predicted target-view features
```

</details>

This repository provides encoder inference and DL3DV training. Checkpoints are hosted on [Hugging Face](https://huggingface.co/Arbitrary-2912/snap-nvs); downstream evaluation pipelines are not included.

---

## Results

### Geometric transfer

Frozen-encoder transfer with lightweight task heads (paper Tables 1–3):

| Task | Dataset | Metric | SNAP |
|---|---|---|---|
| Point correspondence | RealEstate10K | PCK@10 px ↑ | 36.29 |
| Visual localization | RealEstate10K | AUC@20° ↑ | 26.41 |
| Relative pose | DL3DV | AUC@20° ↑ | 49.31 |
| Relative depth | Hypersim | AbsRel ↓ | 0.71 |
| Relative depth | 7Scenes | AbsRel ↓ | 0.93 |

### Inference efficiency

Encoder forward pass versus number of input views V (paper Table 9). All encoders were benchmarked under identical conditions: bfloat16, one forward call per measurement, NVIDIA RTX PRO 6000 Blackwell GPU. Parameter counts include the image backbone.

| Encoder | Params (M) | Metric | V=1 | V=2 | V=4 | V=8 | V=10 | V=20 | V=50 | V=100 |
|---|---|---|---|---|---|---|---|---|---|---|
| Muskie | 303.10 | Time (ms) ↓ | 12 | 13 | 13 | 16 | 16 | 25 | 67 | 180 |
| | | Memory (GB) ↓ | 0.59 | 0.61 | 0.64 | 0.67 | 0.70 | 0.81 | 1.16 | 1.73 |
| VGGT | 909.11 | Time (ms) ↓ | 60 | 55 | 41 | 71 | 89 | 123 | 294 | 712 |
| | | Memory (GB) ↓ | 2.18 | 2.20 | 2.22 | 2.27 | 2.29 | 2.42 | 2.79 | 3.41 |
| **SNAP** | **233.38** | Time (ms) ↓ | 20 | 23 | 23 | 22 | 22 | 30 | 85 | 245 |
| | | Memory (GB) ↓ | 0.45 | 0.46 | 0.49 | 0.49 | 0.51 | 0.57 | 0.74 | 1.03 |

---

## Pretrained weights

| Checkpoint | Training data | Backbone | Image size |
|---|---|---|---|
| [`snap_dl3dv_dinov3-vitb.pt`](https://huggingface.co/Arbitrary-2912/snap-nvs/blob/main/snap_dl3dv_dinov3-vitb.pt) | DL3DV | DINOv3 ViT-B/16 | 256 × 256 |

The weights are gated. Accept the access conditions on the [model page](https://huggingface.co/Arbitrary-2912/snap-nvs) while logged in to Hugging Face; requests are approved automatically. Then authenticate and download the checkpoint:

```bash
hf auth login
hf download Arbitrary-2912/snap-nvs snap_dl3dv_dinov3-vitb.pt --local-dir ./checkpoints
```

The SNAP-trained encoder and input projection weights are released under the MIT License; the bundled DINOv3 backbone weights remain subject to the [DINOv3 License](https://huggingface.co/Arbitrary-2912/snap-nvs/blob/main/DINOv3-LICENSE.md). See the [model card](https://huggingface.co/Arbitrary-2912/snap-nvs) for checkpoint details. The code in this repository is released under the [MIT License](LICENSE).

---

## Installation

Use Python 3.10 or newer with `venv` and `pip`. Installation needs package index access or a local mirror.

```bash
git clone https://github.com/pairlab/snap-nvs.git
cd snap-nvs
./scripts/setup.sh
```

`setup.sh` installs the package in a repository-local `.venv`. To choose a different interpreter, run `PYTHON=python3.11 ./scripts/setup.sh`. The launch scripts use `.venv` automatically unless you set `PYTHON`. Activate it to run Python or the dataset tools directly:

```bash
source .venv/bin/activate
```

<details>
<summary>CUDA wheels and Conda setup</summary>

For GPU training, use the [PyTorch installation selector](https://pytorch.org/get-started/locally/) to pick a compatible `torch` and `torchvision` build. Install it into `.venv` before running `setup.sh`:

```bash
python3 -m venv .venv
# Replace cu126 with the wheel index recommended for your system.
.venv/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
./scripts/setup.sh
```

Alternatively, use the provided Conda environment instead of `.venv`:

```bash
conda env create -f environment.yml
conda activate snap-nvs
export PYTHON="$(command -v python)"
```

</details>

## Quickstart: Offline CPU inference

```bash
./scripts/inference.sh --synthetic --device cpu --output_path ./synthetic_features.pt
```

This uses a randomly initialized toy encoder and needs no checkpoint or backbone download. It writes `tokens` and `id_tokens`, each with shape `(1, 4, 64, 256)`, for four synthetic 128 × 128 views.

---

## Inference

`rope2d` ignores camera parameters, but the Python API and CLI still require pose and intrinsics tensors. Identity matrices work in this mode. For `prope`, supply camera-to-world poses and intrinsics in pixels, adjusted for any image resize.

The default `dino` backbone is [timm's DINOv3 ViT-B/16](https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m). Both trained inference and training require the selected backbone weights in the local cache or access to download them.

### Python API

```python
import torch
from snap.model import build_snap_encoder

device = "cuda" if torch.cuda.is_available() else "cpu"
encoder = build_snap_encoder(
    ckpt_path=None,  # Random transformer weights; loads the pretrained backbone.
    image_size=256,
    rope_mode="rope2d",
    device=device,
)

# Synthetic inputs to illustrate the API and output shape.
B, K = 1, 4
rgb = torch.randint(0, 256, (B, K, 3, 256, 256), dtype=torch.uint8)

c2w = torch.eye(4).expand(B, K, 4, 4)
K_mat = torch.eye(3).expand(B, K, 3, 3)

with torch.inference_mode():
    tokens = encoder(rgb.to(device), c2w.to(device), K_mat.to(device), return_per_view=True)
print(tokens.shape)  # torch.Size([1, 4, 256, 1024])
```

### Pretrained checkpoint

To load the [released weights](#pretrained-weights) instead, pass the downloaded checkpoint:

```python
encoder = build_snap_encoder(
    ckpt_path="./checkpoints/snap_dl3dv_dinov3-vitb.pt",
    image_size=256,
    rope_mode="rope2d",
    device=device,
)
```

The defaults (`dino` backbone, 256 × 256 images, `rope2d`, 16 attention heads) match `snap_dl3dv_dinov3-vitb.pt`, so no other arguments are needed.

### Checkpoint CLI

To extract features from a saved tensor batch with a trained checkpoint:

```bash
./scripts/inference.sh \
    --ckpt ./checkpoints/snap_dl3dv_dinov3-vitb.pt \
    --input_path ./views.pt \
    --output_path ./extracted_features.pt \
    --image_size 256 \
    --featurizer dino \
    --device cuda
```

Create `views.pt` with `torch.save` using the same batched tensors as the Python API:

```python
torch.save({"images": rgb.cpu(), "c2w": c2w.cpu(), "k": K_mat.cpu()}, "views.pt")
```

`views.pt` must contain `images` shaped `(B, V, 3, H, W)` (`uint8` in `[0, 255]` or float in `[0, 1]`), float `c2w` shaped `(B, V, 4, 4)`, and float `k` shaped `(B, V, 3, 3)`. Resize images to `--image_size`, a positive multiple of 16.

Set `--output_path` to a file in an existing directory. The output contains a CPU tensor `tokens` shaped `(B, V, P, D)`. Match `--featurizer`, `--image_size`, `--rope_mode`, and `--num_heads` to the checkpoint's training configuration; the defaults match `snap_dl3dv_dinov3-vitb.pt`. Checkpoints must contain backbone, projection, and encoder weights. Without `--ckpt`, the transformer is randomly initialized. See `./scripts/inference.sh --help` for all options.

---

## Train on DL3DV

The release trains on DL3DV using PyTorch Lightning and `torchrun`. This workflow illustrates the release CLI; it is not a recipe for reproducing the paper's experiments. Run the dataset commands from the repository root with the Python environment activated.

### 1. Download images and camera poses

1. Request access to [DL3DV-ALL-480P](https://huggingface.co/datasets/DL3DV/DL3DV-ALL-480P) on Hugging Face. See the [official DL3DV download guide](https://github.com/DL3DV-10K/Dataset#dataset-download) for other resolutions and storage requirements.
2. Install the download helpers and log in to the Hugging Face account with dataset access:

   ```bash
   python -m pip install huggingface_hub pandas tqdm
   hf auth login
   ```

3. Download the `images+poses` files, not raw video:

   ```bash
   python snap/dataset/dl3dv/download.py \
       --odir ./data/dl3dv_raw --subset 1K --resolution 480P --file_type images+poses
   ```

   `1K` selects the first batch, not the entire dataset. For a small trial, pass `--hash SCENE_HASH` from the [official scene index](https://github.com/DL3DV-10K/Dataset/blob/main/cache/DL3DV-valid.csv) and repeat for at least two distinct scenes. `--hash` overrides `--subset`; the CLI still requires `--subset`. The downloader unpacks archives into the output directory.

### 2. Convert to HDF5

Point preprocessing at the extracted download root. Each scene must have a `transforms.json` and the image files it references, or their downsampled `images_8/` equivalents.

```bash
python snap/dataset/dl3dv/process.py \
    --root_dir ./data/dl3dv_raw --output_dir ./data/dl3dv --workers 4 --stride 2
```

This writes one `.h5` per scene with center-cropped 256 × 256 RGB frames, pixel `intrinsics`, and world-to-camera `extrinsics` in the release DL3DV format. `--stride 2` retains every other frame; set it to `1` to keep all frames. Existing `.h5` files are skipped, so use a new output directory when changing the stride.

If you reuse the HDF5 data for `prope` inference, invert `extrinsics` before saving them as `c2w` in `views.pt`.

Use at least two scenes for the deterministic train/validation split, with at least one scene per split retaining `--max_k + --num_targets` frames after preprocessing.

### 3. Train

Pass the HDF5 directory from step 2 to the trainer:

```bash
./scripts/train.sh --dl3dv_dir ./data/dl3dv --run_dir ./runs/snap_dl3dv \
    --batch_size 4 --view_sampling fixed_window --window_size 16 --no_wandb
```

For four GPUs, prefix the command with `NUM_GPUS=4`; `--batch_size` is per GPU. The default launcher uses one process. Select visible GPUs with `CUDA_VISIBLE_DEVICES`. W&B logging is enabled by default; authenticate it or pass `--no_wandb`. Use a separate `--run_dir` for each experiment because training resumes from `state.json`.

### View sampling

Targets are held out from the context. Views are sampled without replacement from a single scene in both training and validation:

| `--view_sampling` | How views are selected |
|---|---|
| `stratified` (default) | Choose a random contiguous window; draw one view per temporal bin to spread the views across it. |
| `fixed_window` | Choose a random contiguous window; draw all views uniformly from it. |
| `full_sequence` | Draw all views uniformly from the entire stored sequence. Ignores `--window_size`. |

`--window_size` defaults to 16 stored frames (after preprocessing stride). Windowed strategies use the full scene if it is shorter than the requested window and require `--window_size` to cover `--max_k + --num_targets`. Scenes with fewer than that many views are skipped for all strategies.

`--num_targets` defaults to 1. `--max_k` defaults to 4 context views; `--k_strategy linear` (default) chooses a count from 1 to K with probability proportional to the count, `uniform` weights all counts equally, and `full` always uses K. For example, to draw four context views and four targets at random from each full sequence:

```bash
./scripts/train.sh --dl3dv_dir ./data/dl3dv --run_dir ./runs/snap_full_sequence \
    --batch_size 4 --view_sampling full_sequence --k_strategy full --max_k 4 \
    --num_targets 4 --no_wandb
```

For loader integrations, `dynamic_k_collate` batches targets as `(B, T, ...)`, including when `T=1`, and pads the context dimension with a boolean `ref_mask`.

Run `./scripts/train.sh --help` for other training options.

<details>
<summary>CPU training smoke test</summary>

This example uses synthetic data and runs one training and one validation batch. It still needs pretrained ResNet weights, either cached or downloaded. Pick a fresh run directory to avoid resuming an earlier run.

```bash
NUM_GPUS=1 ./scripts/train.sh --synthetic --accelerator cpu --precision 32-true \
    --batch_size 1 --max_epochs 1 --featurizer resnet \
    --encoder_num_layers 1 --decoder_num_layers 1 --max_k 2 --num_workers 0 \
    --limit_train_batches 1 --limit_val_batches 1 \
    --run_dir ./runs/synthetic_smoke --no_compile --no_wandb
```

</details>

---

## Other datasets

The release trainer does not read RE10K or CO3Dv2.

### RealEstate10K (RE10K)

We used the preprocessed RE10K from [pixelSplat](https://github.com/dcharatan/pixelsplat#acquiring-datasets), which no longer hosts the full download. The [original RealEstate10K project](https://google.github.io/realestate10k/) and [pixelSplat conversion tools](https://github.com/dcharatan/real_estate_10k_tools) are starting points, not verified replacements for that copy.

### CO3Dv2

Use the [official CO3Dv2 downloader](https://github.com/facebookresearch/co3d#download-the-dataset) from its default branch, not `v1`:

```bash
python -m pip install requests tqdm
mkdir -p ./data/co3dv2
git clone https://github.com/facebookresearch/co3d.git ./data/co3d-tools
python ./data/co3d-tools/co3d/download_dataset.py \
    --download_folder ./data/co3dv2 --single_sequence_subset
```

The subset is about 8.9 GB. Omit `--single_sequence_subset` for the full dataset (about 5.5 TB of archives, plus space for extraction).

---

## Citation

```bibtex
@misc{snap2026,
  title  = {Less Decoder is More Encoder: Geometric Representation
             Learning from Novel View Synthesis},
  author = {Keerthi Kaashyap and Dennis Anthony and Akshay Krishnan and
             Nhi Ngoc Nguyen and Jeremy Collins and James Hays and
             Shreyas Kousik and Animesh Garg},
  year   = {2026},
  note   = {NeurIPS 2026}
}
```

## License

The code is released under the [MIT License](LICENSE). Pretrained weights are covered by the licenses listed in [Pretrained weights](#pretrained-weights).
