import os
import json
import argparse
import h5py
import numpy as np
from PIL import Image
from pathlib import Path
from multiprocessing import Pool, cpu_count
from functools import partial
from tqdm import tqdm

def get_transforms(matrix):
    """
    Inverts a Camera-to-World pose to get World-to-Camera extrinsics.
    Expects 4x4 numpy array.
    """
    return np.linalg.inv(matrix)


def frame_path(seq_path, relative_path):
    downsampled = seq_path / relative_path.replace("images/", "images_8/", 1)
    return downsampled if downsampled.is_file() else seq_path / relative_path


def process_sequence(seq_path, output_dir, stride=1, target_size=(256, 256)):
    """
    Worker function to process a single sequence.
    """
    seq_path = Path(seq_path)
    output_dir = Path(output_dir)
    
    # 1. Determine Output Filename
    seq_name = seq_path.name
    final_h5_path = output_dir / f"{seq_name}.h5"
    temp_h5_path = output_dir / f"{seq_name}.h5.tmp"

    # 2. Idempotency Check (Skip if exists)
    if final_h5_path.exists():
        return f"Skipped {seq_name} (Already exists)"

    try:
        # 3. Load JSON Metadata
        json_path = seq_path / "transforms.json"
        if not json_path.exists():
            return f"Error: No transforms.json in {seq_name}"

        with open(json_path, 'r') as f:
            meta = json.load(f)

        # 4. Load Frames and Sort
        frames = meta['frames']
        frames.sort(key=lambda x: x['file_path'])
        
        # --- NEW: Apply Temporal Stride ---
        frames = frames[::stride]

        if not frames:
            return f"Error: No frames left after stride {stride} in {seq_name}"
        
        # 5. Determine Actual Image Resolution & Scaling Factor
        # We open the first image to see what resolution we are actually working with.
        first_frame_path = frame_path(seq_path, frames[0]['file_path'])

        with Image.open(first_frame_path) as tmp_img:
            real_w, real_h = tmp_img.size

        # Calculate scale factor between Metadata (JSON) and Actual Image (Disk)
        meta_w, meta_h = meta['w'], meta['h']
        scale_x = real_w / meta_w
        scale_y = real_h / meta_h

        # 6. Recalculate Intrinsics for the Actual Image Resolution
        fl_x = meta['fl_x'] * scale_x
        fl_y = meta['fl_y'] * scale_y
        cx = meta['cx'] * scale_x
        cy = meta['cy'] * scale_y

        # 7. Calculate Center Crop on Actual Dimensions
        min_dim = min(real_w, real_h)
        crop_left = (real_w - min_dim) / 2
        crop_top = (real_h - min_dim) / 2
        
        # 8. Calculate Resize Scaling for Intrinsics
        # We are resizing the Cropped Image -> Target Size
        resize_scale = target_size[0] / min_dim 
        
        # Final Intrinsics Math
        final_fl_x = fl_x * resize_scale
        final_fl_y = fl_y * resize_scale
        # Principal point shifts due to crop, then scales due to resize
        final_cx = (cx - crop_left) * resize_scale
        final_cy = (cy - crop_top) * resize_scale

        # Construct Intrinsic Matrix
        K = np.eye(3, dtype=np.float32)
        K[0, 0] = final_fl_x
        K[1, 1] = final_fl_y
        K[0, 2] = final_cx
        K[1, 2] = final_cy

        # 9. Handle Applied Transform (Global Rotation) - Fix for 3x4 matrices
        applied_transform = np.eye(4)
        if "applied_transform" in meta:
            at = np.array(meta["applied_transform"])
            if at.shape == (3, 4):
                bottom_row = np.array([[0, 0, 0, 1]], dtype=at.dtype)
                at = np.vstack([at, bottom_row])
            applied_transform = at

        # 10. Process All Frames
        num_frames = len(frames)
        rgb_data = np.zeros((num_frames, target_size[1], target_size[0], 3), dtype=np.float32)
        extrinsics_data = np.zeros((num_frames, 4, 4), dtype=np.float32)

        for idx, frame_meta in enumerate(frames):
            img_path = frame_path(seq_path, frame_meta['file_path'])
            
            # Image Processing
            with Image.open(img_path) as img:
                img = img.convert('RGB')
                
                # Crop using the calculated REAL coordinates
                img = img.crop((
                    crop_left, 
                    crop_top, 
                    crop_left + min_dim, 
                    crop_top + min_dim
                ))
                
                img = img.resize(target_size, resample=Image.LANCZOS)
                rgb_data[idx] = np.array(img).astype(np.float32) / 255.0

            # Pose Processing
            c2w = np.array(frame_meta['transform_matrix'])
            c2w = applied_transform @ c2w
            w2c = get_transforms(c2w)
            extrinsics_data[idx] = w2c

        # 11. Atomic Write
        with h5py.File(temp_h5_path, 'w') as hf:
            hf.create_dataset('rgb', data=rgb_data, compression='lzf')
            hf.create_dataset('extrinsics', data=extrinsics_data)
            hf.create_dataset('intrinsics', data=K)
            
            if 'k1' in meta:
                dist_coeffs = np.array([
                    meta.get('k1', 0), meta.get('k2', 0), 
                    meta.get('p1', 0), meta.get('p2', 0)
                ], dtype=np.float32)
                hf.create_dataset('distortion', data=dist_coeffs)

        # 12. Atomic Rename
        os.rename(temp_h5_path, final_h5_path)

        return None

    except Exception as e:
        if temp_h5_path.exists():
            os.remove(temp_h5_path)
        return f"Failed {seq_name}: {str(e)}"

def main():
    parser = argparse.ArgumentParser(description="Process DL3V dataset to HDF5")
    parser.add_argument("--root_dir", type=str, required=True, help="Path containing sequence folders")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to save HDF5 files")
    parser.add_argument("--workers", type=int, default=cpu_count(), help="Number of parallel workers")
    parser.add_argument("--stride", type=int, default=2, help="Keep every Nth frame (default: 2).")
    args = parser.parse_args()
    if args.stride < 1 or args.workers < 1:
        parser.error("--stride and --workers must be positive")

    root_dir = Path(args.root_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Scanning for sequences...")
    sequences = [p.parent for p in root_dir.rglob("transforms.json")]
    
    if not sequences:
        parser.exit(1, f"No sequences found in {root_dir}. Looked for 'transforms.json'.\n")

    print(f"Found {len(sequences)} sequences. Processing with {args.workers} workers, stride {args.stride}...")

    worker_func = partial(process_sequence, output_dir=output_dir, stride=args.stride, target_size=(256, 256))

    with Pool(args.workers) as pool:
        results = list(tqdm(pool.imap_unordered(worker_func, sequences), total=len(sequences)))

    errors = [r for r in results if r is not None and not r.startswith("Skipped")]
    skips = [r for r in results if r is not None and r.startswith("Skipped")]

    if skips:
        print(f"\nSkipped {len(skips)} existing files.")
    
    if errors:
        print(f"\nCompleted with {len(errors)} errors:")
        for err in errors:
            print(err)
        return 1
    else:
        print("\nAll processing completed successfully.")

if __name__ == "__main__":
    raise SystemExit(main())