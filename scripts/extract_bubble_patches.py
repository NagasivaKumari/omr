"""Extract bubble patches from sample images for labeling and training.

Usage:
    python scripts/extract_bubble_patches.py --input-dir "Set A/Set A" --output-dir data/training/patches
"""
import os
import argparse
import cv2
import json
import sys
import os
# Ensure workspace root is on sys.path so we can import `src`
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.image_processor import ImageProcessor
from src.bubble_detector import BubbleDetector


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', required=True)
    parser.add_argument('--output-dir', default='data/training/patches')
    parser.add_argument('--max-per-image', type=int, default=500)
    args = parser.parse_args()

    ensure_dir(args.output_dir)
    meta = []

    ip = ImageProcessor()
    bd = BubbleDetector()

    files = [f for f in os.listdir(args.input_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    files.sort()

    idx = 0
    for fname in files:
        path = os.path.join(args.input_dir, fname)
        img = cv2.imread(path)
        if img is None:
            continue

        proc, metrics = ip.process_image(img)
        gray = proc if len(proc.shape) == 2 else cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)

        bubbles = bd.detect_bubbles(gray)
        bubbles = bd.classify_bubbles(bubbles)

        for b_i, b in enumerate(bubbles[: args.max_per_image]):
            region = b.get('region')
            if region is None or region.size == 0:
                continue

            patch_name = f"patch_{idx:06d}.png"
            out_path = os.path.join(args.output_dir, patch_name)
            cv2.imwrite(out_path, region)

            meta.append({
                'patch': out_path,
                'source_image': path,
                'center': b.get('center'),
                'is_marked_rule': bool(b.get('is_marked', False)),
            })
            idx += 1

    # Write metadata
    with open(os.path.join(args.output_dir, 'metadata.json'), 'w') as fh:
        json.dump(meta, fh, indent=2)

    print(f"Wrote {idx} patches to {args.output_dir}")


if __name__ == '__main__':
    main()
