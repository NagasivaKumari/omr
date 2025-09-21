import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

def augment_image(image, output_dir, base_name):
    """Apply augmentations to a single image and save the results."""
    augmentations = {
        "flip_h": lambda img: cv2.flip(img, 1),
        "flip_v": lambda img: cv2.flip(img, 0),
        "rotate_90": lambda img: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
        "rotate_180": lambda img: cv2.rotate(img, cv2.ROTATE_180),
        "rotate_270": lambda img: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE),
        "brightness": lambda img: cv2.convertScaleAbs(img, alpha=1.2, beta=30),
        "contrast": lambda img: cv2.convertScaleAbs(img, alpha=1.5, beta=0),
        "gaussian_blur": lambda img: cv2.GaussianBlur(img, (5, 5), 0),
    }

    for aug_name, aug_func in augmentations.items():
        augmented_image = aug_func(image)
        output_path = output_dir / f"{base_name}_{aug_name}.jpg"
        cv2.imwrite(str(output_path), augmented_image)

def augment_dataset(input_dir, output_dir):
    """Augment all images in the input directory and save to the output directory."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for image_file in tqdm(list(input_dir.glob("*.jpeg"))):
        image = cv2.imread(str(image_file))
        if image is None:
            print(f"Warning: Could not read {image_file}")
            continue

        base_name = image_file.stem
        augment_image(image, output_dir, base_name)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Augment dataset images.")
    parser.add_argument("--input_dir", type=str, required=True, help="Path to the input directory containing images.")
    parser.add_argument("--output_dir", type=str, required=True, help="Path to the output directory for augmented images.")

    args = parser.parse_args()
    augment_dataset(args.input_dir, args.output_dir)