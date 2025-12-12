#!/usr/bin/env python
import os
from pathlib import Path

from PIL import Image
import torch
from facenet_pytorch import MTCNN

# --- Paths ---
DATA_ROOT = Path(".")  # you are in /fm/Projects/hfs-detector/data
INPUT_ROOT = DATA_ROOT / "patient-dataset"
OUTPUT_ROOT = DATA_ROOT / "patient-dataset-224"

IMAGE_SIZE = 224  # final square size

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Use MTCNN only for detection (no resizing/standardization)
mtcnn = MTCNN(
    keep_all=False,       # only largest face
    device=device
)

def process_image(in_path: Path, out_path: Path):
    # Skip if not image
    if in_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        img = Image.open(in_path).convert("RGB")
    except Exception as e:
        print(f"[ERROR] Cannot open {in_path}: {e}")
        return

    # --- 1) Detect face bounding box on original image ---
    with torch.no_grad():
        boxes, probs = mtcnn.detect(img)

    if boxes is None or len(boxes) == 0:
        print(f"[WARN] No face found in {in_path}")
        return

    # Take the most confident face (first one)
    box = boxes[0]  # [x1, y1, x2, y2]
    x1, y1, x2, y2 = box

    # --- 2) Add some margin around the box ---
    margin_ratio = 0.3  # 30% extra context
    w = x2 - x1
    h = y2 - y1

    x1 = int(max(0, x1 - margin_ratio * w))
    y1 = int(max(0, y1 - margin_ratio * h))
    x2 = int(min(img.width,  x2 + margin_ratio * w))
    y2 = int(min(img.height, y2 + margin_ratio * h))

    # --- 3) Crop and resize to 224x224 (square) ---
    face_crop = img.crop((x1, y1, x2, y2))
    face_crop = face_crop.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)

    # --- 4) Save as normal JPEG (no normalization) ---
    face_crop.save(out_path, format="JPEG")
    print(f"[OK] {in_path} -> {out_path}")

def main():
    print(f"Reading from: {INPUT_ROOT}")
    print(f"Saving cropped faces to: {OUTPUT_ROOT}")

    for in_path in INPUT_ROOT.rglob("*.jpg"):
        rel = in_path.relative_to(INPUT_ROOT)
        out_path = OUTPUT_ROOT / rel
        process_image(in_path, out_path)

if __name__ == "__main__":
    main()
