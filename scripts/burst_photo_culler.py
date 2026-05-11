#!/usr/bin/env python3
"""
Burst Photo Culler for Apple Photos on Mac

Groups photos taken in quick succession (bursts) using timestamps.
Computes perceptual hashes (pHash) to detect near-identical shots.
Scores sharpness using Laplacian variance (requires opencv-python or simple PIL fallback).
Suggests the best shot(s) to keep and flags others for culling.

Usage:
1. pip install osxphotos pillow imagehash opencv-python-headless
2. python scripts/burst_photo_culler.py

It queries your Apple Photos library (read-only, safe).
Add keywords or export keepers as needed (extend the script).

For full AI: Extend with MLX embeddings or Apple Vision aesthetics scores.
"""

import osxphotos
from PIL import Image
import imagehash
import numpy as np
from datetime import datetime, timedelta
import os

try:
    import cv2
    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False
    print("OpenCV not found - using basic PIL sharpness fallback. Install opencv-python for better results.")

def get_sharpness_score(image_path):
    """Compute sharpness score. Higher = sharper."""
    try:
        img = Image.open(image_path).convert('L')  # grayscale
        if HAS_OPENCV:
            arr = np.array(img)
            laplacian = cv2.Laplacian(arr, cv2.CV_64F)
            return laplacian.var()
        else:
            # Simple variance of pixel differences as fallback
            arr = np.array(img, dtype=np.float32)
            return np.var(np.diff(arr))
    except Exception as e:
        return 0.0

def group_bursts(photos, time_threshold_seconds=5):
    """Group photos into bursts if captured within time_threshold_seconds."""
    sorted_photos = sorted(photos, key=lambda p: p.date or datetime.min)
    groups = []
    current_group = []
    last_time = None
    for photo in sorted_photos:
        if photo.date is None:
            continue
        if last_time is None or (photo.date - last_time).total_seconds() <= time_threshold_seconds:
            current_group.append(photo)
        else:
            if current_group:
                groups.append(current_group)
            current_group = [photo]
        last_time = photo.date
    if current_group:
        groups.append(current_group)
    return groups

def main():
    print("Loading Apple Photos library...")
    db = osxphotos.PhotosDB()
    photos = db.photos()  # All photos; for large library use keywords or albums filter
    print(f"Found {len(photos)} photos in library.")

    print("Grouping into potential bursts...")
    burst_groups = group_bursts(photos, time_threshold_seconds=8)  # Adjust for your shooting style
    print(f"Found {len(burst_groups)} potential burst groups.")

    for i, group in enumerate(burst_groups):
        if len(group) < 2:
            continue  # Skip singles
        print(f"\n--- Burst Group {i+1} ({len(group)} shots) ---")
        scores = []
        for photo in group:
            path = photo.path  # Original file path
            if not path or not os.path.exists(path):
                continue
            phash = imagehash.phash(Image.open(path))
            sharpness = get_sharpness_score(path)
            scores.append({
                'photo': photo,
                'phash': str(phash),
                'sharpness': sharpness,
                'path': path
            })

        if not scores:
            continue

        # Sort by sharpness descending (best first)
        scores.sort(key=lambda x: x['sharpness'], reverse=True)
        best = scores[0]
        print(f"Best candidate: {best['path']} (sharpness: {best['sharpness']:.2f})")
        print(f"  Suggested: Keep this one. Others in group are similar (check phash similarity).")

        # Simple dedup within group: if phash very close, flag as dupe
        for s in scores[1:]:
            # Hamming distance for phash
            dist = imagehash.hex_to_hash(best['phash']) - imagehash.hex_to_hash(s['phash'])
            if dist < 5:  # Very similar
                print(f"  -> Likely duplicate of best: {s['path']} (distance: {dist})")

    print("\nDone! Review suggestions above. Extend script to add 'AI_KEEP' keyword via osxphotos or export best shots.")

if __name__ == "__main__":
    main()