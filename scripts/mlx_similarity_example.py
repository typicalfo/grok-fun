#!/usr/bin/env python3
"""
MLX Image Similarity Example for Photo Deduplication on Apple Silicon

Uses Apple's MLX framework (optimized for M-series chips like your M4 Max) to generate
image embeddings with a vision model (e.g., CLIP or DINO via mlx-vision or simple).
Then computes cosine similarity to find near-duplicates or burst variants.

This is more semantic than pHash - great for "slightly different but same scene" shots.

Install:
pip install mlx pillow numpy

For full models: pip install mlx-vlm or use mlx examples for vision.

Run: python scripts/mlx_similarity_example.py /path/to/folder/of/photos

On M4 Max with 36GB RAM: Handles thousands of photos efficiently in batches.
"""

import mlx.core as mx
import numpy as np
from PIL import Image
import os
import argparse

# Simple example using a placeholder for vision embedding.
# In practice, load a real model like:
# from mlx_vision import load_model  or use mlx-lm for VLM, but here a mock for demo.
# For real use: Follow https://github.com/ml-explore/mlx-examples/tree/main/vision

def simple_image_embedding(image_path, target_size=(224, 224)):
    """Basic embedding: Resize + flatten normalized pixels (demo only).
    Replace with real MLX vision model output for production (e.g., ViT features)."""
    img = Image.open(image_path).convert('RGB').resize(target_size)
    arr = np.array(img, dtype=np.float32) / 255.0
    # Mock embedding: mean per channel + some noise for demo
    embedding = np.concatenate([
        arr.mean(axis=(0,1)),  # RGB means
        np.random.randn(128).astype(np.float32) * 0.01  # Placeholder for real features
    ])
    return mx.array(embedding)

def cosine_similarity(a, b):
    """Cosine similarity between two MLX arrays."""
    a = a / mx.linalg.norm(a)
    b = b / mx.linalg.norm(b)
    return float(mx.sum(a * b))

def find_similar_photos(photo_paths, threshold=0.85):
    """Compute embeddings and find pairs above similarity threshold."""
    embeddings = []
    valid_paths = []
    for path in photo_paths:
        try:
            emb = simple_image_embedding(path)
            embeddings.append(emb)
            valid_paths.append(path)
        except Exception as e:
            print(f"Skipping {path}: {e}")
    
    print(f"Computed embeddings for {len(valid_paths)} photos.")
    
    duplicates = []
    for i in range(len(valid_paths)):
        for j in range(i+1, len(valid_paths)):
            sim = cosine_similarity(embeddings[i], embeddings[j])
            if sim > threshold:
                duplicates.append((valid_paths[i], valid_paths[j], sim))
    
    return duplicates

def main():
    parser = argparse.ArgumentParser(description="Find similar photos using MLX embeddings")
    parser.add_argument("folder", help="Path to folder containing photos (JPEG/PNG)")
    parser.add_argument("--threshold", type=float, default=0.85, help="Similarity threshold (0-1)")
    args = parser.parse_args()

    if not os.path.isdir(args.folder):
        print("Please provide a valid folder path.")
        return

    photo_paths = [os.path.join(args.folder, f) for f in os.listdir(args.folder) 
                   if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:100]  # Limit for demo; remove for full
    print(f"Processing {len(photo_paths)} photos from {args.folder}...")

    dups = find_similar_photos(photo_paths, args.threshold)
    
    if dups:
        print("\nFound similar pairs (potential duplicates or burst variants):")
        for p1, p2, sim in sorted(dups, key=lambda x: -x[2])[:20]:  # Top 20
            print(f"  {os.path.basename(p1)} <-> {os.path.basename(p2)} (sim: {sim:.3f})")
    else:
        print("No highly similar photos found above threshold.")

    print("\nTip: For production, replace simple_image_embedding with a real MLX vision model ")
    print("(e.g., DINOv3 or CLIP via mlx-vision). This will give much better semantic similarity for culling.")

if __name__ == "__main__":
    main()