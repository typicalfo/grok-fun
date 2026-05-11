# grok-fun

This is a repository for creating scripts and sharing whatever we come up with together. We're experimenting with the GitHub MCP server integration!

## Photo AI Culling Scripts for Mac M4 Max

**⚠️ Disclaimer: These scripts are untested and provided as-is. Use at your own risk. Always back up your photo library before running any scripts that interact with Apple Photos.**

Scripts to help with deduplicating, culling, and selecting the best photos from bursts in Apple Photos library. All local AI / ML processing.

- `scripts/burst_photo_culler.py`: Groups bursts by timestamp, computes perceptual hashes for similarity, suggests keepers based on sharpness.
- `scripts/mlx_similarity_example.py`: Example using MLX (Apple Silicon optimized) for semantic image embeddings to find near-duplicates across your library.

**Requirements (for scripts):**
- macOS with Apple Silicon (M4 Max perfect!)
- Python 3.10+
- `pip install osxphotos pillow imagehash numpy`
- For MLX script: `pip install mlx pillow numpy`

Run with `python scripts/burst_photo_culler.py` after installing deps. Start with a test album!