import argparse
import os
import numpy as np
import cv2
import pandas as pd
from pathlib import Path

def generate_synthetic_pair(idx, output_dir, arch="DRAM"):
    search_img = np.zeros((1000, 1000), dtype=np.uint8)
    
    # Draw simple periodic grid
    for i in range(0, 1000, 50):
        cv2.line(search_img, (i, 0), (i, 1000), 50, 1)
        cv2.line(search_img, (0, i), (1000, i), 50, 1)
        
    # Add noise
    noise = np.random.normal(0, 15, (1000, 1000))
    search_img = np.clip(search_img + noise, 0, 255).astype(np.uint8)

    # Define a random target location
    tx, ty = np.random.randint(200, 800), np.random.randint(200, 800)
    
    # Draw a unique landmark
    if arch == "DRAM":
        cv2.circle(search_img, (tx, ty), 20, 255, 3)
    else: # FinFET
        cv2.rectangle(search_img, (tx-20, ty-20), (tx+20, ty+20), 255, 3)

    # Create the reference image (clean, landmark in center)
    ref_img = np.zeros((1000, 1000), dtype=np.uint8)
    for i in range(0, 1000, 50):
        cv2.line(ref_img, (i, 0), (i, 1000), 50, 1)
        cv2.line(ref_img, (0, i), (1000, i), 50, 1)
        
    if arch == "DRAM":
        cv2.circle(ref_img, (500, 500), 20, 255, 3)
    else:
        cv2.rectangle(ref_img, (480, 480), (520, 520), 255, 3)

    fname = f"sample_{idx:05d}.png"
    cv2.imwrite(str(output_dir / "search" / fname), search_img)
    cv2.imwrite(str(output_dir / "reference" / fname), ref_img)
    
    return fname, tx, ty

def main():
    parser = argparse.ArgumentParser(description="Generate Synthetic SEM Image Pairs")
    parser.add_argument("--arch", type=str, default="DRAM", choices=["DRAM", "FinFET"], help="Architecture style")
    parser.add_argument("--num_pairs", type=int, default=10, help="Number of pairs to generate")
    parser.add_argument("--output_dir", type=str, default="./synthetic_dataset", help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    (out_dir / "search").mkdir(parents=True, exist_ok=True)
    (out_dir / "reference").mkdir(parents=True, exist_ok=True)

    records = []
    for i in range(args.num_pairs):
        fname, tx, ty = generate_synthetic_pair(i, out_dir, args.arch)
        records.append({"filename": fname, "target_center_x": tx, "target_center_y": ty})

    pd.DataFrame(records).to_csv(out_dir / "labels.csv", index=False)
    print(f"Generated {args.num_pairs} synthetic pairs in {out_dir}")

if __name__ == "__main__":
    main()