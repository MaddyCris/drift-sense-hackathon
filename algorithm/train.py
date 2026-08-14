"""
Training script for the Siamese Correlation Network.
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import Adam
from PIL import Image
from torchvision.transforms import functional as TF
from tqdm import tqdm
from scipy.ndimage import maximum_filter

from config import *
from model import SiameseCorrelationNet

def make_gaussian_heatmap(center_x, center_y, size=HEATMAP_SIZE, sigma=GAUSSIAN_SIGMA, amplitude=GAUSSIAN_AMPLITUDE):
    heatmap = np.zeros((size, size), dtype=np.float32)
    radius = int(sigma * 5)
    x0, x1 = max(0, int(center_x) - radius), min(size, int(center_x) + radius)
    y0, y1 = max(0, int(center_y) - radius), min(size, int(center_y) + radius)
    if x1 <= x0 or y1 <= y0: return heatmap
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    g = amplitude * np.exp(-((xs - center_x) ** 2 + (ys - center_y) ** 2) / (2.0 * sigma ** 2))
    heatmap[y0:y1, x0:x1] = g
    return heatmap

def load_image(path, as_gray=True):
    img = Image.open(str(path))
    if as_gray: img = img.convert("L")
    return np.asarray(img, dtype=np.float32) / 255.0

def downscale_reference(ref_img, target=REFERENCE_DOWNSCALE):
    pil = Image.fromarray((ref_img * 255).astype(np.uint8))
    pil = pil.resize((target, target), Image.LANCZOS)
    return np.asarray(pil, dtype=np.float32) / 255.0

class DriftSenseDataset(Dataset):
    def __init__(self, labels_csv=LABELS_CSV, augment=True):
        self.df = pd.read_csv(labels_csv)
        self.scale_factor = 10.0
        self.augment = augment
        
    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        ref_x, ref_y = float(row['reference_x_in_search']), float(row['reference_y_in_search'])
        target_x_ref, target_y_ref = float(row['target_x_in_reference']), float(row['target_y_in_reference'])
        
        cx = ref_x + (target_x_ref / self.scale_factor)
        cy = ref_y + (target_y_ref / self.scale_factor)
        sample_id = str(row['filename']).replace('.png', '')

        search_img = load_image(SEARCH_DIR / f"{sample_id}.png")
        ref_img = load_image(REFERENCE_DIR / f"{sample_id}.png")
        ref_small = downscale_reference(ref_img)
        heatmap = make_gaussian_heatmap(cx, cy)

        search_t = torch.from_numpy(search_img).unsqueeze(0)
        ref_t = torch.from_numpy(ref_small).unsqueeze(0)
        heat_t = torch.from_numpy(heatmap).unsqueeze(0)

        if self.augment:
            s_angle = float(np.random.uniform(-3, 3))
            s_scale = float(np.random.uniform(0.9, 1.1))
            search_t = TF.affine(search_t, angle=s_angle, translate=[0, 0], scale=s_scale, shear=0, interpolation=TF.InterpolationMode.BILINEAR)
            heat_t = TF.affine(heat_t, angle=s_angle, translate=[0, 0], scale=s_scale, shear=0, interpolation=TF.InterpolationMode.NEAREST)
            
            r_angle = float(np.random.uniform(-3, 3))
            r_scale = float(np.random.uniform(0.9, 1.1))
            ref_t = TF.affine(ref_t, angle=r_angle, translate=[0, 0], scale=r_scale, shear=0, interpolation=TF.InterpolationMode.BILINEAR)

        return {"search": search_t, "reference": ref_t, "heatmap": heat_t}

class WeightedMSELoss(nn.Module):
    def __init__(self, alpha=LOSS_ALPHA):
        super().__init__()
        self.alpha = alpha
    def forward(self, pred, target):
        weight = 1.0 + self.alpha * target
        return (weight * (pred - target) ** 2).mean()

def main():
    device = torch.device(DEVICE)
    print(f"Device : {device}\nCSV    : {LABELS_CSV}")
    
    full_ds = DriftSenseDataset()
    print(f"Samples: {len(full_ds)}")
    
    n_val = max(1, int(len(full_ds) * VAL_SPLIT))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=NUM_WORKERS)

    model = SiameseCorrelationNet().to(device)
    print(f"Params : {sum(p.numel() for p in model.parameters()):,}")
    
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = WeightedMSELoss()

    best_val_loss = float("inf")
    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} Train", leave=False):
            search, reference, heatmap = batch["search"].to(device), batch["reference"].to(device), batch["heatmap"].to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(search, reference), heatmap)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        print(f"Epoch {epoch+1}/{NUM_EPOCHS} | Train Loss: {total_loss/n_train:.4f}")
        
        # Save every epoch (or implement validation logic here)
        torch.save({"model_state_dict": model.state_dict()}, CHECKPOINT_DIR / "best_model.pth")

if __name__ == "__main__":
    main()