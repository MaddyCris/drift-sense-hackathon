import argparse
import os
import sys
import types
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import cv2
from scipy.ndimage import maximum_filter

# ==========================================
# 1. PYTORCH 2.4+ CHECKPOINT BUG PATCH
# ==========================================
# This fixes the `module 'torch' has no attribute '_utils'` error when loading
# older PyTorch checkpoints in newer environments (like Kaggle/Colab).
try:
    import torch._utils
    torch._utils = torch._utils
except Exception:
    pass

if not hasattr(torch, '_utils'):
    utils_mod = types.ModuleType('torch._utils')
    sys.modules['torch._utils'] = utils_mod
    torch._utils = utils_mod
    
if not hasattr(torch._utils, '_element_size'):
    torch._utils._element_size = lambda dt: torch.tensor([], dtype=dt).element_size()
    
if not hasattr(torch._utils, '_rebuild_tensor_v2'):
    torch._utils._rebuild_tensor_v2 = torch.Tensor._make_subclass

# ==========================================
# 2. MODEL ARCHITECTURE
# ==========================================
class ResidualBlock(nn.Module):
    def __init__(self, i, o, s=1):
        super().__init__()
        self.conv1 = nn.Conv2d(i, o, 3, s, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(o)
        self.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(o)
        self.downsample = nn.Sequential(
            nn.Conv2d(i, o, 1, s, bias=False), 
            nn.BatchNorm2d(o)
        ) if s != 1 or i != o else None
        
    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return F.relu(out + identity)

class SiameseCorrelationNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(
            ResidualBlock(1, 32, 2), 
            ResidualBlock(32, 64, 2), 
            ResidualBlock(64, 128, 2)
        )
        self.refine = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 1, 1)
        )
        
    def forward(self, s, r):
        sf = self.enc(s)
        rf = self.enc(r)
        B, C, Hs, Ws = sf.shape
        _, _, Hr, Wr = rf.shape
        corr = F.conv2d(
            sf.view(1, B * C, Hs, Ws), 
            rf.view(B, C, Hr, Wr), 
            groups=B
        ).view(B, 1, Hs - Hr + 1, Ws - Wr + 1)
        return self.refine(corr)

# ==========================================
# 3. PREPROCESSING & PREDICTION
# ==========================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SCALE_FACTOR = 1000 / 113

def apply_preprocessing(img_np):
    """Applies CLAHE and Sobel Edge Detection to mimic SEM physics."""
    img_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(
        (img_np * 255).astype(np.uint8)
    ).astype(np.float32) / 255.0
    
    sx = cv2.Sobel(img_clahe, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(img_clahe, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(sx**2 + sy**2)
    mag = mag / (mag.max() + 1e-8)
    return (0.5 * img_clahe + 0.5 * mag).astype(np.float32)

def get_prediction_optimized(model, search_img, ref_img):
    """Runs the model and applies 2D Intensity-Weighted Centroid sub-pixel refinement."""
    s_t = torch.from_numpy(search_img).unsqueeze(0).unsqueeze(0).to(DEVICE)
    r_t = torch.from_numpy(cv2.resize(ref_img, (100, 100), interpolation=cv2.INTER_AREA)).unsqueeze(0).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        hm = torch.sigmoid(model(s_t, r_t)[0, 0]).cpu().numpy()
    
    max_filt = maximum_filter(hm, size=15)
    peak_mask = (hm == max_filt) & (hm > 0.2)
    ys, xs = np.where(peak_mask)
    
    if len(xs) == 0:
        return None, None
    
    peaks = [(hm[y, x], x, y) for x, y in zip(xs, ys)]
    peaks.sort(reverse=True)
    best_x, best_y = peaks[0][1], peaks[0][2]
    
    h, w = hm.shape
    if 2 <= best_x < w-2 and 2 <= best_y < h-2:
        patch = hm[best_y-2:best_y+3, best_x-2:best_x+3]
        total = np.sum(patch)
        if total > 0:
            xs_grid, ys_grid = np.meshgrid(np.arange(-2, 3), np.arange(-2, 3))
            dx = np.sum(xs_grid * patch) / (total + 1e-8)
            dy = np.sum(ys_grid * patch) / (total + 1e-8)
            best_x += dx
            best_y += dy
        
    return float(best_x) * SCALE_FACTOR, float(best_y) * SCALE_FACTOR

def predict_location(search_path, ref_path, model_path):
    """Two-Stage Coarse-to-Fine Digital Zoom Pipeline."""
    # 1. Load Model
    model = SiameseCorrelationNet().to(DEVICE)
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 2. Load RAW images
    s_raw = np.asarray(Image.open(search_path).convert("L"), dtype=np.float32) / 255.0
    r_raw = np.asarray(Image.open(ref_path).convert("L"), dtype=np.float32) / 255.0

    # 3. Stage 1 (Global Localization)
    s_img_proc = apply_preprocessing(s_raw)
    r_img_proc = apply_preprocessing(r_raw)
    s1_x, s1_y = get_prediction_optimized(model, s_img_proc, r_img_proc)
    
    if s1_x is None:
        s1_x, s1_y = 500.0, 500.0

    # 4. Stage 2 (Digital Zoom Refinement)
    crop_size = 400
    x0 = int(max(0, min(s1_x - crop_size//2, 1000 - crop_size)))
    y0 = int(max(0, min(s1_y - crop_size//2, 1000 - crop_size)))
    crop_400_raw = s_raw[y0:y0+crop_size, x0:x0+crop_size]

    # Digitally zoom the crop to 1000x1000
    crop_1000_raw = cv2.resize(crop_400_raw, (1000, 1000), interpolation=cv2.INTER_LANCZOS4)
    ref_1000_raw = cv2.resize(r_raw, (1000, 1000), interpolation=cv2.INTER_LANCZOS4)

    # Preprocess the zoomed images
    crop_1000_proc = apply_preprocessing(crop_1000_raw)
    ref_1000_proc = apply_preprocessing(ref_1000_raw)

    # Run Stage 2 prediction
    s2_x_zoom, s2_y_zoom = get_prediction_optimized(model, crop_1000_proc, ref_1000_proc)

    # 5. Map back to global coordinates and apply Safety Net
    if s2_x_zoom is not None:
        final_x = x0 + (s2_x_zoom / (1000.0 / crop_size))
        final_y = y0 + (s2_y_zoom / (1000.0 / crop_size))
        
        # Safety Net: If Stage 2 hallucinates a false positive > 100px away, revert to Stage 1
        if np.hypot(final_x - s1_x, final_y - s1_y) > 100.0: 
            final_x, final_y = s1_x, s1_y
    else:
        final_x, final_y = s1_x, s1_y

    return final_x, final_y

# ==========================================
# 4. ENTRY POINT
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Drift-Sense Navigation-Error Recovery Inference")
    parser.add_argument("--reference", type=str, required=True, help="Path to the reference image")
    parser.add_argument("--search", type=str, required=True, help="Path to the search image")
    parser.add_argument("--weights", type=str, default="./weights/best_model_ml.pth", help="Path to model weights")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.weights):
        print(f"Error: Model weights not found at {args.weights}")
        sys.exit(1)
        
    if not os.path.exists(args.reference):
        print(f"Error: Reference image not found at {args.reference}")
        sys.exit(1)
        
    if not os.path.exists(args.search):
        print(f"Error: Search image not found at {args.search}")
        sys.exit(1)
        
    pred_x, pred_y = predict_location(args.search, args.reference, args.weights)
    
    print(f"\n=========================================")
    print(f"Predicted Center (x, y): ({pred_x:.2f}, {pred_y:.2f})")
    print(f"=========================================")