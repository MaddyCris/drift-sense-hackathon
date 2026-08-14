import os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import cv2
from tqdm.auto import tqdm
from scipy.ndimage import maximum_filter

# 1. Setup Paths
KAGGLE_INPUT = "/kaggle/input"
LABELS_CSV, SEARCH_DIR, REFERENCE_DIR = None, None, None
for root, dirs, files in os.walk(KAGGLE_INPUT):
    if '__MACOSX' in root or '.DS_Store' in root: continue
    if 'labels.csv' in files: LABELS_CSV = os.path.join(root, 'labels.csv')
    if 'search' in os.path.basename(root).lower() and any(f.endswith('.png') for f in files): SEARCH_DIR = root
    if 'reference' in os.path.basename(root).lower() and any(f.endswith('.png') for f in files): REFERENCE_DIR = root

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SCALE_FACTOR = 1000 / 113

# 2. Model Architecture
class ResidualBlock(nn.Module):
    def __init__(self, i, o, s=1):
        super().__init__()
        self.conv1 = nn.Conv2d(i, o, 3, s, 1, bias=False); self.bn1 = nn.BatchNorm2d(o)
        self.conv2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); self.bn2 = nn.BatchNorm2d(o)
        self.downsample = nn.Sequential(nn.Conv2d(i, o, 1, s, bias=False), nn.BatchNorm2d(o)) if s!=1 or i!=o else None
    def forward(self, x):
        idn = x
        out = F.relu(self.bn1(self.conv1(x))); out = self.bn2(self.conv2(out))
        if self.downsample is not None: idn = self.downsample(x)
        return F.relu(out + idn)

class SiameseCorrelationNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(ResidualBlock(1,32,2), ResidualBlock(32,64,2), ResidualBlock(64,128,2))
        self.refine = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 1, 1)
        )
    def forward(self, s, r):
        sf = self.enc(s); rf = self.enc(r)
        B, C, Hs, Ws = sf.shape; _, _, Hr, Wr = rf.shape
        corr = F.conv2d(sf.view(1, B*C, Hs, Ws), rf.view(B, C, Hr, Wr), groups=B).view(B, 1, Hs-Hr+1, Ws-Wr+1)
        return self.refine(corr)

def load_image(path):
    img = Image.open(str(path)).convert("L")
    img_np = np.asarray(img, dtype=np.float32) / 255.0
    img_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply((img_np * 255).astype(np.uint8)).astype(np.float32) / 255.0
    sx = cv2.Sobel(img_clahe, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(img_clahe, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(sx**2 + sy**2)
    mag = mag / (mag.max() + 1e-8)
    return (0.5 * img_clahe + 0.5 * mag).astype(np.float32)

def get_prediction(model, search_img, ref_img):
    s_t = torch.from_numpy(search_img).unsqueeze(0).unsqueeze(0).to(DEVICE)
    r_t = torch.from_numpy(cv2.resize(ref_img, (100, 100), interpolation=cv2.INTER_AREA)).unsqueeze(0).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        hm = torch.sigmoid(model(s_t, r_t)[0, 0]).cpu().numpy()
    
    max_filt = maximum_filter(hm, size=15)
    peak_mask = (hm == max_filt) & (hm > 0.2)
    ys, xs = np.where(peak_mask)
    if len(xs) == 0: return None, None
    
    peaks = [(hm[y, x], x, y) for x, y in zip(xs, ys)]
    peaks.sort(reverse=True)
    best_x, best_y = peaks[0][1], peaks[0][2]
    
    h, w = hm.shape
    if 1 <= best_x < w-1 and 1 <= best_y < h-1:
        c = hm[best_y, best_x]
        dx = 0.5 * (hm[best_y, best_x+1] - hm[best_y, best_x-1]) / (hm[best_y, best_x-1] - 2*c + hm[best_y, best_x+1] + 1e-12)
        dy = 0.5 * (hm[best_y+1, best_x] - hm[best_y-1, best_x]) / (hm[best_y-1, best_x] - 2*c + hm[best_y+1, best_x] + 1e-12)
        if abs(dx) <= 1.0: best_x += dx
        if abs(dy) <= 1.0: best_y += dy
        
    return float(best_x) * SCALE_FACTOR, float(best_y) * SCALE_FACTOR

# 3. Load Model
MODEL_PATH = "/kaggle/input/models/ayushraj36937/best-model-so-far/pytorch/default/1/checkpoints/best_model_ml.pth"
model_s1 = SiameseCorrelationNet().to(DEVICE)
model_s1.load_state_dict(torch.load(MODEL_PATH)["model_state_dict"])
model_s1.eval()

# 4. Smooth Digital Zoom
df_full = pd.read_csv(LABELS_CSV).sample(frac=1, random_state=42).reset_index(drop=True)
test_df = df_full.iloc[10000:13000]
distances = []

print("Running SMOOTH DIGITAL ZOOM...")
for idx, row in tqdm(test_df.iterrows(), total=len(test_df)):
    sid = str(row['filename']).replace('.png', '')
    true_x = float(row['reference_x_in_search']) + (float(row['target_x_in_reference']) / 10.0)
    true_y = float(row['reference_y_in_search']) + (float(row['target_y_in_reference']) / 10.0)
    
    s_img = load_image(os.path.join(SEARCH_DIR, f"{sid}.png"))
    r_img = load_image(os.path.join(REFERENCE_DIR, f"{sid}.png"))
    
    # STAGE 1
    s1_x, s1_y = get_prediction(model_s1, s_img, r_img)
    if s1_x is None: s1_x, s1_y = 500.0, 500.0
    
    # CROP 400x400 & ZOOM
    crop_size = 400
    x0 = int(max(0, min(s1_x - crop_size//2, 1000 - crop_size)))
    y0 = int(max(0, min(s1_y - crop_size//2, 1000 - crop_size)))
    crop_400 = s_img[y0:y0+crop_size, x0:x0+crop_size]
    
    # Resize and apply Gaussian Blur to smooth out digital zoom artifacts
    crop_1000 = cv2.resize(crop_400, (1000, 1000), interpolation=cv2.INTER_CUBIC)
    crop_1000 = cv2.GaussianBlur(crop_1000, (3, 3), 0)
    
    ref_1000 = cv2.resize(r_img, (1000, 1000), interpolation=cv2.INTER_CUBIC)
    ref_1000 = cv2.GaussianBlur(ref_1000, (3, 3), 0)
    
    # STAGE 2
    s2_x_zoom, s2_y_zoom = get_prediction(model_s1, crop_1000, ref_1000)
    
    if s2_x_zoom is not None:
        final_x = x0 + (s2_x_zoom / (1000.0 / crop_size))
        final_y = y0 + (s2_y_zoom / (1000.0 / crop_size))
        
        # Safety Net
        dist_between_s1_s2 = np.hypot(final_x - s1_x, final_y - s1_y)
        if dist_between_s1_s2 > 100.0: 
            final_x = s1_x
            final_y = s1_y
    else:
        final_x = s1_x
        final_y = s1_y
        
    distances.append(np.hypot(final_x - true_x, final_y - true_y))
    
distances = np.array(distances)
print("\n" + "="*50)
print("FINAL SMOOTH ZOOM AVERAGE ERROR:", np.mean(distances), "pixels")
print("Accuracy @ 1px:", np.mean(distances <= 1.0) * 100, "%")
print("Accuracy @ 3px:", np.mean(distances <= 3.0) * 100, "%")
print("Accuracy @ 5px:", np.mean(distances <= 5.0) * 100, "%")
print("Accuracy @ 15px:", np.mean(distances <= 15.0) * 100, "%")
print("Accuracy @ 25px:", np.mean(distances <= 25.0) * 100, "%")
print("="*50)