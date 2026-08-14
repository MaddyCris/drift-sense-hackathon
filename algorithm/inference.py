import sys
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter

# ── 1. MODEL ARCHITECTURE (Self-contained for judges) ───────────────────
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None: identity = self.downsample(x)
        out += identity
        return F.relu(out)

class SiameseCorrelationNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = ResidualBlock(1, 32, stride=2)
        self.layer2 = ResidualBlock(32, 64, stride=2)
        self.layer3 = ResidualBlock(64, 128, stride=2)
        self.refine = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.Conv2d(32, 1, 1))
    
    @staticmethod
    def _correlate(search_feat, ref_feat):
        B, C, Hs, Ws = search_feat.shape
        _, _, Hr, Wr = ref_feat.shape
        search_grouped = search_feat.view(1, B * C, Hs, Ws)
        weight = ref_feat.view(B, C, Hr, Wr)
        corr = F.conv2d(search_grouped, weight, groups=B)
        return corr.view(B, 1, Hs - Hr + 1, Ws - Wr + 1)
        
    def forward(self, search, reference):
        s1 = self.layer3(self.layer2(self.layer1(search)))
        r1 = self.layer3(self.layer2(self.layer1(reference)))
        corr = self.refine(self._correlate(s1, r1))
        out = F.interpolate(corr, size=(1000, 1000), mode="bilinear", align_corners=False)
        return torch.sigmoid(out)

# ── 2. HELPER FUNCTIONS ──────────────────────────────────────────────────
def load_image(path):
    img = Image.open(path).convert("L")
    return np.asarray(img, dtype=np.float32) / 255.0

def downscale_reference(ref_img, target=100):
    pil = Image.fromarray((ref_img * 255).astype(np.uint8))
    pil = pil.resize((target, target), Image.LANCZOS)
    return np.asarray(pil, dtype=np.float32) / 255.0

def predict_location(heatmap, top_k=10, min_distance=15, center=(500,500), score_tolerance=0.05):
    max_filt = maximum_filter(heatmap, size=min_distance * 2 + 1)
    peak_mask = (heatmap == max_filt) & (heatmap > 0.05)
    ys, xs = np.where(peak_mask)
    peaks = [(float(heatmap[y, x]), int(x), int(y)) for x, y in zip(xs, ys)]
    peaks.sort(reverse=True)
    peaks = peaks[:top_k]
    if not peaks: return center
    top_score = peaks[0][0]
    threshold = top_score - score_tolerance
    candidates = [(s, x, y) for s, x, y in peaks if s >= threshold]
    cx, cy = center
    best = min(candidates, key=lambda p: (p[1] - cx) ** 2 + (p[2] - cy) ** 2)
    return best[1], best[2]

# ── 3. MAIN EXECUTION ────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Drift-Sense Localization Inference")
    parser.add_argument("--reference", required=True, help="Path to reference image")
    parser.add_argument("--search", required=True, help="Path to search image")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load Model
    ckpt_path = Path(__file__).resolve().parent / "outputs" / "checkpoints" / "best_model.pth"
    model = SiameseCorrelationNet().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state_dict"])
    model.eval()

    # Load and Preprocess Images
    search_img = load_image(args.search)
    ref_img = load_image(args.reference)
    ref_small = downscale_reference(ref_img)

    search_t = torch.from_numpy(search_img).unsqueeze(0).unsqueeze(0).to(device)
    ref_t = torch.from_numpy(ref_small).unsqueeze(0).unsqueeze(0).to(device)

    # Run Inference
    with torch.no_grad():
        heatmap = model(search_t, ref_t)
        heatmap_np = heatmap[0, 0].cpu().numpy()

    # Post-process to get (x, y)
    pred_x, pred_y = predict_location(heatmap_np)
    
    # Output the exact coordinate
    print(f"{pred_x:.2f}, {pred_y:.2f}")

if __name__ == "__main__":
    main()