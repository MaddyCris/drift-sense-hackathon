import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

# ==========================================
# 1. CONFIGURATION
# ==========================================
SEARCH_SIZE = 1000
REFERENCE_SIZE = 1000
PHYSICAL_SCALE = 10
REFERENCE_IN_SEARCH = REFERENCE_SIZE // PHYSICAL_SCALE # 100x100

# ==========================================
# 2. NOISE & DISTORTION MODELS
# ==========================================
RADIOMETRIC_EFFECTS = ("shot_noise", "detector_noise", "charging_streaks", "speckle", "salt_pepper", "vignette", "gamma", "scanlines")

class SearchEffects:
    def __init__(self, rng, strength=1.0):
        effect_count = 2
        active = set(rng.choice(RADIOMETRIC_EFFECTS, size=effect_count, replace=False).tolist())
        active.add("detector_noise")
        
        self.difficulty_stage = "train"
        self.active_noise_effects = "|".join(sorted(active))
        self.beam_spot_size_nm = float(rng.uniform(2.0, 4.5 + 5.5 * strength))
        self.astigmatism_ratio = float(rng.uniform(0.85, 1.0 + 0.8 * strength))
        self.dose_search = float(rng.uniform(160, 1400))
        self.detector_noise_sigma = float(rng.uniform(0.6, 5.0 * strength))
        self.shear_amplitude_px = float(rng.uniform(0.0, 2.2 * strength))
        self.drift_jitter_px = float(rng.uniform(0.0, 1.3 * strength))
        self.charging_streak_count = int(rng.integers(0, 1 + int(6 * strength))) if "charging_streaks" in active else 0
        self.charging_streak_intensity = float(rng.uniform(2.0, 18.0 * strength)) if "charging_streaks" in active else 0.0
        self.speckle_sigma = float(rng.uniform(0.01, 0.16 * strength)) if "speckle" in active else 0.0
        self.salt_pepper_probability = float(rng.uniform(0.0002, 0.009 * strength)) if "salt_pepper" in active else 0.0
        self.vignette_strength = float(rng.uniform(0.03, 0.42 * strength)) if "vignette" in active else 0.0
        self.gamma = float(rng.uniform(0.82, 1.18)) if "gamma" in active else 1.0
        self.barrel_distortion_k = float(rng.uniform(-0.06, 0.06) * strength)
        self.scanline_strength = float(rng.uniform(0.4, 4.0 * strength)) if "scanlines" in active else 0.0

def apply_astigmatic_psf(image, beam_spot_nm, ratio):
    sigma_x = max(0.15, beam_spot_nm / 10.0)
    sigma_y = max(0.15, sigma_x * ratio)
    return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma_x, sigmaY=sigma_y)

def apply_barrel(image, k):
    if abs(k) < 1e-8: return image
    h, w = image.shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    nx, ny = (x - cx) / cx, (y - cy) / cy
    factor = 1.0 + k * (nx * nx + ny * ny)
    return cv2.remap(image, cx + nx * factor * cx, cy + ny * factor * cy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

def apply_raster_motion(image, rng, shear, jitter_std):
    h, w = image.shape
    rows = np.arange(h, dtype=np.float32)
    shifts = shear * rows / max(1, h - 1) + rng.normal(0.0, jitter_std, h).astype(np.float32)
    x = np.tile(np.arange(w, dtype=np.float32), (h, 1)) - shifts[:, None]
    y = np.tile(rows[:, None], (1, w))
    return cv2.remap(image, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101), shifts

def transform_points(points, effects, row_shifts):
    result = points.astype(np.float32).copy()
    if abs(effects.barrel_distortion_k) > 1e-8:
        cx = cy = 499.5
        nx, ny = (result[:, 0] - cx) / cx, (result[:, 1] - cy) / cy
        factor = 1.0 + effects.barrel_distortion_k * (nx * nx + ny * ny)
        result[:, 0], result[:, 1] = cx + nx * factor * cx, cy + ny * factor * cy
    rows = np.clip(np.rint(result[:, 1]).astype(int), 0, len(row_shifts) - 1)
    result[:, 0] += row_shifts[rows]
    return result

def apply_search_capture(image, rng, effects):
    active = set(effects.active_noise_effects.split("|"))
    result = apply_barrel(image, effects.barrel_distortion_k).astype(np.float32)
    result, shifts = apply_raster_motion(result, rng, effects.shear_amplitude_px, effects.drift_jitter_px)
    
    if "vignette" in active:
        y, x = np.mgrid[-1:1:complex(result.shape[0]), -1:1:complex(result.shape[1])]
        result *= 1.0 - effects.vignette_strength * np.minimum(1.0, x * x + y * y)
    if "gamma" in active:
        result = 255.0 * np.power(np.clip(result, 0, 255) / 255.0, effects.gamma)
    if "charging_streaks" in active:
        for _ in range(effects.charging_streak_count):
            row, width = int(rng.integers(0, result.shape[0])), int(rng.integers(1, 5))
            sign = 1.0 if rng.random() < 0.75 else -1.0
            result[max(0, row-width):min(result.shape[0], row+width+1)] += sign * effects.charging_streak_intensity
    if "scanlines" in active:
        result += effects.scanline_strength * np.sin(np.arange(result.shape[0], dtype=np.float32)[:, None] * np.pi / 3 + rng.uniform(0, 2*np.pi))
    if "speckle" in active:
        result *= 1.0 + rng.normal(0, effects.speckle_sigma, result.shape)
    if "shot_noise" in active:
        counts = np.clip(result, 0, 255) / 255.0 * effects.dose_search
        result = rng.poisson(counts).astype(np.float32) / effects.dose_search * 255.0
        
    result += rng.normal(0, effects.detector_noise_sigma, result.shape)
    
    if "salt_pepper" in active:
        mask = rng.random(result.shape)
        prob = effects.salt_pepper_probability
        result[mask < prob / 2] = 0
        result[(mask >= prob / 2) & (mask < prob)] = 255
        
    return np.clip(result, 0, 255).astype(np.uint8), shifts

# ==========================================
# 3. DRAM PATTERN RENDERER
# ==========================================
PATTERN_FAMILIES = (
    "regular_cell_core", "open_bitline_pairs", "folded_bitline", "diagonal_capacitor",
    "dense_via_bands", "segmented_bitlines", "isolated_subarrays", "hierarchical_mat",
    "capacitor_sense_bands", "checkerboard_trenches", "alternating_orientation", "boundary_routing_transition",
    "mixed_pitch_mosaic", "sense_amp_corridor", "peripheral_routing", "dense_sparse_transition",
)

def _contact(image, x, y, radius, shape, value):
    if shape == 1: cv2.ellipse(image, (x, y), (radius, max(1, radius // 2)), 35, 0, 360, value, -1, cv2.LINE_AA)
    elif shape == 2: cv2.rectangle(image, (x-radius, y-radius), (x+radius, y+radius), value, -1)
    else: cv2.circle(image, (x, y), radius, value, -1, cv2.LINE_AA)

def render_dram_mat(size, family_index, rng, target):
    bg = int(rng.integers(20, 39))
    image = np.full((size, size), bg, dtype=np.uint8)
    rows, cols, strip = int(rng.integers(2, 5)), int(rng.integers(2, 5)), int(rng.integers(12, 34))
    mat_w, mat_h = (size - (cols + 1) * strip) // cols, (size - (rows + 1) * strip) // rows
    
    xp, yp = int(rng.integers(17, 37)), int(rng.integers(17, 37))
    line, radius, shape = int(rng.integers(1, 4)), int(rng.integers(2, 5)), family_index % 3
    
    for x in range(strip + xp // 2, size - strip, xp): cv2.line(image, (x, strip), (x, size - strip), 90 + 4 * (family_index % 8), line, cv2.LINE_AA)
    for row, y in enumerate(range(strip + yp // 2, size - strip, yp)):
        wide = family_index in (4, 8, 13) and row % 6 == 0
        cv2.line(image, (strip, y), (size - strip, y), 155 if wide else 130, line + int(wide), cv2.LINE_AA)
        for col, x in enumerate(range(strip + xp // 2, size - strip, xp)):
            px = x + (xp // 3 if family_index in (1, 3) and row % 2 else 0)
            if family_index == 2 and col % 2: continue
            _contact(image, px, y, radius, shape, 198 + 12 * ((row + col) % 2))
            
    # Separators
    for c in range(cols + 1):
        x = c * (mat_w + strip)
        cv2.rectangle(image, (x, 0), (min(size - 1, x + strip - 1), size - 1), 75 + 4 * (family_index % 5), -1)
    for r in range(rows + 1):
        y = r * (mat_h + strip)
        cv2.rectangle(image, (0, y), (size - 1, min(size - 1, y + strip - 1)), 75 + 4 * (family_index % 5), -1)
        
    tx, ty = target
    # Add unique defect at target
    cv2.rectangle(image, (tx-18, ty-3), (tx+18, ty+3), bg, -1)
    cv2.circle(image, (tx, ty), radius+2, 230, -1, cv2.LINE_AA)
    
    gradient = rng.uniform(-8, 8) * np.linspace(-1, 1, size, dtype=np.float32)[None, :]
    image = np.clip(image.astype(np.float32) + gradient, 0, 255).astype(np.uint8)
    return image

# ==========================================
# 4. MAIN GENERATION LOOP
# ==========================================
def generate_dataset(samples, output_dir):
    base_dir = Path(output_dir)
    ref_dir = base_dir / "reference"
    search_dir = base_dir / "search"
    labels_dir = base_dir / "labels"
    
    for d in [ref_dir, search_dir, labels_dir]:
        d.mkdir(parents=True, exist_ok=True)
        
    labels_csv = labels_dir / "labels.csv"
    
    columns = [
        "filename", "split", "architecture_family", "reference_path", "search_path",
        "reference_x_in_search", "reference_y_in_search", 
        "reference_width_in_search", "reference_height_in_search",
        "target_center_x_in_search", "target_center_y_in_search",
        "target_x_in_reference", "target_y_in_reference",
        "rotation_degrees", "polygon_scale_percent"
    ]
    
    with labels_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        
        print(f"Generating {samples} DRAM image pairs in {output_dir}...")
        
        for i in range(samples):
            rng = np.random.default_rng(42 + i)
            effect_rng = np.random.default_rng(1000 + i)
            
            target_x = int(rng.integers(150, 850))
            target_y = int(rng.integers(150, 850))
            
            layout = render_dram_mat(SEARCH_SIZE, i % len(PATTERN_FAMILIES), rng, (target_x, target_y))
            
            angle = float(rng.uniform(-3.0, 3.0))
            scale = float(rng.uniform(0.95, 1.05))
            affine = cv2.getRotationMatrix2D((499.5, 499.5), angle, scale)
            shared = cv2.warpAffine(layout, affine, (SEARCH_SIZE, SEARCH_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            
            x = target_x - 50
            y = target_y - 50
            x = max(0, min(x, SEARCH_SIZE - REFERENCE_IN_SEARCH))
            y = max(0, min(y, SEARCH_SIZE - REFERENCE_IN_SEARCH))
            
            ref_crop = shared[y:y+REFERENCE_IN_SEARCH, x:x+REFERENCE_IN_SEARCH]
            reference = cv2.resize(ref_crop, (REFERENCE_SIZE, REFERENCE_SIZE), interpolation=cv2.INTER_CUBIC)
            
            effects = SearchEffects(effect_rng)
            oversampled = cv2.resize(shared, (2000, 2000), interpolation=cv2.INTER_CUBIC)
            blurred = apply_astigmatic_psf(oversampled, effects.beam_spot_size_nm, effects.astigmatism_ratio)
            sampled = cv2.resize(blurred, (SEARCH_SIZE, SEARCH_SIZE), interpolation=cv2.INTER_AREA)
            search, row_shifts = apply_search_capture(sampled, effect_rng, effects)
            
            corners = np.array([[x,y], [x+100,y], [x+100,y+100], [x,y+100]], dtype=np.float32)
            final_corners = transform_points(corners, effects, row_shifts)
            final_center = transform_points(np.array([[x+50,y+50]], dtype=np.float32), effects, row_shifts)[0]
            
            min_xy, max_xy = final_corners.min(axis=0), final_corners.max(axis=0)
            
            filename = f"sample_{i:05d}.png"
            cv2.imwrite(str(ref_dir / filename), reference, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            cv2.imwrite(str(search_dir / filename), search, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            
            split = "train" if i < int(samples * 0.7) else "validation" if i < int(samples * 0.85) else "test"
            
            row = {
                "filename": filename,
                "split": split,
                "architecture_family": PATTERN_FAMILIES[i % len(PATTERN_FAMILIES)],
                "reference_path": str(ref_dir / filename),
                "search_path": str(search_dir / filename),
                "reference_x_in_search": f"{min_xy[0]:.3f}",
                "reference_y_in_search": f"{min_xy[1]:.3f}",
                "reference_width_in_search": f"{max_xy[0]-min_xy[0]:.3f}",
                "reference_height_in_search": f"{max_xy[1]-min_xy[1]:.3f}",
                "target_center_x_in_search": f"{final_center[0]:.3f}",
                "target_center_y_in_search": f"{final_center[1]:.3f}",
                "target_x_in_reference": 500,
                "target_y_in_reference": 500,
                "rotation_degrees": f"{angle:.4f}",
                "polygon_scale_percent": f"{(scale-1)*100:.3f}"
            }
            writer.writerow(row)
            
            if (i + 1) % 10 == 0 or i + 1 == samples:
                print(f"Generated {i+1}/{samples}", flush=True)
                
    print(f"\nDataset generation complete! Labels saved to {labels_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic DRAM SEM dataset.")
    parser.add_argument("--samples", type=int, default=10, help="Number of image pairs to generate")
    parser.add_argument("--output_dir", type=str, default="./test_dataset", help="Output directory")
    
    args = parser.parse_args()
    generate_dataset(args.samples, args.output_dir)