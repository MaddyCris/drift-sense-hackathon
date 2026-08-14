import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from config import DEBUG_PREVIEW_DIR, DEFAULT_SEED, LABELS_CSV, LABELS_DIR, REFERENCE_DIR, REFERENCE_IN_SEARCH, REFERENCE_SIZE, SEARCH_DIR, SEARCH_SIZE
from dram_pattern import PATTERN_FAMILIES, render_dram_field
from noise_model import apply_search_capture, create_search_effects, stage_for_index


NEW_COLUMNS = ("stage", "layout_signature", "target_type", "noise_difficulty", "active_noise_effects", "gaussian_noise_std", "blur_sigma", "charging_strength", "intensity_drift_strength", "scanline_strength", "dropout_strength", "edge_brightening_strength", "local_contrast_percent", "polygon_scale_percent")


def prepare_folders():
    for folder in (REFERENCE_DIR, SEARCH_DIR, LABELS_DIR, DEBUG_PREVIEW_DIR): folder.mkdir(parents=True, exist_ok=True)


def load_labels():
    if not LABELS_CSV.exists(): return [], []
    with LABELS_CSV.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader), reader.fieldnames or []


def next_index():
    values = []
    for path in REFERENCE_DIR.glob("sample_*.png"):
        try: values.append(int(path.stem.split("_")[1]))
        except (ValueError, IndexError): pass
    return max(values, default=-1) + 1


def split_for_local(local_index):
    if local_index < 3460: return "train"
    if local_index < 4200: return "validation"
    return "challenge_test"


def save_preview(sample_id, reference, search, x, y):
    preview = cv2.hconcat((cv2.cvtColor(reference, cv2.COLOR_GRAY2BGR), cv2.cvtColor(search, cv2.COLOR_GRAY2BGR)))
    cv2.rectangle(preview, (SEARCH_SIZE + x, y), (SEARCH_SIZE + x + REFERENCE_IN_SEARCH, y + REFERENCE_IN_SEARCH), (0, 220, 255), 2)
    cv2.imwrite(str(DEBUG_PREVIEW_DIR / f"{sample_id}_preview.png"), preview, [cv2.IMWRITE_PNG_COMPRESSION, 4])


def generate_dataset(samples, seed):
    prepare_folders()
    labels, existing_columns = load_labels()
    start = next_index()
    if start != 60: raise RuntimeError(f"Expected to append after sample_00059, found next index {start:05d}")
    if samples != 4940: raise ValueError("This ML curriculum run must use exactly --samples 4940")
    signatures = {row.get("layout_signature", "") for row in labels}
    columns = list(dict.fromkeys([*existing_columns, *NEW_COLUMNS]))
    for local in range(samples):
        index = start + local
        split = split_for_local(local)
        layout_rng = np.random.default_rng(seed * 10007 + index)
        effects_rng = np.random.default_rng(seed * 100003 + index)
        stage, _, angle_range, scale_range = stage_for_index(local)
        family_index = 10 + local % 2 if split == "challenge_test" else local % 10
        for attempt in range(50):
            target = (int(layout_rng.integers(300, 701)), int(layout_rng.integers(300, 701)))
            layout, family, target_type, signature = render_dram_field(SEARCH_SIZE, family_index, layout_rng, target)
            if signature not in signatures:
                signatures.add(signature)
                break
        else: raise RuntimeError("Could not create a unique layout signature")
        angle = float(layout_rng.choice((-1, 1)) * layout_rng.uniform(*angle_range))
        scale = float(layout_rng.uniform(*scale_range))
        matrix = cv2.getRotationMatrix2D((SEARCH_SIZE / 2, SEARCH_SIZE / 2), angle, scale)
        shared_layout = cv2.warpAffine(layout, matrix, (SEARCH_SIZE, SEARCH_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        transformed_target = cv2.transform(np.array([[[target[0], target[1]]]], dtype=np.float32), matrix)[0, 0]
        local_target_x, local_target_y = int(layout_rng.integers(35, 66)), int(layout_rng.integers(35, 66))
        x = int(np.clip(round(transformed_target[0]) - local_target_x, 0, SEARCH_SIZE - REFERENCE_IN_SEARCH))
        y = int(np.clip(round(transformed_target[1]) - local_target_y, 0, SEARCH_SIZE - REFERENCE_IN_SEARCH))
        reference = cv2.resize(shared_layout[y:y + REFERENCE_IN_SEARCH, x:x + REFERENCE_IN_SEARCH], (REFERENCE_SIZE, REFERENCE_SIZE), interpolation=cv2.INTER_CUBIC)
        effects = create_search_effects(effects_rng, local)
        search = apply_search_capture(shared_layout, np.random.default_rng(seed * 1000003 + index), effects)
        sample_id, filename = f"sample_{index:05d}", f"sample_{index:05d}.png"
        cv2.imwrite(str(REFERENCE_DIR / filename), reference, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        cv2.imwrite(str(SEARCH_DIR / filename), search, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        save_preview(sample_id, reference, search, x, y)
        row = {key: "" for key in columns}
        row.update({"filename": filename, "split": split, "pattern_family": family, "target_type": target_type, "reference_x_in_search": f"{x:.3f}", "reference_y_in_search": f"{y:.3f}", "reference_width_in_search": f"{REFERENCE_IN_SEARCH:.3f}", "reference_height_in_search": f"{REFERENCE_IN_SEARCH:.3f}", "target_x_in_reference": local_target_x * 10, "target_y_in_reference": local_target_y * 10, "rotation_degrees": f"{angle:.4f}", "polygon_scale_percent": f"{(scale - 1) * 100:.3f}", "stage": stage, "layout_signature": signature})
        row.update({key: value if isinstance(value, str) else f"{value:.3f}" for key, value in effects.csv_values().items()})
        labels.append(row)
        if (local + 1) % 100 == 0 or local + 1 == samples: print(f"Generated {local + 1}/{samples}: {sample_id}", flush=True)
    with LABELS_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader(); writer.writerows(labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Append diverse synthetic DRAM registration pairs.")
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(); generate_dataset(args.samples, args.seed)
