from dataclasses import asdict, dataclass

import cv2
import numpy as np


EFFECT_NAMES = (
    "gaussian_noise", "blur", "charging_bands", "intensity_drift",
    "edge_brightening", "line_dropout", "scanlines", "local_contrast",
)


@dataclass(frozen=True)
class SearchEffects:
    stage: str
    noise_difficulty: str
    active_noise_effects: str
    gaussian_noise_std: float = 0.0
    blur_sigma: float = 0.0
    charging_strength: float = 0.0
    intensity_drift_strength: float = 0.0
    scanline_strength: float = 0.0
    dropout_strength: float = 0.0
    edge_brightening_strength: float = 0.0
    local_contrast_percent: float = 0.0
    charging_axis: str = "none"
    charging_period: float = 1.0
    charging_phase: float = 0.0

    def csv_values(self) -> dict[str, object]:
        values = asdict(self)
        values.pop("charging_period")
        values.pop("charging_phase")
        return values


def stage_for_index(local_index: int) -> tuple[str, int, tuple[float, float], tuple[float, float]]:
    if local_index < 1000:
        return "foundation", 1, (0.0, 0.5), (0.98, 1.02)
    if local_index < 2500:
        return "beginner", 2, (0.5, 1.0), (0.96, 1.04)
    if local_index < 3900:
        return "intermediate", 2 if local_index % 3 else 3, (1.0, 2.0), (0.93, 1.07)
    return "advanced", 2 if local_index % 4 else 3, (2.0, 3.0), (0.90, 1.10)


def create_search_effects(rng: np.random.Generator, local_index: int) -> SearchEffects:
    stage, count, _, _ = stage_for_index(local_index)
    difficulty = {"foundation": "easy", "beginner": "easy", "intermediate": "medium", "advanced": "hard"}[stage]
    selected = tuple(rng.choice(EFFECT_NAMES, size=count, replace=False).tolist())
    scale = {"foundation": 0.35, "beginner": 0.55, "intermediate": 0.78, "advanced": 1.0}[stage]
    values: dict[str, object] = {
        "stage": stage,
        "noise_difficulty": difficulty,
        "active_noise_effects": "|".join(selected),
        "charging_axis": "vertical" if rng.random() < 0.5 else "horizontal",
        "charging_period": float(rng.uniform(80, 240)),
        "charging_phase": float(rng.uniform(0, 2 * np.pi)),
    }
    if "gaussian_noise" in selected: values["gaussian_noise_std"] = float(rng.uniform(3, 22 * scale))
    if "blur" in selected: values["blur_sigma"] = float(rng.uniform(0.25, 1.45 * scale))
    if "charging_bands" in selected: values["charging_strength"] = float(rng.uniform(2, 14 * scale))
    if "intensity_drift" in selected: values["intensity_drift_strength"] = float(rng.uniform(2, 14 * scale))
    if "edge_brightening" in selected: values["edge_brightening_strength"] = float(rng.uniform(0.03, 0.18 * scale))
    if "line_dropout" in selected: values["dropout_strength"] = float(rng.uniform(1, 8 * scale))
    if "scanlines" in selected: values["scanline_strength"] = float(rng.uniform(1, 8 * scale))
    if "local_contrast" in selected: values["local_contrast_percent"] = float(rng.uniform(3, 18 * scale))
    return SearchEffects(**values)


def apply_search_capture(image: np.ndarray, rng: np.random.Generator, effects: SearchEffects) -> np.ndarray:
    result = image.astype(np.float32)
    active = set(effects.active_noise_effects.split("|"))
    if "edge_brightening" in active:
        result += effects.edge_brightening_strength * np.maximum(cv2.Laplacian(result, cv2.CV_32F, ksize=3), 0)
    if "blur" in active:
        result = cv2.GaussianBlur(result, (0, 0), effects.blur_sigma)
    if "charging_bands" in active:
        length = result.shape[1] if effects.charging_axis == "vertical" else result.shape[0]
        bands = effects.charging_strength * np.sin(np.arange(length, dtype=np.float32) / effects.charging_period + effects.charging_phase)
        result += bands[None, :] if effects.charging_axis == "vertical" else bands[:, None]
    if "intensity_drift" in active:
        y, x = np.mgrid[-1:1:complex(result.shape[0]), -1:1:complex(result.shape[1])]
        result += effects.intensity_drift_strength * (0.6 * x + 0.4 * y)
    if "local_contrast" in active:
        result = (result - 128.0) * (1 + effects.local_contrast_percent / 100.0) + 128.0
    if "scanlines" in active:
        result += effects.scanline_strength * np.sin(np.arange(result.shape[0], dtype=np.float32)[:, None] * np.pi / 3 + rng.uniform(0, 2 * np.pi))
    if "line_dropout" in active:
        for row in rng.choice(result.shape[0], size=max(1, round(effects.dropout_strength)), replace=False):
            result[row:row + 1] *= rng.uniform(0.65, 0.9)
    if "gaussian_noise" in active:
        result += rng.normal(0, effects.gaussian_noise_std, result.shape)
    return np.clip(result, 0, 255).astype(np.uint8)
