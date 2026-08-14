import json

import cv2
import numpy as np


PATTERN_FAMILIES = (
    "regular_cell_core", "open_bitline_pairs", "folded_bitline", "diagonal_capacitor",
    "dense_via_bands", "segmented_bitlines", "isolated_subarrays", "hierarchical_mat",
    "capacitor_sense_bands", "checkerboard_trenches", "alternating_cell_orientation", "boundary_routing_transition",
)
TARGET_TYPES = (
    "local_pitch_change", "paired_contact_bridge", "short_line_gap", "shifted_diagonal_contact",
    "faint_via_cluster", "segment_interruption", "isolation_gap", "routing_transition",
    "capacitor_cluster", "trench_width_change", "orientation_transition", "boundary_line_gap",
)


def _line(image, a, b, value, width):
    cv2.line(image, a, b, value, width, cv2.LINE_AA)


def _contact(image, x, y, radius, mode, value):
    if mode == "ellipse": cv2.ellipse(image, (x, y), (radius, max(2, radius // 2)), 35, 0, 360, value, -1, cv2.LINE_AA)
    elif mode == "vertical": cv2.ellipse(image, (x, y), (max(2, radius // 2), radius), -35, 0, 360, value, -1, cv2.LINE_AA)
    elif mode == "square": cv2.rectangle(image, (x-radius, y-radius), (x+radius, y+radius), value, -1)
    else: cv2.circle(image, (x, y), radius, value, -1, cv2.LINE_AA)


def render_dram_field(size: int, family_index: int, rng: np.random.Generator, target: tuple[int, int]) -> tuple[np.ndarray, str, str, str]:
    family_index %= len(PATTERN_FAMILIES)
    family, target_type = PATTERN_FAMILIES[family_index], TARGET_TYPES[family_index]
    bg, xp, yp = int(rng.integers(20, 42)), int(rng.integers(18, 38)), int(rng.integers(18, 38))
    line_w, radius = int(rng.integers(1, 4)), int(rng.integers(2, 6))
    image = np.full((size, size), bg, dtype=np.uint8)
    xs, ys = list(range(xp // 2, size, xp)), list(range(yp // 2, size, yp))
    mode = ("circle", "ellipse", "vertical", "square")[family_index % 4]
    for x in xs: _line(image, (x, 0), (x, size - 1), 90 + family_index * 3, line_w)
    for row, y in enumerate(ys):
        band = family_index in (4, 8) and row % int(rng.integers(5, 9)) == 0
        _line(image, (0, y), (size - 1, y), 150 if band else 125 + family_index, line_w + int(band))
        for col, x in enumerate(xs):
            if family_index == 1: x += xp // 3 if col % 2 else -xp // 3
            if family_index == 2 and col % 2: continue
            if family_index == 3: _contact(image, x, y, radius + 1, "ellipse" if row % 2 else "vertical", 208)
            elif family_index == 9 and (row + col) % 2: _contact(image, x, y, radius, "square", 200)
            else: _contact(image, x, y, radius + (row % 2 if family_index == 10 else 0), mode, 205)
    if family_index in (6, 7, 11):
        step = (170, 220, 250)[(family_index - 6) % 3]
        for p in range(step, size, step): _line(image, (p, 0), (p, size - 1), 170, line_w + 2)
    tx, ty = target
    # Small physical anchors remain part of the layout rather than external marks.
    if family_index in (0, 8):
        for dx in (-radius * 2, radius * 2): _contact(image, tx + dx, ty, radius + 2, "circle", 225)
    elif family_index in (1, 3, 10): _contact(image, tx + radius, ty - radius, radius + 2, mode, 225)
    elif family_index in (2, 5, 11): cv2.rectangle(image, (tx - xp, ty - line_w), (tx + xp, ty + line_w), bg, -1)
    elif family_index in (4, 9): _contact(image, tx, ty, max(1, radius - 1), "circle", 100)
    else: _line(image, (tx - xp, ty), (tx + xp, ty), 210, line_w + 2)
    gradient = rng.uniform(-8, 8) * np.linspace(-1, 1, size, dtype=np.float32)[None, :]
    image = np.clip(image.astype(np.float32) + gradient, 0, 255).astype(np.uint8)
    parameters = json.dumps({"x_pitch": xp, "y_pitch": yp, "line_width": line_w, "contact_radius": radius, "contact_shape": mode}, separators=(",", ":"))
    signature = f"{family}:{xp}:{yp}:{line_w}:{radius}:{mode}:{tx//20}:{ty//20}"
    return cv2.GaussianBlur(image, (0, 0), rng.uniform(0.1, 0.35)), family, target_type, signature
