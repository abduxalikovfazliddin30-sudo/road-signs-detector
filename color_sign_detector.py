"""Pure color-based OpenCV road sign detector (no size, area, or aspect-ratio filters).

Detects and distinguishes 4 road signs strictly by HSV color masks and color ratios:
    - "priority road"
    - "no stopping"
    - "no parking"
    - "crosswalk"
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

# HSV range definitions (OpenCV H: 0-180, S: 0-255, V: 0-255)
YELLOW_LOWER = np.array([15, 60, 60], dtype=np.uint8)
YELLOW_UPPER = np.array([35, 255, 255], dtype=np.uint8)

WHITE_PRIORITY_LOWER = np.array([0, 0, 180], dtype=np.uint8)
WHITE_PRIORITY_UPPER = np.array([180, 50, 255], dtype=np.uint8)

WHITE_CROSSWALK_LOWER = np.array([0, 0, 140], dtype=np.uint8)
WHITE_CROSSWALK_UPPER = np.array([180, 70, 255], dtype=np.uint8)

BLUE_LOWER = np.array([90, 50, 40], dtype=np.uint8)
BLUE_UPPER = np.array([140, 255, 255], dtype=np.uint8)

RED_LOWER_1 = np.array([0, 70, 50], dtype=np.uint8)
RED_UPPER_1 = np.array([10, 255, 255], dtype=np.uint8)
RED_LOWER_2 = np.array([165, 70, 50], dtype=np.uint8)
RED_UPPER_2 = np.array([180, 255, 255], dtype=np.uint8)

SIGN_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "priority road": (0, 215, 255),
    "no stopping": (0, 0, 255),
    "no parking": (0, 180, 60),
    "crosswalk": (255, 160, 30),
}


@dataclass
class ColorDetection:
    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    ratios: Dict[str, float]


def clean_mask(mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Apply morphological OPEN then CLOSE to remove noise and fill small gaps."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    return closed


def extract_color_masks(frame_bgr: np.ndarray) -> Dict[str, np.ndarray]:
    """Convert BGR frame to blurred HSV and build cleaned binary color masks."""
    blurred = cv2.GaussianBlur(frame_bgr, (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    yellow_mask = clean_mask(cv2.inRange(hsv, YELLOW_LOWER, YELLOW_UPPER))
    blue_mask = clean_mask(cv2.inRange(hsv, BLUE_LOWER, BLUE_UPPER))

    red_1 = cv2.inRange(hsv, RED_LOWER_1, RED_UPPER_1)
    red_2 = cv2.inRange(hsv, RED_LOWER_2, RED_UPPER_2)
    red_mask = clean_mask(cv2.bitwise_or(red_1, red_2))

    white_priority_mask = clean_mask(cv2.inRange(hsv, WHITE_PRIORITY_LOWER, WHITE_PRIORITY_UPPER))
    white_crosswalk_mask = clean_mask(cv2.inRange(hsv, WHITE_CROSSWALK_LOWER, WHITE_CROSSWALK_UPPER))

    return {
        "yellow": yellow_mask,
        "blue": blue_mask,
        "red": red_mask,
        "white_priority": white_priority_mask,
        "white_crosswalk": white_crosswalk_mask,
    }


def _classify_red_blue_sign(red_roi: np.ndarray, blue_roi: np.ndarray, red_r: float, blue_r: float) -> Tuple[str, float]:
    """Distinguish 'no stopping' (higher red ratio / both diagonals) vs 'no parking' (single slash)."""
    # Check red pixel distribution along both diagonals inside the central color region
    h, w = red_roi.shape[:2]
    c_y1, c_y2 = int(h * 0.22), max(int(h * 0.22) + 1, int(h * 0.78))
    c_x1, c_x2 = int(w * 0.22), max(int(w * 0.22) + 1, int(w * 0.78))
    center_red = red_roi[c_y1:c_y2, c_x1:c_x2]

    if center_red.size > 0:
        grid = cv2.resize(center_red, (64, 64), interpolation=cv2.INTER_NEAREST) > 0
        yy, xx = np.ogrid[:64, :64]
        d1 = float(np.mean(grid[np.abs(xx - yy) <= 6]))
        d2 = float(np.mean(grid[np.abs((xx + yy) - 63) <= 6]))
        min_d, max_d = min(d1, d2), max(d1, d2)

        if min_d >= 0.24 and min_d >= 0.45 * max_d:
            score = min(1.0, 0.55 + (red_r + blue_r) * 0.5)
            return "no stopping", score
        if max_d >= 0.24 and min_d < 0.20:
            score = min(1.0, 0.55 + (red_r + blue_r) * 0.5)
            return "no parking", score

    # Pure color-ratio fallback: "no stopping" has an extra red diagonal -> higher red/blue ratio
    if red_r > blue_r * 1.15:
        return "no stopping", min(1.0, 0.45 + red_r)
    return "no parking", min(1.0, 0.45 + blue_r)


def classify_region_by_color(
    masks: Dict[str, np.ndarray],
    bbox: Tuple[int, int, int, int],
) -> ColorDetection | None:
    """Classify a candidate region strictly using color ratios (no size/shape limits)."""
    x, y, w, h = bbox
    total = float(w * h)
    if total <= 0:
        return None

    yellow_roi = masks["yellow"][y:y + h, x:x + w]
    blue_roi = masks["blue"][y:y + h, x:x + w]
    red_roi = masks["red"][y:y + h, x:x + w]
    white_prio_roi = masks["white_priority"][y:y + h, x:x + w]
    white_cw_roi = masks["white_crosswalk"][y:y + h, x:x + w]

    yellow_r = float(np.count_nonzero(yellow_roi)) / total
    blue_r = float(np.count_nonzero(blue_roi)) / total
    red_r = float(np.count_nonzero(red_roi)) / total
    white_prio_r = float(np.count_nonzero(white_prio_roi)) / total
    white_cw_r = float(np.count_nonzero(white_cw_roi)) / total

    ratios = {
        "yellow": round(yellow_r, 3),
        "blue": round(blue_r, 3),
        "red": round(red_r, 3),
        "white_priority": round(white_prio_r, 3),
        "white_crosswalk": round(white_cw_r, 3),
    }

    # 1. "crosswalk" with thick yellow border + blue interior + white/gray pedestrian details
    if yellow_r >= 0.06 and blue_r >= 0.08 and white_cw_r >= 0.05 and red_r < 0.08:
        conf = min(1.0, blue_r + white_cw_r * 0.6 + yellow_r * 0.3 + 0.30)
        return ColorDetection("crosswalk", round(conf * 100.0, 1), bbox, ratios)

    # 2. "priority road": yellow interior + white border (no blue interior)
    if yellow_r >= 0.12 and (white_prio_r >= 0.05 or yellow_r >= 0.22) and red_r < 0.08 and blue_r < 0.08:
        conf = min(1.0, yellow_r + white_prio_r * 0.5 + 0.35)
        return ColorDetection("priority road", round(conf * 100.0, 1), bbox, ratios)

    # 3. "no stopping" / "no parking": blue background + red border & diagonal(s)
    if blue_r >= 0.08 and red_r >= 0.08:
        label, conf = _classify_red_blue_sign(red_roi, blue_roi, red_r, blue_r)
        return ColorDetection(label, round(conf * 100.0, 1), bbox, ratios)

    # 4. "crosswalk": blue background + white/gray (or yellow) details, without red prohibitory border
    if blue_r >= 0.08 and (white_cw_r >= 0.06 or yellow_r >= 0.06) and red_r < 0.08:
        conf = min(1.0, blue_r + max(white_cw_r, yellow_r) * 0.6 + 0.30)
        return ColorDetection("crosswalk", round(conf * 100.0, 1), bbox, ratios)

    return None


def detect_signs_by_color(frame_bgr: np.ndarray) -> Tuple[List[ColorDetection], Dict[str, np.ndarray]]:
    """Detect all candidate color regions and classify them without any size filtering."""
    masks = extract_color_masks(frame_bgr)

    # Combine primary sign color masks (yellow, blue, red) to locate colored regions
    combined = cv2.bitwise_or(masks["yellow"], masks["blue"])
    combined = cv2.bitwise_or(combined, masks["red"])
    combined = clean_mask(combined, kernel_size=7)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections: List[ColorDetection] = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        det = classify_region_by_color(masks, (x, y, w, h))
        if det is not None:
            detections.append(det)

    detections.sort(key=lambda d: d.confidence, reverse=True)
    return detections, masks


def draw_detections(frame_bgr: np.ndarray, detections: List[ColorDetection]) -> np.ndarray:
    """Draw bounding boxes and labels on a copy of the frame."""
    annotated = frame_bgr.copy()
    for det in detections:
        x, y, w, h = det.bbox
        color = SIGN_COLORS_BGR.get(det.label, (255, 255, 255))
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        text = f"{det.label} ({det.confidence}%)"
        cv2.putText(
            annotated,
            text,
            (x, max(20, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
    return annotated


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python color_sign_detector.py <image_path> [output_path]")
        raise SystemExit(0)

    img_path = Path(sys.argv[1])
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    dets, _ = detect_signs_by_color(img)
    for d in dets:
        print(f"{d.label}: {d.confidence}% | bbox={d.bbox} | ratios={d.ratios}")

    out_path = Path(sys.argv[2]) if len(sys.argv) >= 3 else img_path.with_name(f"{img_path.stem}_color_out.jpg")
    cv2.imwrite(str(out_path), draw_detections(img, dets))
    print(f"Saved annotated image to: {out_path}")
