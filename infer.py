"""Inference and visualization script for hotspot and panel detection.

This script loads the trained U-Net model, runs segmentation on a single
image, and then uses OpenCV to:

- Count the total number of panels (any anomaly class).
- Count the total number of hotspots (MultiHotSpot + SingleHotSpot).
- Map each hotspot to a panel index (row-major ordering).
- Draw panel bounding boxes with indices and highlight hotspot regions.

Usage
-----
python infer.py --image path/to/image.jpg --output output.png --show 1

The script will print the panel and hotspot counts and mapping, and
optionally display and/or save the visualization.
"""
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import tensorflow as tf

from config import (
    CLASS_NAMES,
    HOTSPOT_CLASS_IDS,
    IMG_HEIGHT,
    IMG_WIDTH,
    MIN_COMPONENT_AREA,
    MODEL_PATH,
    NUM_CLASSES,
)


def load_model() -> tf.keras.Model:
    """Load the trained U-Net model from disk."""
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Train the model with train.py first."
        )
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    return model


def preprocess_image(image_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load and preprocess an image for the model.

    Returns
    -------
    orig_gray : np.ndarray (H0, W0), original grayscale image.
    input_batch : np.ndarray (1, IMG_HEIGHT, IMG_WIDTH, 1), normalized input.
    """
    image_path = Path(image_path)
    orig_gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if orig_gray is None:
        raise ValueError(f"Failed to read image: {image_path}")

    resized = cv2.resize(orig_gray, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_LINEAR)
    inp = resized.astype(np.float32) / 255.0
    inp = np.expand_dims(inp, axis=-1)  # (H, W, 1)
    inp = np.expand_dims(inp, axis=0)  # (1, H, W, 1)
    return orig_gray, inp


def predict_mask(model: tf.keras.Model, input_batch: np.ndarray) -> np.ndarray:
    """Run the model and return a (H, W) integer mask of class indices."""
    logits = model.predict(input_batch, verbose=0)[0]  # (H, W, NUM_CLASSES)
    if logits.shape[-1] != NUM_CLASSES:
        raise RuntimeError(
            f"Unexpected number of classes in model output: {logits.shape[-1]} (expected {NUM_CLASSES})"
        )
    mask = np.argmax(logits, axis=-1).astype(np.uint8)  # (H, W)
    return mask


def extract_components(mask: np.ndarray, class_ids: List[int]) -> List[Dict]:
    """Extract connected components for the given class IDs.

    Parameters
    ----------
    mask : np.ndarray (H, W), integer class indices.
    class_ids : list of int
        Class IDs to include; others are treated as background.

    Returns
    -------
    components : list of dict
        Each dict contains: bbox (x, y, w, h), centroid (cx, cy), class_id.
    """
    if not class_ids:
        return []

    h, w = mask.shape
    binary = np.isin(mask, class_ids).astype("uint8")
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    components = []
    for comp_id in range(1, num_labels):  # 0 is background
        x, y, bw, bh, area = stats[comp_id]
        if area < MIN_COMPONENT_AREA:
            continue
        cx, cy = centroids[comp_id]
        cx_i = int(min(max(cx, 0), w - 1))
        cy_i = int(min(max(cy, 0), h - 1))
        cls_id = int(mask[cy_i, cx_i])
        components.append(
            {
                "bbox": (int(x), int(y), int(bw), int(bh)),
                "centroid": (float(cx), float(cy)),
                "class_id": cls_id,
            }
        )
    return components


def assign_panel_indices(panels: List[Dict], image_height: int) -> List[Dict]:
    """Assign sequential panel indices in row-major order.

    Panels are first grouped by approximate row (y coordinate), then
    sorted left-to-right within each row.
    """
    if not panels:
        return panels

    row_tolerance = 0.05 * float(image_height)  # 5% of image height

    # Sort by y (top to bottom)
    panels_sorted = sorted(panels, key=lambda p: p["centroid"][1])

    rows: List[List[Dict]] = []
    current_row: List[Dict] = []

    for p in panels_sorted:
        if not current_row:
            current_row.append(p)
            continue

        current_row_y = np.mean([q["centroid"][1] for q in current_row])
        if abs(p["centroid"][1] - current_row_y) <= row_tolerance:
            current_row.append(p)
        else:
            rows.append(current_row)
            current_row = [p]

    if current_row:
        rows.append(current_row)

    # Sort each row by x (left to right) and assign indices
    panel_index = 1
    for row in rows:
        row.sort(key=lambda p: p["centroid"][0])
        for p in row:
            p["panel_index"] = panel_index
            panel_index += 1

    return panels_sorted


def map_hotspots_to_panels(hotspots: List[Dict], panels: List[Dict]) -> Dict[int, List[Dict]]:
    """Map each hotspot component to the nearest panel by centroid distance."""
    mapping: Dict[int, List[Dict]] = {}
    if not hotspots or not panels:
        return mapping

    for h in hotspots:
        hx, hy = h["centroid"]
        best_panel = None
        best_dist = None
        for p in panels:
            px, py = p["centroid"]
            d = (px - hx) ** 2 + (py - hy) ** 2
            if best_dist is None or d < best_dist:
                best_dist = d
                best_panel = p
        if best_panel is None:
            continue
        panel_idx = best_panel.get("panel_index")
        h["panel_index"] = panel_idx
        mapping.setdefault(panel_idx, []).append(h)
    return mapping


def draw_overlays(
    base_image: np.ndarray,
    mask: np.ndarray,
    panels: List[Dict],
    hotspots: List[Dict],
) -> np.ndarray:
    """Create a BGR visualization image with panel and hotspot overlays."""
    h, w = mask.shape

    # Use the mask itself as a grayscale background for visualization
    # (scaled to 0-255). In practice, you can also feed the original
    # grayscale image if you prefer.
    if base_image.ndim == 2:
        base_resized = cv2.resize(base_image, (w, h), interpolation=cv2.INTER_LINEAR)
        vis = cv2.cvtColor(base_resized.astype("uint8"), cv2.COLOR_GRAY2BGR)
    else:
        base_resized = cv2.resize(base_image, (w, h), interpolation=cv2.INTER_LINEAR)
        vis = base_resized.astype("uint8")

    # Draw panels (green) with index labels
    for p in panels:
        x, y, bw, bh = p["bbox"]
        panel_idx = p.get("panel_index", -1)
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        label = f"P{panel_idx}" if panel_idx > 0 else "P?"
        cv2.putText(
            vis,
            label,
            (x + 5, max(0, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    # Draw hotspots (red) with class names
    for h_comp in hotspots:
        x, y, bw, bh = h_comp["bbox"]
        cls_id = h_comp["class_id"]
        panel_idx = h_comp.get("panel_index")
        cls_name = CLASS_NAMES[cls_id] if 0 <= cls_id < len(CLASS_NAMES) else str(cls_id)
        label = cls_name
        if panel_idx is not None:
            label += f" (P{panel_idx})"
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), (0, 0, 255), 2)
        cv2.putText(
            vis,
            label,
            (x + 5, y + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )

    return vis


def run_inference(image_path: Path, output_path: Path = None, show: bool = False) -> None:
    """Run full pipeline on one image and print counts + mapping."""
    model = load_model()
    orig_gray, inp = preprocess_image(image_path)

    print(f"Running inference on: {image_path}")
    mask = predict_mask(model, inp)

    # Panels: any non-background class (1..NUM_CLASSES-1)
    panel_class_ids = list(range(1, NUM_CLASSES))
    panels = extract_components(mask, panel_class_ids)
    panels = assign_panel_indices(panels, image_height=mask.shape[0])

    # Hotspots: specific hotspot classes
    hotspots = extract_components(mask, HOTSPOT_CLASS_IDS)
    mapping = map_hotspots_to_panels(hotspots, panels)

    total_panels = len(panels)
    total_hotspots = len(hotspots)

    print(f"Total panels detected: {total_panels}")
    print(f"Total hotspots detected: {total_hotspots}")

    if not mapping:
        print("No hotspots mapped to panels.")
    else:
        print("Hotspot-to-panel mapping:")
        for panel_idx in sorted(mapping.keys()):
            hs = mapping[panel_idx]
            print(f"  Panel {panel_idx}: {len(hs)} hotspot(s)")

    vis = draw_overlays(orig_gray, mask, panels, hotspots)

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), vis)
        print(f"Saved visualization to: {output_path}")

    if show:
        cv2.imshow("Hotspot & Panel Detection", vis)
        print("Press any key in the image window to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hotspot and panel detection inference")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to save visualization (e.g., output.png)",
    )
    parser.add_argument(
        "--show",
        type=int,
        default=0,
        help="Set to 1 to display the visualization window",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    img_path = Path(args.image)
    out_path = Path(args.output) if args.output is not None else None
    run_inference(img_path, out_path, show=bool(args.show))

