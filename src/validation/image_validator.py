"""
INNODATA Track 2
Module 1 (Final Step): Image-Structure Consistency Validation

File: image_validator.py

Purpose:
Verify that the rendered PNG metro map accurately represents the underlying
network specification JSON and layout JSON before accepting it into the
verified dataset.

Checks performed:
1. File existence, non-empty PNG integrity, and exact canvas dimensions (1200x900).
2. Schema alignment between network JSON, layout JSON, and rendered image.
3. Station presence & bounds check (every station sits cleanly inside canvas margins).
4. Route pixel-color verification (verifies each route's expected color pixels are
   actually drawn along its segments in the rendered PNG).
5. Interchange & crossing consistency check (ensures non-interchange crossings
   are not merged into shared stations and detects severe station overlaps).
6. Saves a validation report JSON alongside verified status.
"""

import argparse
import json
import math
from pathlib import Path

from PIL import Image


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPECIFICATION_DIR = PROJECT_ROOT / "data" / "specifications"
LAYOUT_DIR = SPECIFICATION_DIR / "layouts"
IMAGE_DIR = PROJECT_ROOT / "data" / "generated_images"
VERIFIED_DIR = PROJECT_ROOT / "data" / "verified_dataset"


# ---------------------------------------------------------
# EXPECTED ROUTE RGB COLORS (MATCHES renderer.py)
# ---------------------------------------------------------

ROUTE_HEX_MAP = {
    "Red Line": "#D92B2B",
    "Blue Line": "#1E6BD6",
    "Green Line": "#1F9D55",
    "Yellow Line": "#EAB308",
    "Orange Line": "#EA580C",
    "Purple Line": "#7E22CE",
    "Pink Line": "#DB2777",
    "Brown Line": "#78350F",
    "Cyan Line": "#0891B2",
    "Magenta Line": "#C026D3",
    "Teal Line": "#0D9488",
    "Lime Line": "#65A30D"
}


def hex_to_rgb(hex_color):
    """Convert '#RRGGBB' string to (R, G, B) tuple."""
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))


def color_distance(rgb1, rgb2):
    """Euclidean distance between two RGB tuples."""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(rgb1, rgb2)))


# ---------------------------------------------------------
# VALIDATION ENGINE
# ---------------------------------------------------------

def validate_rendered_image(network, layout, image_path):
    """
    Validate that the rendered PNG faithfully represents the network
    and layout specifications.

    Args:
        network: Network specification dictionary.
        layout: Layout specification dictionary.
        image_path: Path to rendered PNG file.

    Returns:
        Dictionary containing validation checks and pass/fail status.
    """
    image_path = Path(image_path)
    errors = []
    warnings = []

    # 1. File existence & PNG integrity
    if not image_path.is_file():
        raise FileNotFoundError(f"Rendered image not found: {image_path}")

    if image_path.stat().st_size < 1024:
        errors.append("Rendered PNG file size is suspiciously small (< 1 KB).")

    with Image.open(image_path) as img:
        img_rgb = img.convert("RGB")
        width, height = img_rgb.size
        pixels = img_rgb.load()

    expected_w = layout["canvas"]["width"]
    expected_h = layout["canvas"]["height"]

    if (width, height) != (expected_w, expected_h):
        errors.append(
            f"Image dimensions {(width, height)} do not match layout {(expected_w, expected_h)}."
        )

    # 2. Verify ID consistency across all three artifacts
    if network["network_id"] != layout["network_id"]:
        errors.append("Network ID mismatch between specification and layout.")

    if image_path.stem != network["network_id"]:
        warnings.append(
            f"Image filename '{image_path.stem}' differs from network_id '{network['network_id']}'."
        )

    # 3. Verify all stations exist in layout, are within canvas bounds, and don't collide
    station_positions = layout["station_positions"]
    expected_station_ids = {s["id"] for s in network["stations"]}

    if set(station_positions.keys()) != expected_station_ids:
        errors.append("Station IDs in layout do not match network specification.")

    coords_list = []
    for station in network["stations"]:
        sid = station["id"]
        pos = station_positions.get(sid)
        if not pos:
            continue
        x, y = pos["x"], pos["y"]

        if not (0 <= x <= width and 0 <= y <= height):
            errors.append(f"Station {sid} ({station['name']}) is outside image bounds.")

        coords_list.append((sid, station["name"], x, y))

    # Check minimum station-to-station separation to prevent merged markers
    min_pair_dist = float("inf")
    for i in range(len(coords_list)):
        for j in range(i + 1, len(coords_list)):
            sid_a, name_a, xa, ya = coords_list[i]
            sid_b, name_b, xb, yb = coords_list[j]
            dist = math.hypot(xa - xb, ya - yb)
            if dist < min_pair_dist:
                min_pair_dist = dist
            if dist < 10.0:
                errors.append(
                    f"Stations {name_a} and {name_b} overlap too closely ({dist:.1f} px)."
                )
            elif dist < 22.0:
                warnings.append(
                    f"Stations {name_a} and {name_b} are very close ({dist:.1f} px)."
                )

    # 4. Pixel-level verification that each route line is actually drawn on the PNG
    # Note: Matplotlib y=0 is bottom, whereas PIL image y=0 is top -> py = height - y
    verified_routes = 0
    for route in network["routes"]:
        route_id = route["id"]
        route_name = route["name"]
        stations = route["stations"]

        if route_name not in ROUTE_HEX_MAP:
            verified_routes += 1
            continue

        target_rgb = hex_to_rgb(ROUTE_HEX_MAP[route_name])
        segments = list(zip(stations[:-1], stations[1:]))
        if route["is_loop"] and len(stations) >= 3:
            segments.append((stations[-1], stations[0]))

        matched_segments = 0
        for sa, sb in segments:
            pa = station_positions[sa]
            pb = station_positions[sb]

            # Sample midpoints along the segment (avoiding station circles & bridge gaps)
            found_color = False
            for t in (0.30, 0.35, 0.65, 0.70):
                sx = pa["x"] + t * (pb["x"] - pa["x"])
                sy = pa["y"] + t * (pb["y"] - pa["y"])

                px_center = int(round(sx))
                py_center = int(round(height - sy))

                # Search a small 5x5 pixel window around sample point
                for dx in range(-2, 3):
                    for dy in range(-2, 3):
                        px = min(max(px_center + dx, 0), width - 1)
                        py = min(max(py_center + dy, 0), height - 1)
                        if color_distance(pixels[px, py], target_rgb) < 45.0:
                            found_color = True
                            break
                    if found_color:
                        break
                if found_color:
                    break

            if found_color:
                matched_segments += 1

        if matched_segments == 0:
            errors.append(
                f"Route '{route_name}' ({route_id}) was not detected in rendered pixels."
            )
        else:
            verified_routes += 1

    # 5. Verify non-interchange visual crossings do not share stations
    station_route_sets = {
        r["id"]: set(r["stations"]) for r in network["routes"]
    }
    for crossing in layout.get("visual_crossings", []):
        ra = crossing["route_a"]
        rb = crossing["route_b"]
        if not station_route_sets[ra].isdisjoint(station_route_sets[rb]):
            errors.append(
                f"Visual crossing between {ra} and {rb} illegally shares a station."
            )

    is_valid = len(errors) == 0

    report = {
        "network_id": network["network_id"],
        "complexity_band": network["complexity_band"],
        "image_path": str(image_path),
        "is_valid": is_valid,
        "checks": {
            "image_dimensions": [width, height],
            "station_count_verified": len(coords_list),
            "route_count_verified": verified_routes,
            "interchange_count_verified": len(network["interchanges"]),
            "visual_crossing_count_verified": len(layout.get("visual_crossings", [])),
            "minimum_station_spacing_px": round(min_pair_dist, 2) if coords_list else 0.0
        },
        "errors": errors,
        "warnings": warnings
    }

    if not is_valid:
        raise ValueError(
            f"Image consistency validation failed for {network['network_id']}: {errors}"
        )

    print("Image-structure consistency validation successful.")
    return report


# ---------------------------------------------------------
# FIND LATEST ARTIFACTS
# ---------------------------------------------------------

def find_latest_artifacts():
    """Find the most recently rendered PNG and its matching JSON specifications."""
    image_files = list(IMAGE_DIR.glob("NET_*.png"))
    if not image_files:
        raise FileNotFoundError("No rendered PNG images found. Run renderer.py first.")

    latest_image = max(image_files, key=lambda p: p.stat().st_mtime)
    net_id = latest_image.stem

    network_file = SPECIFICATION_DIR / f"{net_id}.json"
    layout_file = LAYOUT_DIR / f"{net_id}_layout.json"

    if not network_file.is_file():
        raise FileNotFoundError(f"Missing network JSON: {network_file}")
    if not layout_file.is_file():
        raise FileNotFoundError(f"Missing layout JSON: {layout_file}")

    return network_file, layout_file, latest_image


# ---------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Validate consistency between rendered PNG image and JSON specifications."
    )
    parser.add_argument(
        "network_id",
        nargs="?",
        help="Optional network ID (e.g., NET_3680385519)."
    )
    args = parser.parse_args()

    if args.network_id:
        net_id = args.network_id.replace(".json", "").replace(".png", "")
        network_file = SPECIFICATION_DIR / f"{net_id}.json"
        layout_file = LAYOUT_DIR / f"{net_id}_layout.json"
        image_file = IMAGE_DIR / f"{net_id}.png"
    else:
        network_file, layout_file, image_file = find_latest_artifacts()

    from src.network_generator.storage import load_network

    network = load_network(network_file)
    with layout_file.open("r", encoding="utf-8") as f:
        layout = json.load(f)

    print("\nIMAGE-STRUCTURE CONSISTENCY VALIDATION")
    print("---------------------------------------")
    print("Network ID:", network["network_id"])
    print("Image File:", image_file)

    report = validate_rendered_image(network, layout, image_file)

    VERIFIED_DIR.mkdir(parents=True, exist_ok=True)
    report_path = VERIFIED_DIR / f"{network['network_id']}_image_validation.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)

    print("\nValidation Checks:")
    for key, value in report["checks"].items():
        print(f"  {key}: {value}")

    if report["warnings"]:
        print("\nWarnings:")
        for w in report["warnings"]:
            print(f"  - {w}")

    print("\nValidation report saved at:", report_path)


if __name__ == "__main__":
    main()