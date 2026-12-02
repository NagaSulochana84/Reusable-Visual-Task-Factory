"""
INNODATA Track 2
Module 1: Metro Image Rendering (PNG)

File: renderer.py

Purpose:
Render a clean, high-resolution metro network map PNG directly from a
validated network specification JSON and its corresponding layout JSON.

Visual Rules:
- Displays readable station names only (no station IDs, route IDs, or travel times).
- Color-codes routes accurately and includes a clean route legend.
- Distinguishes true interchanges (concentric transfer rings) from non-interchange
  visual crossings (bridge gap halo).
- Clearly marks isolated stations.
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPECIFICATION_DIR = PROJECT_ROOT / "data" / "specifications"
LAYOUT_DIR = SPECIFICATION_DIR / "layouts"
IMAGE_DIR = PROJECT_ROOT / "data" / "generated_images"


# ---------------------------------------------------------
# ROUTE COLOR PALETTE
# ---------------------------------------------------------

ROUTE_COLOR_MAP = {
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

FALLBACK_COLORS = [
    "#2563EB", "#DC2626", "#16A34A", "#D97706",
    "#9333EA", "#0284C7", "#E11D48", "#4F46E5"
]


def get_route_color(route_name, index):
    """Return a consistent, high-contrast color for a route name."""
    if route_name in ROUTE_COLOR_MAP:
        return ROUTE_COLOR_MAP[route_name]
    return FALLBACK_COLORS[index % len(FALLBACK_COLORS)]


# ---------------------------------------------------------
# LABEL PLACEMENT HELPER
# ---------------------------------------------------------

def choose_label_offset(station_id, station_positions, neighbor_map, canvas_w, canvas_h):
    """
    Select the least crowded direction (dx, dy in points, ha, va) for a station label
    to minimize collisions with nearby stations, connected edges, and canvas borders.
    """
    sx, sy = station_positions[station_id]["x"], station_positions[station_id]["y"]

    # Candidate directions: (dx_pts, dy_pts, ha, va, unit_vx, unit_vy)
    candidates = [
        (0, 11, "center", "bottom", 0.0, 1.0),
        (0, -12, "center", "top", 0.0, -1.0),
        (11, 0, "left", "center", 1.0, 0.0),
        (-11, 0, "right", "center", -1.0, 0.0),
        (9, 9, "left", "bottom", 0.707, 0.707),
        (-9, 9, "right", "bottom", -0.707, 0.707),
        (9, -9, "left", "top", 0.707, -0.707),
        (-9, -9, "right", "top", -0.707, -0.707),
    ]

    best_candidate = candidates[0]
    best_penalty = float("inf")

    # Vectors toward incident route segments
    incident_vectors = []
    for nbr_id in neighbor_map.get(station_id, []):
        nx_pos = station_positions[nbr_id]["x"]
        ny_pos = station_positions[nbr_id]["y"]
        dist = math.hypot(nx_pos - sx, ny_pos - sy)
        if dist > 1e-6:
            incident_vectors.append(((nx_pos - sx) / dist, (ny_pos - sy) / dist))

    for dx, dy, ha, va, ux, uy in candidates:
        penalty = 0.0

        # 1. Penalize pointing straight along an incident route segment
        for ivx, ivy in incident_vectors:
            alignment = ux * ivx + uy * ivy
            if alignment > 0.5:
                penalty += alignment * 4.0

        # 2. Penalize proximity to nearby stations
        probe_x = sx + ux * 28.0
        probe_y = sy + uy * 28.0
        for other_id, other_pos in station_positions.items():
            if other_id == station_id:
                continue
            d = math.hypot(other_pos["x"] - probe_x, other_pos["y"] - probe_y)
            if d < 55.0:
                penalty += (55.0 - d) * 0.25

        # 3. Penalize going too close to canvas edges
        if probe_x < 45 or probe_x > canvas_w - 45:
            penalty += 10.0
        if probe_y < 35 or probe_y > canvas_h - 35:
            penalty += 10.0

        if penalty < best_penalty:
            best_penalty = penalty
            best_candidate = (dx, dy, ha, va, ux, uy)

    return best_candidate[:4]


# ---------------------------------------------------------
# CORE RENDERING ENGINE
# ---------------------------------------------------------

def render_network_image(network, layout, output_path=None):
    """
    Render a metro network PNG from network and layout specifications.

    Args:
        network: Network specification dictionary.
        layout: Layout specification dictionary.
        output_path: Optional custom Path for the saved PNG.

    Returns:
        Path to the saved PNG image.
    """
    if network["network_id"] != layout["network_id"]:
        raise ValueError("Network ID and Layout ID do not match.")

    canvas_w = layout["canvas"]["width"]
    canvas_h = layout["canvas"]["height"]
    station_positions = layout["station_positions"]

    station_map = {s["id"]: s for s in network["stations"]}
    route_color_lookup = {}

    # Build neighbor adjacency for smart label offset calculation
    neighbor_map = {s["id"]: set() for s in network["stations"]}
    for conn in network["connections"]:
        neighbor_map[conn["station_a"]].add(conn["station_b"])
        neighbor_map[conn["station_b"]].add(conn["station_a"])

    # Configure figure with exact pixel dimensions (100 DPI)
    dpi = 100
    fig, ax = plt.subplots(figsize=(canvas_w / dpi, canvas_h / dpi), dpi=dpi)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#F8FAFC")

    ax.set_xlim(0, canvas_w)
    ax.set_ylim(0, canvas_h)
    ax.set_aspect("equal")
    ax.axis("off")

    # 1. Draw all route lines
    legend_handles = []
    for idx, route_path in enumerate(layout["route_paths"]):
        route_id = route_path["route_id"]
        route_name = route_path["route_name"]
        color = get_route_color(route_name, idx)
        route_color_lookup[route_id] = color

        xs = [pt["x"] for pt in route_path["points"]]
        ys = [pt["y"] for pt in route_path["points"]]

        if route_path["is_loop"] and len(xs) >= 3:
            xs.append(xs[0])
            ys.append(ys[0])

        # Subtle white casing under each line for crisp separation
        ax.plot(
            xs,
            ys,
            color="#FFFFFF",
            linewidth=6.5,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=2
        )

        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=4.0,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3
        )

        legend_label = f"{route_name} (Loop)" if route_path["is_loop"] else route_name
        legend_handles.append(
            Line2D(
                [0], [0],
                color=color,
                linewidth=4.0,
                label=legend_label
            )
        )

    # 2. Draw non-interchange visual crossing "bridge gaps"
    # This ensures two crossing lines visibly pass over each other without connecting.
    for crossing in layout.get("visual_crossings", []):
        cx, cy = crossing["x"], crossing["y"]
        seg_a_s1, seg_a_s2 = crossing["segment_a"]
        route_a_id = crossing["route_a"]
        top_color = route_color_lookup.get(route_a_id, "#1E293B")

        p1 = station_positions[seg_a_s1]
        p2 = station_positions[seg_a_s2]
        seg_len = math.hypot(p2["x"] - p1["x"], p2["y"] - p1["y"])

        if seg_len > 1e-6:
            ux = (p2["x"] - p1["x"]) / seg_len
            uy = (p2["y"] - p1["y"]) / seg_len
            half_bridge = min(14.0, seg_len * 0.25)

            bx = [cx - ux * half_bridge, cx + ux * half_bridge]
            by = [cy - uy * half_bridge, cy + uy * half_bridge]

            # White gap masking the lower route at the crossing point
            ax.plot(
                bx,
                by,
                color="#F8FAFC",
                linewidth=9.5,
                solid_capstyle="butt",
                zorder=4
            )
            # Redraw the top route cleanly over the gap
            ax.plot(
                bx,
                by,
                color=top_color,
                linewidth=4.0,
                solid_capstyle="butt",
                zorder=5
            )

    # 3. Draw stations (Regular, Interchange, Isolated)
    station_count = len(network["stations"])
    font_size = 8.5 if station_count <= 35 else (7.5 if station_count <= 65 else 6.5)

    for station in network["stations"]:
        sid = station["id"]
        sname = station["name"]
        stype = station["type"]
        sx = station_positions[sid]["x"]
        sy = station_positions[sid]["y"]

        if stype == "interchange":
            # Prominent double-ring interchange marker
            ax.scatter(
                [sx], [sy],
                s=165,
                facecolor="#FFFFFF",
                edgecolor="#0F172A",
                linewidth=2.6,
                zorder=7
            )
            ax.scatter(
                [sx], [sy],
                s=42,
                facecolor="#0F172A",
                edgecolor="none",
                zorder=8
            )
        elif stype == "isolated":
            # Distinct isolated station marker (not attached to any line)
            ax.scatter(
                [sx], [sy],
                s=95,
                facecolor="#FFFFFF",
                edgecolor="#64748B",
                linewidth=1.8,
                linestyle="--",
                zorder=6
            )
        else:
            # Regular single-route station
            primary_route = station["routes"][0]
            r_color = route_color_lookup.get(primary_route, "#1E293B")
            ax.scatter(
                [sx], [sy],
                s=75,
                facecolor="#FFFFFF",
                edgecolor=r_color,
                linewidth=2.4,
                zorder=6
            )

        # Draw readable station name (no internal IDs)
        dx, dy, ha, va = choose_label_offset(
            sid,
            station_positions,
            neighbor_map,
            canvas_w,
            canvas_h
        )

        ax.annotate(
            sname,
            xy=(sx, sy),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=font_size,
            fontweight="bold" if stype == "interchange" else "medium",
            color="#0F172A",
            bbox=dict(
                boxstyle="round,pad=0.16",
                facecolor="#F8FAFC",
                edgecolor="none",
                alpha=0.82
            ),
            zorder=9
        )

    # 4. Add clean symbol + route legend
    symbol_handles = [
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor="#FFFFFF",
            markeredgecolor="#0F172A",
            markeredgewidth=2.2,
            markersize=9,
            label="Interchange Station"
        )
    ]

    if network["statistics"]["isolated_station_count"] > 0:
        symbol_handles.append(
            Line2D(
                [0], [0],
                marker="o",
                color="none",
                markerfacecolor="#FFFFFF",
                markeredgecolor="#64748B",
                markeredgewidth=1.6,
                markersize=7.5,
                label="Isolated Station"
            )
        )

    all_handles = legend_handles + symbol_handles
    legend = ax.legend(
        handles=all_handles,
        loc="upper left",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        framealpha=0.94,
        fontsize=8.5,
        title="Metro Lines & Symbols",
        title_fontsize=9.0
    )
    legend.set_zorder(12)

    # Save PNG output
    if output_path is None:
        IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        output_path = IMAGE_DIR / f"{network['network_id']}.png"
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(output_path, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)

    print("Metro map PNG saved:", output_path)
    return output_path


# ---------------------------------------------------------
# FIND LATEST SPECIFICATION & LAYOUT
# ---------------------------------------------------------

def find_latest_network_and_layout():
    """Find the most recently generated network JSON and its matching layout JSON."""
    network_files = list(SPECIFICATION_DIR.glob("NET_*.json"))
    if not network_files:
        raise FileNotFoundError("No network specifications found. Run generator.py first.")

    latest_network_file = max(network_files, key=lambda p: p.stat().st_mtime)
    network_id = latest_network_file.stem
    layout_file = LAYOUT_DIR / f"{network_id}_layout.json"

    if not layout_file.is_file():
        raise FileNotFoundError(
            f"Matching layout not found: {layout_file}. Run layout.py first."
        )

    return latest_network_file, layout_file


# ---------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Render a PNG metro network map from specification and layout JSONs."
    )
    parser.add_argument(
        "network_json",
        nargs="?",
        help="Optional path to a network specification JSON file."
    )
    args = parser.parse_args()

    if args.network_json:
        network_file = Path(args.network_json)
        if not network_file.is_absolute():
            network_file = PROJECT_ROOT / network_file
        layout_file = LAYOUT_DIR / f"{network_file.stem}_layout.json"
    else:
        network_file, layout_file = find_latest_network_and_layout()

    from src.network_generator.storage import load_network

    network = load_network(network_file)
    with layout_file.open("r", encoding="utf-8") as f:
        layout = json.load(f)

    print("\nMETRO IMAGE RENDERING")
    print("---------------------")
    print("Network ID:", network["network_id"])
    print("Complexity:", network["complexity_band"])

    saved_png = render_network_image(network, layout)

    print("\nImage rendering completed successfully.")
    print("Saved at:", saved_png)


if __name__ == "__main__":
    main()
    