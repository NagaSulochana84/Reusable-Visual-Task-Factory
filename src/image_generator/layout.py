"""
INNODATA Track 2
Module 1: Random Metro Network Generator

File: layout.py

Purpose:
Generate compact, well-proportioned visual coordinates for an existing
metro-network specification without letting disconnected clusters or isolated
stations compress the main network into a corner.
"""

import argparse
import json
import math
from pathlib import Path

import networkx as nx


# ---------------------------------------------------------
# PROJECT PATHS AND CANVAS SETTINGS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPECIFICATION_DIR = PROJECT_ROOT / "data" / "specifications"
LAYOUT_DIR = SPECIFICATION_DIR / "layouts"

CANVAS_WIDTH = 1200
CANVAS_HEIGHT = 900
CANVAS_MARGIN = 90

DEFAULT_LAYOUT_ATTEMPTS = 12


# ---------------------------------------------------------
# GRAPH RECONSTRUCTION
# ---------------------------------------------------------

def build_graph(network):
    """Rebuild the graph from the saved network specification."""
    graph = nx.Graph()

    station_ids = {station["id"] for station in network["stations"]}
    graph.add_nodes_from(station_ids)

    for connection in network["connections"]:
        station_a = connection["station_a"]
        station_b = connection["station_b"]

        if station_a not in station_ids or station_b not in station_ids:
            raise ValueError("Connection references an unknown station.")

        graph.add_edge(station_a, station_b)

    return graph


# ---------------------------------------------------------
# GEOMETRY HELPERS
# ---------------------------------------------------------

def cross_product(vector_a, vector_b):
    """Calculate the 2D cross product."""
    return vector_a[0] * vector_b[1] - vector_a[1] * vector_b[0]


def find_segment_intersection(point_a1, point_a2, point_b1, point_b2):
    """
    Find an intersection strictly inside two line segments.
    Intersections at station endpoints are excluded.
    """
    epsilon = 1e-8

    vector_a = (point_a2[0] - point_a1[0], point_a2[1] - point_a1[1])
    vector_b = (point_b2[0] - point_b1[0], point_b2[1] - point_b1[1])
    difference = (point_b1[0] - point_a1[0], point_b1[1] - point_a1[1])

    denominator = cross_product(vector_a, vector_b)
    if abs(denominator) < epsilon:
        return None

    parameter_a = cross_product(difference, vector_b) / denominator
    parameter_b = cross_product(difference, vector_a) / denominator

    if not (
        epsilon < parameter_a < 1.0 - epsilon
        and epsilon < parameter_b < 1.0 - epsilon
    ):
        return None

    x = point_a1[0] + parameter_a * vector_a[0]
    y = point_a1[1] + parameter_a * vector_a[1]

    return x, y


def get_route_segments(route):
    """Return all consecutive segments belonging to a route."""
    stations = route["stations"]
    segments = list(zip(stations[:-1], stations[1:]))

    if route["is_loop"]:
        segments.append((stations[-1], stations[0]))

    return segments


def detect_visual_crossings(network, positions):
    """
    Detect actual geometric crossings between declared
    non-interchange route pairs.
    """
    route_map = {route["id"]: route for route in network["routes"]}
    candidates = network.get("visual_crossings", [])
    actual_crossings = []

    for candidate in candidates:
        route_a_id = candidate["route_a"]
        route_b_id = candidate["route_b"]

        if route_a_id not in route_map or route_b_id not in route_map:
            raise ValueError("Visual crossing references an unknown route.")

        route_a = route_map[route_a_id]
        route_b = route_map[route_b_id]

        if not set(route_a["stations"]).isdisjoint(route_b["stations"]):
            raise ValueError("Visual crossing candidate shares a station.")

        pair_crossings = []

        for station_a1, station_a2 in get_route_segments(route_a):
            point_a1 = positions[station_a1]
            point_a2 = positions[station_a2]

            for station_b1, station_b2 in get_route_segments(route_b):
                point_b1 = positions[station_b1]
                point_b2 = positions[station_b2]

                intersection = find_segment_intersection(
                    point_a1, point_a2, point_b1, point_b2
                )

                if intersection is None:
                    continue

                x, y = intersection

                duplicate = any(
                    math.dist((x, y), (item["x"], item["y"])) < 1e-7
                    for item in pair_crossings
                )

                if not duplicate:
                    pair_crossings.append({
                        "route_a": route_a_id,
                        "route_b": route_b_id,
                        "segment_a": [station_a1, station_a2],
                        "segment_b": [station_b1, station_b2],
                        "x": x,
                        "y": y,
                        "is_interchange": False
                    })

        actual_crossings.extend(pair_crossings)

    return actual_crossings


# ---------------------------------------------------------
# COMPACT COMPONENT-WISE LAYOUT (NO CORNER SCATTERING)
# ---------------------------------------------------------

def _layout_component(subgraph, comp_seed):
    """Lay out one connected component with normalized unit edge lengths."""
    nodes = sorted(subgraph.nodes())
    n = len(nodes)

    if n == 1:
        return {nodes[0]: (0.0, 0.0)}

    if n == 2:
        return {nodes[0]: (-0.5, 0.0), nodes[1]: (0.5, 0.0)}

    raw = nx.spring_layout(
        subgraph,
        seed=comp_seed,
        iterations=220,
        k=1.65 / math.sqrt(n),
        scale=1.0,
        weight=None
    )

    pos = {u: [float(raw[u][0]), float(raw[u][1])] for u in nodes}

    # Normalize average connected edge length to 1.0 so small and large
    # components share consistent station spacing
    edges = list(subgraph.edges())
    if edges:
        avg_len = sum(
            math.hypot(pos[u][0] - pos[v][0], pos[u][1] - pos[v][1])
            for u, v in edges
        ) / len(edges)
        if avg_len > 1e-6:
            for u in nodes:
                pos[u][0] /= avg_len
                pos[u][1] /= avg_len

    # Gentle repulsion pass so dense hubs don't bunch up
    min_dist = 0.78
    for _ in range(30):
        forces = {u: [0.0, 0.0] for u in nodes}
        for i in range(n):
            u = nodes[i]
            for j in range(i + 1, n):
                v = nodes[j]
                dx = pos[u][0] - pos[v][0]
                dy = pos[u][1] - pos[v][1]
                dist = math.hypot(dx, dy)
                if dist < min_dist:
                    if dist < 1e-6:
                        dx, dy, dist = 0.01, 0.01, 0.014
                    push = (min_dist - dist) * 0.30
                    ux, uy = dx / dist, dy / dist
                    forces[u][0] += ux * push
                    forces[u][1] += uy * push
                    forces[v][0] -= ux * push
                    forces[v][1] -= uy * push
        for u in nodes:
            pos[u][0] += forces[u][0]
            pos[u][1] += forces[u][1]

    cx = sum(pos[u][0] for u in nodes) / n
    cy = sum(pos[u][1] for u in nodes) / n
    return {u: (pos[u][0] - cx, pos[u][1] - cy) for u in nodes}


def build_compact_positions(graph, attempt_seed):
    """
    Lay out each connected component independently and pack secondary
    clusters and isolated stations closely around the primary network
    using station-to-station clearance so nothing flies into a corner.
    """
    components = sorted(
        nx.connected_components(graph),
        key=lambda comp: (-len(comp), sorted(comp)[0])
    )

    combined = {}
    placed_points = []

    anchor_dirs = [
        (0.90, -0.45),
        (-0.85, -0.55),
        (0.85, 0.55),
        (-0.85, 0.55),
        (1.0, 0.0),
        (0.0, -1.0),
        (0.0, 1.0),
        (-1.0, 0.0),
    ]

    min_clearance = 1.45

    for idx, comp in enumerate(components):
        sub = graph.subgraph(comp)
        comp_seed = (attempt_seed + idx * 7919) % (2 ** 32)
        local_pos = _layout_component(sub, comp_seed)

        if idx == 0:
            shift_x, shift_y = 0.0, 0.0
        else:
            dir_x, dir_y = anchor_dirs[(idx - 1) % len(anchor_dirs)]
            norm = math.hypot(dir_x, dir_y)
            dir_x /= norm
            dir_y /= norm

            dist = 0.4
            while True:
                sx = dir_x * dist
                sy = dir_y * dist
                too_close = any(
                    math.hypot((lx + sx) - px, (ly + sy) - py) < min_clearance
                    for (lx, ly) in local_pos.values()
                    for (px, py) in placed_points
                )
                if not too_close:
                    shift_x, shift_y = sx, sy
                    break
                dist += 0.25

        for station_id, (lx, ly) in local_pos.items():
            pt = (lx + shift_x, ly + shift_y)
            combined[station_id] = pt
            placed_points.append(pt)

    return combined


# ---------------------------------------------------------
# COORDINATE TRANSFORMATION
# ---------------------------------------------------------

def create_canvas_transform(positions):
    """
    Create one coordinate transformation for the layout,
    reserving clear space on the left for the route legend.
    """
    if not positions:
        raise ValueError("Cannot create a layout without stations.")

    x_values = [point[0] for point in positions.values()]
    y_values = [point[1] for point in positions.values()]

    minimum_x = min(x_values)
    maximum_x = max(x_values)

    minimum_y = min(y_values)
    maximum_y = max(y_values)

    range_x = max(maximum_x - minimum_x, 1e-9)
    range_y = max(maximum_y - minimum_y, 1e-9)

    left_margin = CANVAS_MARGIN + 75
    right_margin = CANVAS_MARGIN
    top_margin = CANVAS_MARGIN
    bottom_margin = CANVAS_MARGIN

    available_width = CANVAS_WIDTH - (left_margin + right_margin)
    available_height = CANVAS_HEIGHT - (top_margin + bottom_margin)

    scale = min(
        available_width / range_x,
        available_height / range_y
    )

    occupied_width = range_x * scale
    occupied_height = range_y * scale

    offset_x = left_margin + (available_width - occupied_width) / 2.0
    offset_y = bottom_margin + (available_height - occupied_height) / 2.0

    def transform(point):
        x = (point[0] - minimum_x) * scale + offset_x
        y = (point[1] - minimum_y) * scale + offset_y
        return round(x, 2), round(y, 2)

    return transform


# ---------------------------------------------------------
# LAYOUT GENERATION
# ---------------------------------------------------------

def generate_layout(network, attempts=DEFAULT_LAYOUT_ATTEMPTS):
    """Generate one visual layout for a network specification."""
    if attempts < 1:
        raise ValueError("At least one layout attempt is required.")

    graph = build_graph(network)
    if graph.number_of_nodes() == 0:
        raise ValueError("Network contains no stations.")

    route_ids = {route["id"] for route in network["routes"]}
    crossing_candidates = network.get("visual_crossings", [])

    for candidate in crossing_candidates:
        if (
            candidate["route_a"] not in route_ids
            or candidate["route_b"] not in route_ids
        ):
            raise ValueError("Visual crossing references an unknown route.")

    best_positions = None
    best_crossings = []
    best_score = (-1, -1)

    base_seed = int(network["seed"])

    for attempt_index in range(attempts):
        attempt_seed = (base_seed + attempt_index * 104729) % (2 ** 32)
        raw_positions = build_compact_positions(graph, attempt_seed)

        crossings = detect_visual_crossings(network, raw_positions)
        realised_pairs = {
            (crossing["route_a"], crossing["route_b"])
            for crossing in crossings
        }

        score = (len(realised_pairs), len(crossings))

        if score > best_score:
            best_score = score
            best_positions = raw_positions
            best_crossings = crossings

        if len(realised_pairs) == len(crossing_candidates):
            break

    transform = create_canvas_transform(best_positions)
    normalized_positions = {
        station_id: transform(point)
        for station_id, point in best_positions.items()
    }

    # -----------------------------------------------------
    # CONNECTED COMPONENTS
    # -----------------------------------------------------

    components = sorted(
        nx.connected_components(graph),
        key=lambda component: (-len(component), sorted(component)[0])
    )

    component_map = {}
    component_data = []

    for index, component in enumerate(components, start=1):
        component_id = f"C{index:02d}"
        for station_id in component:
            component_map[station_id] = component_id

        component_data.append({
            "id": component_id,
            "stations": sorted(component),
            "station_count": len(component)
        })

    # -----------------------------------------------------
    # STATION COORDINATES
    # -----------------------------------------------------

    station_positions = {}
    for station_id, (x, y) in normalized_positions.items():
        station_positions[station_id] = {
            "x": x,
            "y": y,
            "component": component_map[station_id]
        }

    # -----------------------------------------------------
    # ROUTE GEOMETRY
    # -----------------------------------------------------

    route_paths = []
    for route in network["routes"]:
        route_points = []
        for station_id in route["stations"]:
            x, y = normalized_positions[station_id]
            route_points.append({
                "station_id": station_id,
                "x": x,
                "y": y
            })

        route_paths.append({
            "route_id": route["id"],
            "route_name": route["name"],
            "station_order": list(route["stations"]),
            "is_loop": route["is_loop"],
            "points": route_points
        })

    # -----------------------------------------------------
    # ACTUAL VISUAL CROSSINGS
    # -----------------------------------------------------

    canvas_crossings = []
    for crossing in best_crossings:
        x, y = transform((crossing["x"], crossing["y"]))
        canvas_crossings.append({
            "route_a": crossing["route_a"],
            "route_b": crossing["route_b"],
            "segment_a": crossing["segment_a"],
            "segment_b": crossing["segment_b"],
            "x": x,
            "y": y,
            "is_interchange": False
        })

    realised_pairs = {
        (crossing["route_a"], crossing["route_b"])
        for crossing in best_crossings
    }

    unrealised_candidates = [
        candidate
        for candidate in crossing_candidates
        if (candidate["route_a"], candidate["route_b"]) not in realised_pairs
    ]

    # -----------------------------------------------------
    # FINAL LAYOUT SPECIFICATION
    # -----------------------------------------------------

    layout = {
        "network_id": network["network_id"],
        "seed": network["seed"],
        "layout_algorithm": "Component-Packed NetworkX spring_layout",
        "layout_attempts_requested": attempts,
        "canvas": {
            "width": CANVAS_WIDTH,
            "height": CANVAS_HEIGHT,
            "margin": CANVAS_MARGIN
        },
        "station_positions": station_positions,
        "route_paths": route_paths,
        "components": component_data,
        "visual_crossings": canvas_crossings,
        "unrealised_crossing_candidates": unrealised_candidates,
        "statistics": {
            "station_position_count": len(station_positions),
            "route_path_count": len(route_paths),
            "component_count": len(components),
            "actual_visual_crossing_count": len(canvas_crossings),
            "realised_crossing_pair_count": len(realised_pairs),
            "unrealised_crossing_candidate_count": len(unrealised_candidates)
        }
    }

    validate_layout(network, layout)
    return layout


# ---------------------------------------------------------
# LAYOUT VALIDATION
# ---------------------------------------------------------

def validate_layout(network, layout):
    """Verify that the layout preserves the network specification."""
    expected_station_ids = {station["id"] for station in network["stations"]}
    actual_station_ids = set(layout["station_positions"])

    if actual_station_ids != expected_station_ids:
        raise ValueError("Layout station coordinates do not match the specification.")

    expected_route_map = {route["id"]: route for route in network["routes"]}
    actual_route_map = {route["route_id"]: route for route in layout["route_paths"]}

    if set(actual_route_map) != set(expected_route_map):
        raise ValueError("Layout route paths do not match the specification.")

    for route_id, original_route in expected_route_map.items():
        layout_route = actual_route_map[route_id]

        if layout_route["station_order"] != original_route["stations"]:
            raise ValueError(f"Station order changed for route {route_id}.")

        if layout_route["is_loop"] != original_route["is_loop"]:
            raise ValueError(f"Loop information changed for route {route_id}.")

        point_station_ids = [
            point["station_id"] for point in layout_route["points"]
        ]
        if point_station_ids != original_route["stations"]:
            raise ValueError(f"Route geometry is incomplete for route {route_id}.")

    for station_id, point in layout["station_positions"].items():
        x = point["x"]
        y = point["y"]

        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"Invalid coordinates for station {station_id}.")

        if not (0 <= x <= CANVAS_WIDTH and 0 <= y <= CANVAS_HEIGHT):
            raise ValueError(f"Station {station_id} is outside the canvas.")

    valid_candidate_pairs = {
        (candidate["route_a"], candidate["route_b"])
        for candidate in network.get("visual_crossings", [])
    }

    for crossing in layout["visual_crossings"]:
        pair = (crossing["route_a"], crossing["route_b"])
        if pair not in valid_candidate_pairs:
            raise ValueError("An undeclared visual crossing was detected.")
        if crossing["is_interchange"]:
            raise ValueError("A visual crossing cannot be an interchange.")

    graph = build_graph(network)
    expected_components = {
        frozenset(component)
        for component in nx.connected_components(graph)
    }
    actual_components = {
        frozenset(component["stations"])
        for component in layout["components"]
    }

    if actual_components != expected_components:
        raise ValueError("Layout component information does not match the graph.")

    print("Visual layout validation successful.")
    return True


# ---------------------------------------------------------
# SAVE LAYOUT
# ---------------------------------------------------------

def save_layout(layout):
    """Save the layout separately from the network specification."""
    LAYOUT_DIR.mkdir(parents=True, exist_ok=True)
    file_path = LAYOUT_DIR / f"{layout['network_id']}_layout.json"

    with file_path.open("w", encoding="utf-8") as file:
        json.dump(layout, file, indent=4, ensure_ascii=False)

    print("Layout specification saved:", file_path)
    return file_path


# ---------------------------------------------------------
# FIND LATEST NETWORK SPECIFICATION
# ---------------------------------------------------------

def find_latest_network_specification():
    """Find the latest saved network JSON file."""
    network_files = list(SPECIFICATION_DIR.glob("NET_*.json"))
    if not network_files:
        raise FileNotFoundError("No network specifications found. Run generator.py first.")
    return max(network_files, key=lambda file_path: file_path.stat().st_mtime)


# ---------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate a visual layout for a metro network."
    )
    parser.add_argument(
        "network_json",
        nargs="?",
        help="Optional path to a saved network JSON file."
    )
    args = parser.parse_args()

    if args.network_json:
        network_file = Path(args.network_json)
    else:
        network_file = find_latest_network_specification()

    if not network_file.is_absolute():
        network_file = PROJECT_ROOT / network_file

    if not network_file.is_file():
        raise FileNotFoundError(f"Network specification not found: {network_file}")

    from src.network_generator.storage import load_network

    network = load_network(network_file)

    print("\nVISUAL LAYOUT GENERATION")
    print("------------------------")
    print("Network ID:", network["network_id"])
    print("Complexity:", network["complexity_band"])

    layout = generate_layout(network)
    saved_path = save_layout(layout)

    print("\nLAYOUT STATISTICS")