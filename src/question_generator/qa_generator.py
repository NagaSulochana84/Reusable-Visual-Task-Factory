"""
INNODATA Track 2
Module 2: Question and Ground-Truth Generation

File: qa_generator.py

Purpose:
Generate 6 unique, high-signal visual reasoning questions and verified
ground-truth answers per metro network image across all 15 cognitive
dimensions, tailored strictly to the structural and geometric features
present in that specific network.

Rules:
- Uses only human-readable station names and route names in questions and answers
  (never internal IDs like S001 or R01).
- Uses a fresh random qa_seed on every run so different questions are sampled
  each time unless --qa-seed is explicitly specified.
- Ground truth is computed deterministically from the NetworkX graph and layout JSON.
"""

import argparse
from collections import deque
import json
import math
from pathlib import Path
import random
import networkx as nx


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPECIFICATION_DIR = PROJECT_ROOT / "data" / "specifications"
LAYOUT_DIR = SPECIFICATION_DIR / "layouts"
VERIFIED_DIR = PROJECT_ROOT / "data" / "verified_dataset"


# ---------------------------------------------------------
# GRAPH & LOOKUP HELPERS
# ---------------------------------------------------------

def build_annotated_graph(network):
    """Build a NetworkX graph with station names and route metadata on edges."""
    graph = nx.Graph()

    for station in network["stations"]:
        graph.add_node(
            station["id"],
            name=station["name"],
            routes=list(station["routes"]),
            station_type=station["type"]
        )

    for conn in network["connections"]:
        graph.add_edge(
            conn["station_a"],
            conn["station_b"],
            routes=list(conn["routes"])
        )

    return graph


def compute_min_transfers_and_stops(graph, start_id, end_id):
    """
    Find the path between start_id and end_id minimizing transfers first,
    then total stops. Returns (min_transfers, min_stops, station_id_path, route_sequence).
    """
    if start_id == end_id:
        return 0, 0, [start_id], []

    if not nx.has_path(graph, start_id, end_id):
        return None, None, [], []

    queue = deque()
    visited = {}

    for neighbor in graph.neighbors(start_id):
        edge_routes = graph.edges[start_id, neighbor]["routes"]
        for r in edge_routes:
            state = (neighbor, r)
            visited[state] = (0, 1)
            queue.append((0, 1, neighbor, r, [start_id, neighbor], [r]))

    best_result = None

    while queue:
        transfers, stops, curr, curr_route, path, r_seq = queue.popleft()

        if best_result is not None and (transfers, stops) >= (best_result[0], best_result[1]):
            continue

        if curr == end_id:
            best_result = (transfers, stops, path, r_seq)
            continue

        for neighbor in graph.neighbors(curr):
            if neighbor in path:
                continue
            edge_routes = graph.edges[curr, neighbor]["routes"]
            for next_route in edge_routes:
                new_transfers = transfers + (0 if next_route == curr_route else 1)
                new_stops = stops + 1
                state = (neighbor, next_route)

                if state not in visited or (new_transfers, new_stops) < visited[state]:
                    visited[state] = (new_transfers, new_stops)
                    new_r_seq = r_seq if next_route == curr_route else r_seq + [next_route]
                    queue.append((
                        new_transfers,
                        new_stops,
                        neighbor,
                        next_route,
                        path + [neighbor],
                        new_r_seq
                    ))

    if best_result is None:
        return None, None, [], []
    return best_result


# ---------------------------------------------------------
# CANDIDATE QUESTION GENERATORS BY COGNITIVE DIMENSION (1-15)
# ---------------------------------------------------------

def _gen_dim1_basic_visual_recognition(network, station_map, route_map, rng):
    """Dimension 1 - Basic Visual Recognition."""
    candidates = []
    regular_stations = [s for s in network["stations"] if s["type"] == "regular"]
    if regular_stations:
        for st in rng.sample(regular_stations, min(2, len(regular_stations))):
            r_name = route_map[st["routes"][0]]["name"]
            candidates.append({
                "dimension": "Dimension 1 - Basic Visual Recognition",
                "category": "visual_recognition_line_identification",
                "question_text": (
                    f"Which metro line serves the station '{st['name']}'?"
                ),
                "answer_type": "string",
                "ground_truth": r_name,
                "supporting_evidence": {
                    "station_id": st["id"],
                    "station_name": st["name"],
                    "route_id": st["routes"][0]
                }
            })

    loop_routes = [r["name"] for r in network["routes"] if r.get("is_loop")]
    if loop_routes:
        candidates.append({
            "dimension": "Dimension 1 - Basic Visual Recognition",
            "category": "global_loop_identification",
            "question_text": (
                "How many metro lines on this map form closed circular loops?"
            ),
            "answer_type": "integer",
            "ground_truth": len(loop_routes),
            "supporting_evidence": {
                "loop_routes": sorted(loop_routes)
            }
        })

    return candidates


def _gen_dim2_line_identification(network, station_map, route_map, rng):
    """Dimension 2 - Line Identification."""
    candidates = []
    routes = list(network["routes"])
    rng.shuffle(routes)

    for route in routes[:2]:
        station_names = [station_map[sid]["name"] for sid in route["stations"]]
        if len(station_names) >= 2:
            sample_st = rng.choice(station_names)
            candidates.append({
                "dimension": "Dimension 2 - Line Identification",
                "category": "line_identification_station_membership",
                "question_text": (
                    f"Does '{sample_st}' lie along the {route['name']}?"
                ),
                "answer_type": "boolean",
                "ground_truth": True,
                "supporting_evidence": {
                    "route_id": route["id"],
                    "route_name": route["name"],
                    "station_name": sample_st
                }
            })

    return candidates


def _gen_dim3_station_counting(network, station_map, rng):
    """Dimension 3 - Station Counting."""
    candidates = []
    routes = list(network["routes"])
    rng.shuffle(routes)

    for route in routes[:3]:
        station_names = [station_map[sid]["name"] for sid in route["stations"]]
        candidates.append({
            "dimension": "Dimension 3 - Station Counting",
            "category": "visual_recognition_station_count",
            "question_text": (
                f"How many distinct stations are located along the {route['name']}?"
            ),
            "answer_type": "integer",
            "ground_truth": len(set(station_names)),
            "supporting_evidence": {
                "route_id": route["id"],
                "route_name": route["name"],
                "is_loop": route.get("is_loop", False),
                "ordered_stations": station_names
            }
        })

    return candidates


def _gen_dim4_neighbour_identification(network, graph, station_map, rng):
    """Dimension 4 - Neighbour Identification."""
    candidates = []
    connected_stations = [s["id"] for s in network["stations"] if graph.degree(s["id"]) > 0]
    rng.shuffle(connected_stations)

    for sid in connected_stations[:2]:
        neigh_names = sorted(station_map[nid]["name"] for nid in graph.neighbors(sid))
        candidates.append({
            "dimension": "Dimension 4 - Neighbour Identification",
            "category": "neighbour_identification_list",
            "question_text": (
                f"Which stations are immediate neighbouring stations directly connected to '{station_map[sid]['name']}'?"
            ),
            "answer_type": "list",
            "ground_truth": neigh_names,
            "supporting_evidence": {
                "station_id": sid,
                "station_name": station_map[sid]["name"],
                "neighbours": neigh_names
            }
        })

    return candidates


def _gen_dim5_connectivity_understanding(network, layout, route_map, rng):
    """Dimension 5 - Connectivity Understanding."""
    candidates = []
    actual_crossings = layout.get("visual_crossings", [])

    for crossing in actual_crossings:
        ra_name = route_map[crossing["route_a"]]["name"]
        rb_name = route_map[crossing["route_b"]]["name"]
        candidates.append({
            "dimension": "Dimension 5 - Connectivity Understanding",
            "category": "visual_crossing_trap",
            "question_text": (
                f"At the point on the map where the {ra_name} and the {rb_name} visually cross each other, "
                f"is there an interchange station connecting these two lines where a passenger can transfer?"
            ),
            "answer_type": "boolean",
            "ground_truth": False,
            "supporting_evidence": {
                "route_a": ra_name,
                "route_b": rb_name,
                "crossing_coordinates": [crossing["x"], crossing["y"]],
                "shared_stations": []
            }
        })

    if network.get("interchanges"):
        for ic in rng.sample(network["interchanges"], min(2, len(network["interchanges"]))):
            if len(ic["routes"]) >= 2:
                ra_id, rb_id = rng.sample(ic["routes"], 2)
                ra_name = route_map[ra_id]["name"]
                rb_name = route_map[rb_id]["name"]
                candidates.append({
                    "dimension": "Dimension 5 - Connectivity Understanding",
                    "category": "true_interchange_connection",
                    "question_text": (
                        f"Do the {ra_name} and the {rb_name} connect at a shared interchange station?"
                    ),
                    "answer_type": "boolean",
                    "ground_truth": True,
                    "supporting_evidence": {
                        "route_a": ra_name,
                        "route_b": rb_name,
                        "interchange_station": ic["station_name"]
                    }
                })

    return candidates


def _gen_dim6_junction_recognition(network, route_map, rng):
    """Dimension 6 - Junction Recognition."""
    candidates = []
    interchanges = list(network.get("interchanges", []))
    if interchanges:
        rng.shuffle(interchanges)
        for ic in interchanges[:2]:
            line_names = sorted(route_map[rid]["name"] for rid in ic["routes"])
            candidates.append({
                "dimension": "Dimension 6 - Junction Recognition",
                "category": "junction_lines_at_station",
                "question_text": (
                    f"Which metro lines meet at the junction station '{ic['station_name']}'?"
                ),
                "answer_type": "list",
                "ground_truth": line_names,
                "supporting_evidence": {
                    "station_id": ic["station_id"],
                    "station_name": ic["station_name"],
                    "routes": line_names
                }
            })

    return candidates


def _gen_dim7_interchange_reasoning(network, station_map, route_map, rng):
    """Dimension 7 - Interchange Reasoning."""
    candidates = []
    regulars = [s for s in network["stations"] if s["type"] == "regular"]
    if regulars and len(network["routes"]) >= 2:
        for reg in rng.sample(regulars, min(2, len(regulars))):
            actual_route_id = reg["routes"][0]
            other_routes = [r for r in network["routes"] if r["id"] != actual_route_id]
            other_route = rng.choice(other_routes)
            candidates.append({
                "dimension": "Dimension 7 - Interchange Reasoning",
                "category": "invalid_transfer_trap",
                "question_text": (
                    f"Can a passenger transfer between the {route_map[actual_route_id]['name']} and "
                    f"the {other_route['name']} at '{reg['name']}'?"
                ),
                "answer_type": "boolean",
                "ground_truth": False,
                "supporting_evidence": {
                    "station_name": reg["name"],
                    "station_type": "regular",
                    "actual_routes": [route_map[actual_route_id]["name"]],
                    "queried_other_route": other_route["name"]
                }
            })

    if network.get("interchanges"):
        for ic in rng.sample(network["interchanges"], min(2, len(network["interchanges"]))):
            line_names = sorted(route_map[rid]["name"] for rid in ic["routes"])
            candidates.append({
                "dimension": "Dimension 7 - Interchange Reasoning",
                "category": "valid_interchange_lines",
                "question_text": (
                    f"Which metro lines intersect and allow transfers at '{ic['station_name']}'?"
                ),
                "answer_type": "list",
                "ground_truth": line_names,
                "supporting_evidence": {
                    "station_id": ic["station_id"],
                    "station_name": ic["station_name"],
                    "routes": line_names
                }
            })

    return candidates


def _gen_dim8_route_existence_detection(network, graph, station_map, rng):
    """Dimension 8 - Route Existence Detection."""
    candidates = []
    station_ids = [s["id"] for s in network["stations"]]
    isolated = network.get("isolated_stations", [])
    connected_nodes = [sid for sid in station_ids if graph.degree(sid) > 0]

    if isolated and connected_nodes:
        iso_id = rng.choice(isolated)
        conn_id = rng.choice(connected_nodes)
        candidates.append({
            "dimension": "Dimension 8 - Route Existence Detection",
            "category": "unreachable_isolated_station",
            "question_text": (
                f"Is it possible to travel from '{station_map[conn_id]['name']}' to "
                f"'{station_map[iso_id]['name']}' using the metro network?"
            ),
            "answer_type": "boolean",
            "ground_truth": False,
            "supporting_evidence": {
                "origin": station_map[conn_id]["name"],
                "destination": station_map[iso_id]["name"],
                "reason": "Destination is an isolated station with no track connections."
            }
        })

    if len(connected_nodes) >= 2:
        sa, sb = rng.sample(connected_nodes, 2)
        reachable = nx.has_path(graph, sa, sb)
        candidates.append({
            "dimension": "Dimension 8 - Route Existence Detection",
            "category": "route_existence_pair",
            "question_text": (
                f"Does a valid connected path exist between '{station_map[sa]['name']}' and "
                f"'{station_map[sb]['name']}' on the metro network?"
            ),
            "answer_type": "boolean",
            "ground_truth": reachable,
            "supporting_evidence": {
                "origin": station_map[sa]["name"],
                "destination": station_map[sb]["name"],
                "reachable": reachable
            }
        })

    return candidates


def _gen_dim9_multihop_tracing(network, station_map, rng):
    """Dimension 9 - Multi-hop Tracing."""
    candidates = []
    long_routes = [r for r in network["routes"] if len(r["stations"]) >= 4]
    rng.shuffle(long_routes)

    for route in long_routes[:3]:
        stations = route["stations"]
        n = len(stations)
        idx_a = 0
        idx_b = n - 1 if not route.get("is_loop", False) else n // 2

        if idx_b - idx_a < 2:
            continue

        intermediate_ids = stations[idx_a + 1: idx_b]
        intermediate_names = [station_map[sid]["name"] for sid in intermediate_ids]
        start_name = station_map[stations[idx_a]]["name"]
        end_name = station_map[stations[idx_b]]["name"]

        candidates.append({
            "dimension": "Dimension 9 - Multi-hop Tracing",
            "category": "multihop_intermediate_stop_count",
            "question_text": (
                f"Following the {route['name']} directly from '{start_name}' to '{end_name}' "
                f"along the shortest segment, how many intermediate stations lie strictly between them?"
            ),
            "answer_type": "integer",
            "ground_truth": len(intermediate_names),
            "supporting_evidence": {
                "route_name": route["name"],
                "start_station": start_name,
                "end_station": end_name,
                "intermediate_stations": intermediate_names
            }
        })

    return candidates


def _gen_dim10_shortest_route_reasoning(network, graph, station_map, rng):
    """Dimension 10 - Shortest Route Reasoning."""
    candidates = []
    connected_nodes = [s["id"] for s in network["stations"] if graph.degree(s["id"]) > 0]
    if len(connected_nodes) < 4:
        return candidates

    seen_pairs = set()
    for _ in range(25):
        sa, sb = rng.sample(connected_nodes, 2)
        key = tuple(sorted((sa, sb)))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)

        if nx.has_path(graph, sa, sb):
            shortest_path = nx.shortest_path(graph, sa, sb)
            stops = len(shortest_path) - 1
            if stops >= 2:
                candidates.append({
                    "dimension": "Dimension 10 - Shortest Route Reasoning",
                    "category": "shortest_route_min_stops",
                    "question_text": (
                        f"What is the minimum number of stops (track segments) on a shortest valid path "
                        f"from '{station_map[sa]['name']}' to '{station_map[sb]['name']}'?"
                    ),
                    "answer_type": "integer",
                    "ground_truth": stops,
                    "supporting_evidence": {
                        "origin": station_map[sa]["name"],
                        "destination": station_map[sb]["name"],
                        "shortest_station_path": [station_map[x]["name"] for x in shortest_path],
                        "min_stops": stops
                    }
                })
                if len(candidates) >= 2:
                    break

    return candidates


def _gen_dim11_alternative_route_reasoning(network, graph, station_map, rng):
    """Dimension 11 - Alternative Route Reasoning."""
    candidates = []
    connected_nodes = [s["id"] for s in network["stations"] if graph.degree(s["id"]) > 0]
    if len(connected_nodes) < 5:
        return candidates

    seen_pairs = set()
    for _ in range(30):
        sa, sb = rng.sample(connected_nodes, 2)
        key = tuple(sorted((sa, sb)))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)

        if nx.has_path(graph, sa, sb):
            simple_paths = []
            for p in nx.all_simple_paths(graph, sa, sb, cutoff=8):
                simple_paths.append(p)
                if len(simple_paths) >= 2:
                    break
            has_alt = len(simple_paths) >= 2
            candidates.append({
                "dimension": "Dimension 11 - Alternative Route Reasoning",
                "category": "alternative_route_exists",
                "question_text": (
                    f"Are there at least two distinct simple alternative routes without repeated stations "
                    f"between '{station_map[sa]['name']}' and '{station_map[sb]['name']}'?"
                ),
                "answer_type": "boolean",
                "ground_truth": has_alt,
                "supporting_evidence": {
                    "origin": station_map[sa]["name"],
                    "destination": station_map[sb]["name"],
                    "sample_paths_found": len(simple_paths),
                    "has_alternative": has_alt
                }
            })
            if len(candidates) >= 2:
                break

    return candidates


def _gen_dim12_minimum_interchange_reasoning(network, graph, station_map, route_map, rng):
    """Dimension 12 - Minimum Interchange Reasoning."""
    candidates = []
    connected_nodes = [s["id"] for s in network["stations"] if graph.degree(s["id"]) > 0]
    if len(connected_nodes) < 6:
        return candidates

    seen_pairs = set()
    for _ in range(30):
        sa, sb = rng.sample(connected_nodes, 2)
        pair_key = tuple(sorted((sa, sb)))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)

        if set(station_map[sa]["routes"]).isdisjoint(station_map[sb]["routes"]):
            transfers, stops, path, r_seq = compute_min_transfers_and_stops(graph, sa, sb)
            if transfers is not None and transfers >= 1:
                candidates.append({
                    "dimension": "Dimension 12 - Minimum Interchange Reasoning",
                    "category": "alternative_routes_and_transfers",
                    "question_text": (
                        f"Assuming all stations and lines are operating normally, what is the minimum number of "
                        f"line transfers required to travel from '{station_map[sa]['name']}' to '{station_map[sb]['name']}'?"
                    ),
                    "answer_type": "integer",
                    "ground_truth": transfers,
                    "supporting_evidence": {
                        "origin": station_map[sa]["name"],
                        "destination": station_map[sb]["name"],
                        "optimal_station_path": [station_map[x]["name"] for x in path],
                        "routes_used": [route_map[r]["name"] for r in r_seq],
                        "total_stops": stops
                    }
                })
                if len(candidates) >= 2:
                    break

    return candidates


def _gen_dim13_distance_calculation(network, graph, layout, station_map, rng):
    """Dimension 13 - Distance Calculation."""
    candidates = []
    station_positions = layout.get("station_positions", {})
    connected_nodes = [
        s["id"] for s in network["stations"]
        if graph.degree(s["id"]) > 0 and s["id"] in station_positions
    ]
    if len(connected_nodes) < 4:
        return candidates

    seen_pairs = set()
    for _ in range(25):
        sa, sb = rng.sample(connected_nodes, 2)
        key = tuple(sorted((sa, sb)))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)

        if nx.has_path(graph, sa, sb):
            path = nx.shortest_path(graph, sa, sb)
            if len(path) >= 3:
                total_px = 0.0
                for u, v in zip(path[:-1], path[1:]):
                    pu, pv = station_positions[u], station_positions[v]
                    total_px += math.hypot(pv["x"] - pu["x"], pv["y"] - pu["y"])
                rounded_dist = round(total_px, 1)
                candidates.append({
                    "dimension": "Dimension 13 - Distance Calculation",
                    "category": "shortest_path_pixel_distance",
                    "question_text": (
                        f"Using the rendered map coordinates, what is the total straight-line segment distance "
                        f"(in pixels, rounded to 1 decimal place) along the shortest station path from "
                        f"'{station_map[sa]['name']}' to '{station_map[sb]['name']}'?"
                    ),
                    "answer_type": "float",
                    "ground_truth": rounded_dist,
                    "supporting_evidence": {
                        "origin": station_map[sa]["name"],
                        "destination": station_map[sb]["name"],
                        "station_path": [station_map[x]["name"] for x in path],
                        "distance_px": rounded_dist
                    }
                })
                if len(candidates) >= 2:
                    break

    return candidates


def _gen_dim14_restricted_route_reasoning(network, graph, station_map, rng):
    """Dimension 14 - Restricted-route Reasoning."""
    candidates = []
    interchanges = list(network.get("interchanges", []))
    if interchanges:
        articulation_set = set(nx.articulation_points(graph))
        rng.shuffle(interchanges)

        for ic in interchanges[:3]:
            closed_id = ic["station_id"]
            closed_name = ic["station_name"]

            reduced_graph = graph.copy()
            reduced_graph.remove_node(closed_id)

            neighbors = list(graph.neighbors(closed_id))
            if len(neighbors) < 2:
                continue

            na, nb = rng.sample(neighbors, 2)
            still_reachable = nx.has_path(reduced_graph, na, nb)

            candidates.append({
                "dimension": "Dimension 14 - Restricted-route Reasoning",
                "category": "station_closure_reachability",
                "question_text": (
                    f"Suppose '{closed_name}' station is temporarily closed and trains cannot pass through it. "
                    f"Can a passenger still travel between '{station_map[na]['name']}' and "
                    f"'{station_map[nb]['name']}' using an alternative path?"
                ),
                "answer_type": "boolean",
                "ground_truth": still_reachable,
                "supporting_evidence": {
                    "closed_station": closed_name,
                    "origin": station_map[na]["name"],
                    "destination": station_map[nb]["name"],
                    "is_graph_articulation_point": closed_id in articulation_set,
                    "still_reachable": still_reachable
                }
            })

    isolated = network.get("isolated_stations", [])
    if isolated:
        iso_names = sorted(station_map[sid]["name"] for sid in isolated)
        candidates.append({
            "dimension": "Dimension 14 - Restricted-route Reasoning",
            "category": "global_isolated_stations",
            "question_text": (
                "Which stations on the map are completely isolated and not connected to any metro line?"
            ),
            "answer_type": "list",
            "ground_truth": iso_names,
            "supporting_evidence": {
                "isolated_station_ids": isolated,
                "isolated_station_names": iso_names
            }
        })

    return candidates


def _gen_dim15_combined_multi_condition_reasoning(network, graph, station_map, route_map, rng):
    """Dimension 15 - Combined Multi-condition Reasoning."""
    candidates = []
    connected_nodes = [s["id"] for s in network["stations"] if graph.degree(s["id"]) > 0]

    if len(connected_nodes) < 6:
        return candidates

    seen_pairs = set()
    for _ in range(35):
        sa, sb = rng.sample(connected_nodes, 2)
        pair_key = tuple(sorted((sa, sb)))
        if pair_key in seen_pairs:
            continue
        seen_pairs.add(pair_key)

        if set(station_map[sa]["routes"]).isdisjoint(station_map[sb]["routes"]):
            transfers, stops, path, r_seq = compute_min_transfers_and_stops(graph, sa, sb)
            if transfers == 1 and len(path) >= 4:
                transfer_station_name = None
                for idx in range(1, len(path) - 1):
                    prev_routes = set(graph.edges[path[idx - 1], path[idx]]["routes"])
                    next_routes = set(graph.edges[path[idx], path[idx + 1]]["routes"])
                    if prev_routes.isdisjoint(next_routes):
                        transfer_station_name = station_map[path[idx]]["name"]
                        break

                if transfer_station_name:
                    start_line = route_map[r_seq[0]]["name"]
                    end_line = route_map[r_seq[1]]["name"]
                    candidates.append({
                        "dimension": "Dimension 15 - Combined Multi-condition Reasoning",
                        "category": "combined_transfer_and_stop_count",
                        "question_text": (
                            f"A passenger starts at '{station_map[sa]['name']}' on the {start_line}, "
                            f"transfers at '{transfer_station_name}' onto the {end_line}, and travels to "
                            f"'{station_map[sb]['name']}' taking the shortest segment along each line. "
                            f"How many total train stops (segments) does this journey take?"
                        ),
                        "answer_type": "integer",
                        "ground_truth": stops,
                        "supporting_evidence": {
                            "origin": station_map[sa]["name"],
                            "transfer_station": transfer_station_name,
                            "destination": station_map[sb]["name"],
                            "start_line": start_line,
                            "end_line": end_line,
                            "station_sequence": [station_map[x]["name"] for x in path],
                            "total_segments": stops
                        }
                    })
                    if len(candidates) >= 2:
                        break

    return candidates


# ---------------------------------------------------------
# MAIN Q&A SUITE GENERATOR (SELECTS 6 BEST QUESTIONS)
# ---------------------------------------------------------

def generate_qa_for_network(network, layout, target_count=6, qa_seed=None):
    """
    Generate a curated set of `target_count` (default 6) diverse, high-signal
    visual reasoning questions and verified ground truths across the 15 dimensions.
    Uses a fresh random qa_seed on every run unless explicitly specified.
    """
    if qa_seed is None:
        qa_seed = random.SystemRandom().randint(100000, 999999999)
    rng = random.Random(qa_seed)

    graph = build_annotated_graph(network)
    station_map = {s["id"]: s for s in network["stations"]}
    route_map = {r["id"]: r for r in network["routes"]}

    pools = [
        _gen_dim1_basic_visual_recognition(network, station_map, route_map, rng),
        _gen_dim2_line_identification(network, station_map, route_map, rng),
        _gen_dim3_station_counting(network, station_map, rng),
        _gen_dim4_neighbour_identification(network, graph, station_map, rng),
        _gen_dim5_connectivity_understanding(network, layout, route_map, rng),
        _gen_dim6_junction_recognition(network, route_map, rng),
        _gen_dim7_interchange_reasoning(network, station_map, route_map, rng),
        _gen_dim8_route_existence_detection(network, graph, station_map, rng),
        _gen_dim9_multihop_tracing(network, station_map, rng),
        _gen_dim10_shortest_route_reasoning(network, graph, station_map, rng),
        _gen_dim11_alternative_route_reasoning(network, graph, station_map, rng),
        _gen_dim12_minimum_interchange_reasoning(network, graph, station_map, route_map, rng),
        _gen_dim13_distance_calculation(network, graph, layout, station_map, rng),
        _gen_dim14_restricted_route_reasoning(network, graph, station_map, rng),
        _gen_dim15_combined_multi_condition_reasoning(network, graph, station_map, route_map, rng),
    ]

    for pool in pools:
        rng.shuffle(pool)

    # Prioritize Dimensions 5-8 (indices 4..7) first so small batches reliably include them
    priority_indices = [4, 5, 6, 7]
    rng.shuffle(priority_indices)

    other_indices = [i for i in range(len(pools)) if i not in set(priority_indices)]
    rng.shuffle(other_indices)

    selected = []
    used_categories = set()

    for idx in priority_indices + other_indices:
        if len(selected) >= target_count:
            break
        for item in pools[idx]:
            if item["category"] not in used_categories:
                selected.append(item)
                used_categories.add(item["category"])
                break

    if len(selected) < target_count:
        for idx in priority_indices + other_indices:
            for item in pools[idx]:
                if len(selected) >= target_count:
                    break
                if item not in selected:
                    selected.append(item)
            if len(selected) >= target_count:
                break

    qa_items = []
    for idx, item in enumerate(selected[:target_count], start=1):
        qa_items.append({
            "question_id": f"{network['network_id']}_Q{idx:02d}",
            "dimension": item["dimension"],
            "category": item["category"],
            "question_text": item["question_text"],
            "answer_type": item["answer_type"],
            "ground_truth": item["ground_truth"],
            "supporting_evidence": item["supporting_evidence"],
        })

    qa_bundle = {
        "network_id": network["network_id"],
        "network_seed": network["seed"],
        "qa_seed": qa_seed,
        "complexity_band": network["complexity_band"],
        "image_filename": f"{network['network_id']}.png",
        "question_count": len(qa_items),
        "questions": qa_items,
    }

    return qa_bundle        

# ---------------------------------------------------------
# FIND LATEST ARTIFACTS & SAVE Q&A
# ---------------------------------------------------------

def find_latest_spec_and_layout():
    """Locate the most recently generated network specification and layout JSON."""
    spec_files = list(SPECIFICATION_DIR.glob("NET_*.json"))
    if not spec_files:
        raise FileNotFoundError("No network specifications found. Run Module 1 first.")

    latest_spec = max(spec_files, key=lambda p: p.stat().st_mtime)
    layout_file = LAYOUT_DIR / f"{latest_spec.stem}_layout.json"

    if not layout_file.is_file():
        raise FileNotFoundError(f"Matching layout not found: {layout_file}")

    return latest_spec, layout_file


def save_qa_bundle(qa_bundle, output_dir=None):
    """Save the generated Q&A ground-truth JSON file."""
    directory = Path(output_dir) if output_dir else VERIFIED_DIR
    directory.mkdir(parents=True, exist_ok=True)

    output_path = directory / f"{qa_bundle['network_id']}_qa.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(qa_bundle, f, indent=4, ensure_ascii=False)

    print("Q&A ground-truth dataset saved:", output_path)
    return output_path


# ---------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate 6 visual reasoning questions and ground truths for a metro map."
    )
    parser.add_argument(
        "network_id",
        nargs="?",
        help="Optional network ID (e.g., NET_2211492762)."
    )
    parser.add_argument(
        "--qa-seed",
        type=int,
        default=None,
        help="Optional seed for reproducible question sampling (defaults to a fresh random seed)."
    )
    args = parser.parse_args()

    if args.network_id:
        net_id = args.network_id.replace(".json", "")
        spec_file = SPECIFICATION_DIR / f"{net_id}.json"
        layout_file = LAYOUT_DIR / f"{net_id}_layout.json"
    else:
        spec_file, layout_file = find_latest_spec_and_layout()

    from src.network_generator.storage import load_network

    network = load_network(spec_file)
    with layout_file.open("r", encoding="utf-8") as f:
        layout = json.load(f)

    print("\nMODULE 2: QUESTION & GROUND-TRUTH GENERATION")
    print("--------------------------------------------")
    print("Network ID:", network["network_id"])
    print("Complexity:", network["complexity_band"])

    qa_bundle = generate_qa_for_network(network, layout, target_count=6, qa_seed=args.qa_seed)
    print("QA Seed:   ", qa_bundle["qa_seed"])
    saved_path = save_qa_bundle(qa_bundle)

    print(f"\nGenerated {qa_bundle['question_count']} Questions:\n")
    for q in qa_bundle["questions"]:
        print(f"[{q['question_id']}] ({q['dimension']})")
        print(f"  Q: {q['question_text']}")
        print(f"  A ({q['answer_type']}): {q['ground_truth']}\n")

    print("Module 2 completed successfully.")
    print("Saved at:", saved_path)


if __name__ == "__main__":
    main()