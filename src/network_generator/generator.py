"""
INNODATA Track 2
Module 1: Random Metro Network Generator

File: generator.py

Purpose:
Generate one mathematically valid metro network per function call.

Supported structural cases:
1. Distributed interchanges (no universal central hub)
2. Branching structures (forks/junctions with degree >= 3)
3. Loop routes (closed ring corridors)
4. Multiple transfer possibilities across corridors
5. Optional isolated stations and disconnected components
6. Declared visual crossings without interchanges

The complexity level is selected automatically via difficulty.py.
The JSON specification is the single source of truth for downstream
layout generation, PNG rendering, and image validation.
"""

import random
import networkx as nx

from src.network_generator.difficulty import (
    generate_random_network_plan
)


# ---------------------------------------------------------
# ROUTE NAMES & COLORS
# ---------------------------------------------------------

ROUTE_NAMES = [
    "Red Line",
    "Blue Line",
    "Green Line",
    "Yellow Line",
    "Orange Line",
    "Purple Line",
    "Pink Line",
    "Brown Line",
    "Cyan Line",
    "Magenta Line",
    "Teal Line",
    "Lime Line"
]


# ---------------------------------------------------------
# STATION NAME COMPONENTS
# ---------------------------------------------------------

NAME_PREFIXES = [
    "Central", "Lake", "River", "Garden", "Hill",
    "Park", "Grand", "North", "South", "East",
    "West", "Royal", "Green", "Silver", "Golden",
    "Maple", "Oak", "Cedar", "Crystal", "Metro"
]

NAME_SUFFIXES = [
    "Park", "Square", "Junction", "Heights", "Road",
    "Gardens", "Market", "Nagar", "Town", "Circle",
    "Plaza", "Valley", "Bridge", "Point", "Colony",
    "Cross", "Center", "Street", "Harbor", "Estate"
]


# ---------------------------------------------------------
# STATION NAME GENERATOR
# ---------------------------------------------------------

def generate_station_names(count, rng):
    """Generate unique fictional station names."""

    all_names = [
        f"{prefix} {suffix}"
        for prefix in NAME_PREFIXES
        for suffix in NAME_SUFFIXES
    ]

    if count > len(all_names):
        raise ValueError("Not enough unique station names.")

    return rng.sample(all_names, count)


# ---------------------------------------------------------
# INTERCHANGE ASSIGNMENT
# ---------------------------------------------------------

def assign_interchanges(
    interchange_ids,
    route_ids,
    max_coverable_routes,
    rng
):
    """
    Assign each interchange to 2 (or occasionally 3) distinct routes.

    Avoids creating a universal central hub and respects the maximum
    number of routes that can receive interchanges given available
    private stations.
    """

    assignments = {
        route_id: []
        for route_id in route_ids
    }

    if not interchange_ids:
        return assignments

    eligible_routes = route_ids.copy()
    rng.shuffle(eligible_routes)
    eligible_routes = eligible_routes[:max(2, max_coverable_routes)]

    uncovered = eligible_routes.copy()
    rng.shuffle(uncovered)

    used_route_pairs = set()

    for station_id in interchange_ids:
        if len(uncovered) >= 2:
            selected_routes = [uncovered.pop(), uncovered.pop()]
        elif len(uncovered) == 1:
            first = uncovered.pop()
            second = rng.choice([r for r in eligible_routes if r != first])
            selected_routes = [first, second]
        else:
            # Prefer route pairs that haven't been paired yet to spread hubs
            all_pairs = [
                (eligible_routes[i], eligible_routes[j])
                for i in range(len(eligible_routes))
                for j in range(i + 1, len(eligible_routes))
            ]
            unused_pairs = [p for p in all_pairs if p not in used_route_pairs]
            pair = rng.choice(unused_pairs if unused_pairs else all_pairs)
            selected_routes = list(pair)

        used_route_pairs.add(tuple(sorted(selected_routes[:2])))

        # Occasionally allow a 3-way interchange hub
        if len(eligible_routes) >= 3 and rng.random() < 0.20:
            remaining = [r for r in eligible_routes if r not in selected_routes]
            if remaining:
                selected_routes.append(rng.choice(remaining))

        for route_id in selected_routes:
            assignments[route_id].append(station_id)

    return assignments


# ---------------------------------------------------------
# ISOLATED STATION POLICY
# ---------------------------------------------------------

def choose_isolated_station_count(
    complexity_band,
    available_stations,
    minimum_required,
    rng
):
    """
    Select an optional number of isolated stations.

    Easy networks avoid isolated stations; medium and hard networks
    may include a small controlled count.
    """

    slack = available_stations - minimum_required
    if slack <= 0 or complexity_band == "easy":
        return 0

    if complexity_band == "medium":
        if rng.random() > 0.35:
            return 0
        return rng.randint(1, min(2, slack))

    if complexity_band == "hard":
        if rng.random() > 0.55:
            return 0
        return rng.randint(1, min(5, slack))

    return 0


# ---------------------------------------------------------
# ROUTE SEQUENCE CONSTRUCTION (NO PARALLEL EDGE OVERLAPS)
# ---------------------------------------------------------

def construct_route_sequences(
    route_ids,
    interchange_assignments,
    private_station_assignments,
    loop_routes,
    rng
):
    """
    Build ordered station sequences for each route.

    Interchanges are interleaved with private stations so that:
    1. Routes follow realistic linear or loop progression rather than
       clustering all interchanges at one end.
    2. Two routes sharing multiple interchanges never connect two
       shared interchanges directly with the exact same parallel edge.
    """

    route_sequences = {}
    used_edges = set()

    for route_id in route_ids:
        interchanges = interchange_assignments[route_id].copy()
        privates = private_station_assignments[route_id].copy()
        is_loop = route_id in loop_routes

        best_sequence = None

        # Attempt several orderings to avoid overlapping edges with prior routes
        for _ in range(30):
            rng.shuffle(interchanges)
            rng.shuffle(privates)

            sequence = _interleave_stations(interchanges, privates, rng)
            edges = _extract_route_edges(sequence, is_loop)

            if not (edges & used_edges):
                best_sequence = sequence
                break

            if best_sequence is None:
                best_sequence = sequence

        route_sequences[route_id] = best_sequence
        used_edges.update(_extract_route_edges(best_sequence, is_loop))

    return route_sequences


def _interleave_stations(interchanges, privates, rng):
    """Distribute interchanges evenly among private stations along a route."""

    if not interchanges:
        return privates

    if not privates:
        return interchanges

    # Create (len(interchanges) + 1) buckets around interchanges
    buckets = [[] for _ in range(len(interchanges) + 1)]

    # Place at least one private station between consecutive interchanges
    # whenever enough private stations exist to prevent direct parallel edges
    private_pool = privates.copy()
    for gap_idx in range(1, len(interchanges)):
        if private_pool:
            buckets[gap_idx].append(private_pool.pop())

    # Distribute remaining private stations randomly across all buckets
    for station_id in private_pool:
        buckets[rng.randrange(len(buckets))].append(station_id)

    sequence = []
    for idx, interchange_id in enumerate(interchanges):
        sequence.extend(buckets[idx])
        sequence.append(interchange_id)
    sequence.extend(buckets[-1])

    return sequence


def _extract_route_edges(stations, is_loop):
    """Return normalized undirected edges for a station sequence."""

    edges = {
        tuple(sorted((a, b)))
        for a, b in zip(stations[:-1], stations[1:])
    }
    if is_loop and len(stations) >= 3:
        edges.add(tuple(sorted((stations[-1], stations[0]))))
    return edges


# ---------------------------------------------------------
# VISUAL CROSSING CANDIDATES
# ---------------------------------------------------------

def generate_visual_crossing_candidates(
    route_sequences,
    rng
):
    """
    Identify pairs of disjoint routes that can cross geometrically
    without sharing an interchange station.
    """

    route_ids = list(route_sequences.keys())
    candidates = []

    for i in range(len(route_ids)):
        for j in range(i + 1, len(route_ids)):
            route_a = route_ids[i]
            route_b = route_ids[j]

            stations_a = set(route_sequences[route_a])
            stations_b = set(route_sequences[route_b])

            if stations_a.isdisjoint(stations_b):
                candidates.append({
                    "route_a": route_a,
                    "route_b": route_b,
                    "is_interchange": False,
                    "layout_required": True
                })

    if not candidates:
        return []

    rng.shuffle(candidates)
    maximum = min(3, len(candidates))

    return candidates[:maximum]


# ---------------------------------------------------------
# GRAPH AND CONNECTION CONSTRUCTION
# ---------------------------------------------------------

def construct_graph(
    station_ids,
    route_sequences,
    loop_routes
):
    """
    Construct the NetworkX graph from ordered route sequences.

    Consecutive stations form edges. Loop routes also connect their
    final station back to their first station.
    """

    graph = nx.Graph()

    for station_id in station_ids:
        graph.add_node(station_id)

    connection_map = {}

    for route_id, stations in route_sequences.items():
        edges = list(zip(stations[:-1], stations[1:]))

        if route_id in loop_routes:
            edges.append((stations[-1], stations[0]))

        for station_a, station_b in edges:
            if station_a == station_b:
                raise ValueError("Self-connections are not allowed.")

            edge = tuple(sorted((station_a, station_b)))
            connection_map.setdefault(edge, [])

            if route_id not in connection_map[edge]:
                connection_map[edge].append(route_id)

    for (station_a, station_b), routes in connection_map.items():
        graph.add_edge(
            station_a,
            station_b,
            routes=routes
        )

    return graph, connection_map


# ---------------------------------------------------------
# NETWORK VALIDATION
# ---------------------------------------------------------

def validate_network(network, expected_plan):
    """
    Independently validate the generated specification against the plan
    and internal structural invariants.
    """

    stations = network["stations"]
    routes = network["routes"]
    connections = network["connections"]
    interchanges = network["interchanges"]

    station_map = {s["id"]: s for s in stations}
    route_map = {r["id"]: r for r in routes}

    station_ids = set(station_map)
    route_ids = set(route_map)

    # 1. Count validation
    if len(stations) != expected_plan["station_count"]:
        raise ValueError("Incorrect station count.")

    if len(routes) != expected_plan["route_count"]:
        raise ValueError("Incorrect route count.")

    if len(interchanges) != expected_plan["interchange_count"]:
        raise ValueError("Incorrect interchange count.")

    # 2. Unique IDs and names
    if len(station_ids) != len(stations):
        raise ValueError("Duplicate station IDs.")

    station_names = [s["name"] for s in stations]
    if len(station_names) != len(set(station_names)):
        raise ValueError("Duplicate station names.")

    if len(route_ids) != len(routes):
        raise ValueError("Duplicate route IDs.")

    # 3. Reconstruct route membership and edges independently
    expected_membership = {sid: [] for sid in station_ids}
    expected_edges = {}

    for route in routes:
        route_id = route["id"]
        route_stations = route["stations"]

        if not isinstance(route.get("is_loop"), bool):
            raise ValueError(f"Route {route_id} missing boolean is_loop.")

        if len(route_stations) < 2:
            raise ValueError(f"Route {route_id} has fewer than two stations.")

        if len(route_stations) != len(set(route_stations)):
            raise ValueError(f"Route {route_id} repeats a station.")

        for station_id in route_stations:
            if station_id not in station_ids:
                raise ValueError(
                    f"Unknown station {station_id} in route {route_id}."
                )
            expected_membership[station_id].append(route_id)

        edges = list(zip(route_stations[:-1], route_stations[1:]))

        if route["is_loop"]:
            if len(route_stations) < 3:
                raise ValueError(
                    f"Loop route {route_id} needs at least three stations."
                )
            edges.append((route_stations[-1], route_stations[0]))

        for station_a, station_b in edges:
            edge = tuple(sorted((station_a, station_b)))
            expected_edges.setdefault(edge, [])
            if route_id not in expected_edges[edge]:
                expected_edges[edge].append(route_id)

    # 4. Station membership consistency
    for station_id, station in station_map.items():
        actual_routes = set(station["routes"])
        reconstructed_routes = set(expected_membership[station_id])

        if actual_routes != reconstructed_routes:
            raise ValueError(f"Route membership mismatch for {station_id}.")

        if not actual_routes:
            if station["type"] != "isolated":
                raise ValueError(
                    f"Station {station_id} is isolated but not marked."
                )
        elif station["type"] == "isolated":
            raise ValueError(
                f"Station {station_id} is incorrectly marked isolated."
            )

    # 5. Connection consistency
    actual_edges = {}

    for connection in connections:
        station_a = connection["station_a"]
        station_b = connection["station_b"]

        if station_a not in station_ids or station_b not in station_ids:
            raise ValueError("Connection references an unknown station.")

        if station_a == station_b:
            raise ValueError("Self-connection found.")

        edge = tuple(sorted((station_a, station_b)))
        if edge in actual_edges:
            raise ValueError("Duplicate connection found.")

        actual_edges[edge] = set(connection["routes"])

    normalized_expected_edges = {
        edge: set(r_list) for edge, r_list in expected_edges.items()
    }

    if actual_edges != normalized_expected_edges:
        raise ValueError("Connection edges do not match route sequences.")

    # 6. Interchange consistency
    expected_interchanges = {
        sid: set(r_list)
        for sid, r_list in expected_membership.items()
        if len(r_list) > 1
    }

    actual_interchanges = {
        item["station_id"]: set(item["routes"])
        for item in interchanges
    }

    if actual_interchanges != expected_interchanges:
        raise ValueError(
            "Interchange information does not match route membership."
        )

    # 7. Rebuild graph and verify component/isolated statistics
    graph = nx.Graph()
    graph.add_nodes_from(station_ids)
    graph.add_edges_from(actual_edges.keys())

    isolated_stations = [
        sid for sid in station_ids if graph.degree(sid) == 0
    ]
    component_count = nx.number_connected_components(graph)

    statistics = network["statistics"]

    if statistics["isolated_station_count"] != len(isolated_stations):
        raise ValueError("Incorrect isolated station statistics.")

    if statistics["component_count"] != component_count:
        raise ValueError("Incorrect connected component statistics.")

    print("Network structural validation successful.")

    return True


# ---------------------------------------------------------
# MAIN NETWORK GENERATOR
# ---------------------------------------------------------

def generate_network(seed=None):
    """
    Generate one random metro network specification.

    Args:
        seed: Optional integer for reproducible generation.

    Returns:
        Complete network specification dictionary.
    """

    if seed is None:
        seed = random.SystemRandom().randint(0, 2**32 - 1)

    rng = random.Random(seed)

    # Select complexity and numerical constraints from difficulty.py
    plan = generate_random_network_plan(seed=seed)

    station_count = plan["station_count"]
    route_count = plan["route_count"]
    interchange_count = plan["interchange_count"]

    available_after_interchanges = station_count - interchange_count

    # Each route requires at least 2 stations total:
    # - A route with >= 1 interchange needs at least 1 private station.
    # - A route with 0 interchanges needs at least 2 private stations.
    # Therefore: covered_routes * 1 + (route_count - covered_routes) * 2 <= available
    # => 2 * route_count - covered_routes <= available
    # => covered_routes >= 2 * route_count - available
    min_covered_routes = max(0, 2 * route_count - available_after_interchanges)
    if min_covered_routes > route_count:
        raise ValueError(
            "The selected network plan has too few stations for the route count."
        )

    route_ids = [f"R{i:02d}" for i in range(1, route_count + 1)]
    route_name_map = dict(zip(route_ids, ROUTE_NAMES[:route_count]))

    station_ids = [f"S{i:03d}" for i in range(1, station_count + 1)]
    interchange_ids = station_ids[:interchange_count]

    # 1. Assign interchanges across routes (ensuring enough routes are covered)
    interchange_assignments = assign_interchanges(
        interchange_ids=interchange_ids,
        route_ids=route_ids,
        max_coverable_routes=route_count,
        rng=rng
    )

    # Guarantee minimum covered routes if random assignment left too many uncovered
    covered_routes = {
        rid for rid in route_ids if interchange_assignments[rid]
    }
    uncovered_routes = [
        rid for rid in route_ids if rid not in covered_routes
    ]

    while len(covered_routes) < min_covered_routes and interchange_ids:
        target_route = uncovered_routes.pop()
        donor_station = rng.choice(interchange_ids)
        if donor_station not in interchange_assignments[target_route]:
            interchange_assignments[target_route].append(donor_station)
            covered_routes.add(target_route)

    # 2. Calculate private station requirements and optional isolated stations
    minimum_private_required = route_count + len(uncovered_routes)

    if available_after_interchanges < minimum_private_required:
        raise ValueError(
            "The selected network plan is structurally infeasible."
        )

    isolated_count = choose_isolated_station_count(
        plan["complexity_band"],
        available_after_interchanges,
        minimum_private_required,
        rng
    )

    private_station_count = available_after_interchanges - isolated_count

    private_station_ids = station_ids[
        interchange_count: interchange_count + private_station_count
    ]
    isolated_station_ids = station_ids[
        interchange_count + private_station_count:
    ]

    # 3. Assign private stations to routes
    private_assignments = {rid: [] for rid in route_ids}
    remaining_private = private_station_ids.copy()
    rng.shuffle(remaining_private)

    for rid in route_ids:
        private_assignments[rid].append(remaining_private.pop())

    for rid in uncovered_routes:
        private_assignments[rid].append(remaining_private.pop())

    for station_id in remaining_private:
        selected_route = rng.choice(route_ids)
        private_assignments[selected_route].append(station_id)

    # 4. Select loop routes BEFORE ordering sequences
    loop_routes = []
    for rid in route_ids:
        total_len = (
            len(interchange_assignments[rid]) + len(private_assignments[rid])
        )
        if total_len >= 3 and rng.random() < 0.25:
            loop_routes.append(rid)

    # 5. Construct ordered route sequences
    route_sequences = construct_route_sequences(
        route_ids=route_ids,
        interchange_assignments=interchange_assignments,
        private_station_assignments=private_assignments,
        loop_routes=loop_routes,
        rng=rng
    )

    # 6. Build NetworkX graph and connection list
    graph, connection_map = construct_graph(
        station_ids,
        route_sequences,
        loop_routes
    )

    # 7. Generate unique station names
    station_names = generate_station_names(station_count, rng)
    station_name_map = dict(zip(station_ids, station_names))

    # 8. Build station specifications
    station_routes = {sid: [] for sid in station_ids}
    for rid, stations in route_sequences.items():
        for sid in stations:
            station_routes[sid].append(rid)

    station_data = []
    for sid in station_ids:
        station_data.append({
            "id": sid,
            "name": station_name_map[sid],
            "routes": station_routes[sid],
            "type": (
                "isolated"
                if not station_routes[sid]
                else "interchange"
                if len(station_routes[sid]) > 1
                else "regular"
            )
        })

    # 9. Build route specifications
    route_data = [
        {
            "id": rid,
            "name": route_name_map[rid],
            "stations": route_sequences[rid],
            "is_loop": rid in loop_routes
        }
        for rid in route_ids
    ]

    # 10. Build connection specifications
    connection_data = [
        {
            "station_a": station_a,
            "station_b": station_b,
            "routes": sorted(routes)
        }
        for (station_a, station_b), routes in connection_map.items()
    ]

    # 11. Build interchange specifications
    interchange_data = [
        {
            "station_id": sid,
            "station_name": station_name_map[sid],
            "routes": station_routes[sid]
        }
        for sid in station_ids
        if len(station_routes[sid]) > 1
    ]

    # 12. Generate visual crossing candidates
    visual_crossings = generate_visual_crossing_candidates(
        route_sequences,
        rng
    )

    # 13. Calculate network statistics
    component_count = nx.number_connected_components(graph)
    isolated_station_count = len(isolated_station_ids)
    branching_station_count = sum(
        1 for sid in graph.nodes if graph.degree(sid) >= 3
    )

    statistics = {
        "station_count": graph.number_of_nodes(),
        "route_count": route_count,
        "connection_count": graph.number_of_edges(),
        "interchange_count": len(interchange_data),
        "isolated_station_count": isolated_station_count,
        "component_count": component_count,
        "branching_station_count": branching_station_count,
        "loop_route_count": len(loop_routes),
        "visual_crossing_candidate_count": len(visual_crossings)
    }

    network = {
        "network_id": f"NET_{seed}",
        "seed": seed,
        "complexity_band": plan["complexity_band"],
        "stations": station_data,
        "routes": route_data,
        "connections": connection_data,
        "interchanges": interchange_data,
        "isolated_stations": isolated_station_ids,
        "visual_crossings": visual_crossings,
        "statistics": statistics
    }

    # 14. Validate complete specification
    validate_network(network, plan)

    return network


# ---------------------------------------------------------
# DIRECT EXECUTION
# ---------------------------------------------------------

if __name__ == "__main__":

    from src.network_generator.storage import save_network

    network = generate_network()

    print("\nGENERATED METRO NETWORK")
    print("-----------------------")
    print("Network ID:", network["network_id"])
    print("Complexity:", network["complexity_band"])

    print("\nStatistics:")
    for key, value in network["statistics"].items():
        print(f"{key}: {value}")

    print("\nRoutes:")
    for route in network["routes"]:
        names = [
            next(
                s["name"]
                for s in network["stations"]
                if s["id"] == sid
            )
            for sid in route["stations"]
        ]
        if route["is_loop"]:
            names.append(names[0])
        print(f"{route['name']} (loop={route['is_loop']}): {' -> '.join(names)}")

    saved_path = save_network(network)

    print("\nGeneration completed successfully.")
    print("Saved at:", saved_path)