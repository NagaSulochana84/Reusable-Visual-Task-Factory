"""
INNODATA Track 2
Module 3: Task Validation and Dataset Preparation

File: qa_validator.py

Purpose:
1. Independently re-solve and validate every Q&A pair against the raw network JSON,
   layout JSON, and verified PNG image.
2. Separate the verified tasks into:
   - NET_<seed>_model_prompts.json  (Image + Questions ONLY — safe to send to AI models)
   - NET_<seed>_ground_truth.json   (Verified Ground-Truth Answers ONLY — for scoring)
   - benchmark_dataset.jsonl        (Master evaluation dataset)
"""

import argparse
import json
import math
import re
from pathlib import Path
import networkx as nx


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPECIFICATION_DIR = PROJECT_ROOT / "data" / "specifications"
LAYOUT_DIR = SPECIFICATION_DIR / "layouts"
IMAGE_DIR = PROJECT_ROOT / "data" / "generated_images"
VERIFIED_DIR = PROJECT_ROOT / "data" / "verified_dataset"


# ---------------------------------------------------------
# INDEPENDENT GRAPH & ANSWER RE-COMPUTATION
# ---------------------------------------------------------

def _rebuild_graph(network):
    """Independently construct NetworkX graph from raw network JSON."""
    graph = nx.Graph()
    for s in network["stations"]:
        graph.add_node(s["id"], name=s["name"], routes=list(s["routes"]), type=s["type"])
    for c in network["connections"]:
        graph.add_edge(c["station_a"], c["station_b"], routes=list(c["routes"]))
    return graph


def _reverify_question_answer(question, network, layout, graph):
    """Deterministically recompute ground truth from network & layout and compare."""
    cat = question["category"]
    gt = question["ground_truth"]
    ev = question.get("supporting_evidence", {})

    station_by_id = {s["id"]: s for s in network["stations"]}
    station_by_name = {s["name"]: s for s in network["stations"]}
    route_by_id = {r["id"]: r for r in network["routes"]}
    route_by_name = {r["name"]: r for r in network["routes"]}

    if cat == "visual_recognition_line_identification":
        st = station_by_name.get(ev.get("station_name"))
        if not st:
            return False, "Station not found."
        expected = route_by_id[st["routes"][0]]["name"]
        if gt != expected:
            return False, f"Expected {expected}, got {gt}."

    elif cat == "global_loop_identification":
        expected = sum(1 for r in network["routes"] if r.get("is_loop"))
        if gt != expected:
            return False, f"Expected {expected} loops, got {gt}."

    elif cat == "line_identification_station_membership":
        route = route_by_name.get(ev.get("route_name"))
        st = station_by_name.get(ev.get("station_name"))
        if not route or not st:
            return False, "Route or station not found."
        expected = st["id"] in route["stations"]
        if gt is not expected:
            return False, f"Expected {expected}, got {gt}."

    elif cat == "visual_recognition_station_count":
        route = route_by_name.get(ev.get("route_name"))
        if not route:
            return False, "Route not found."
        expected = len({station_by_id[sid]["name"] for sid in route["stations"]})
        if gt != expected:
            return False, f"Expected {expected}, got {gt}."

    elif cat == "neighbour_identification_list":
        st = station_by_name.get(ev.get("station_name"))
        if not st:
            return False, "Station not found."
        expected = sorted(station_by_id[nid]["name"] for nid in graph.neighbors(st["id"]))
        if sorted(gt) != expected:
            return False, f"Expected {expected}, got {gt}."

    elif cat == "visual_crossing_trap":
        ra = route_by_name.get(ev.get("route_a"))
        rb = route_by_name.get(ev.get("route_b"))
        if not ra or not rb:
            return False, "Crossing routes not found."
        shared = set(ra["stations"]) & set(rb["stations"])
        if shared:
            return False, f"Routes actually share stations {shared}; not a false crossing."
        if gt is not False:
            return False, f"Expected False, got {gt}."

    elif cat == "true_interchange_connection":
        ra = route_by_name.get(ev.get("route_a"))
        rb = route_by_name.get(ev.get("route_b"))
        if not ra or not rb:
            return False, "Routes not found."
        shared = set(ra["stations"]) & set(rb["stations"])
        expected = len(shared) > 0
        if gt is not expected:
            return False, f"Expected {expected}, got {gt}."

    elif cat == "junction_lines_at_station":
        st = station_by_name.get(ev.get("station_name"))
        if not st:
            return False, "Junction station not found."
        expected = sorted(route_by_id[rid]["name"] for rid in st["routes"])
        if sorted(gt) != expected:
            return False, f"Expected {expected}, got {gt}."

    elif cat == "invalid_transfer_trap":
        st = station_by_name.get(ev.get("station_name"))
        q_route = route_by_name.get(ev.get("queried_other_route"))
        if not st or not q_route:
            return False, "Station or queried route not found."
        expected = q_route["id"] in st["routes"]
        if gt is not expected:
            return False, f"Expected {expected}, got {gt}."

    elif cat == "valid_interchange_lines":
        st = station_by_name.get(ev.get("station_name"))
        if not st:
            return False, "Interchange station not found."
        expected = sorted(route_by_id[rid]["name"] for rid in st["routes"])
        if sorted(gt) != expected:
            return False, f"Expected {expected}, got {gt}."

    elif cat in {"unreachable_isolated_station", "route_existence_pair"}:
        sa = station_by_name.get(ev.get("origin"))
        sb = station_by_name.get(ev.get("destination"))
        if not sa or not sb:
            return False, "Origin or destination station not found."
        expected = nx.has_path(graph, sa["id"], sb["id"])
        if gt is not expected:
            return False, f"Expected {expected}, got {gt}."

    elif cat == "multihop_intermediate_stop_count":
        route = route_by_name.get(ev.get("route_name"))
        sa = station_by_name.get(ev.get("start_station"))
        sb = station_by_name.get(ev.get("end_station"))
        if not route or not sa or not sb:
            return False, "Route or endpoint stations not found."
        stations = route["stations"]
        ia, ib = stations.index(sa["id"]), stations.index(sb["id"])
        expected = abs(ib - ia) - 1
        if gt != expected:
            return False, f"Expected {expected} intermediate stops, got {gt}."

    elif cat == "shortest_route_min_stops":
        sa = station_by_name.get(ev.get("origin"))
        sb = station_by_name.get(ev.get("destination"))
        if not sa or not sb:
            return False, "Origin or destination station not found."
        expected = len(nx.shortest_path(graph, sa["id"], sb["id"])) - 1
        if gt != expected:
            return False, f"Expected {expected} stops, got {gt}."

    elif cat == "alternative_route_exists":
        sa = station_by_name.get(ev.get("origin"))
        sb = station_by_name.get(ev.get("destination"))
        if not sa or not sb:
            return False, "Origin or destination station not found."
        paths = []
        for p in nx.all_simple_paths(graph, sa["id"], sb["id"], cutoff=8):
            paths.append(p)
            if len(paths) >= 2:
                break
        expected = len(paths) >= 2
        if gt is not expected:
            return False, f"Expected {expected}, got {gt}."

    elif cat == "alternative_routes_and_transfers":
        sa = station_by_name.get(ev.get("origin"))
        sb = station_by_name.get(ev.get("destination"))
        if not sa or not sb:
            return False, "Origin or destination station not found."
        from src.question_generator.qa_generator import compute_min_transfers_and_stops
        transfers, _, _, _ = compute_min_transfers_and_stops(graph, sa["id"], sb["id"])
        if gt != transfers:
            return False, f"Expected {transfers} min transfers, got {gt}."

    elif cat == "shortest_path_pixel_distance":
        import math
        sa = station_by_name.get(ev.get("origin"))
        sb = station_by_name.get(ev.get("destination"))
        positions = layout.get("station_positions", {})
        if not sa or not sb:
            return False, "Origin or destination station not found."
        path = nx.shortest_path(graph, sa["id"], sb["id"])
        total_px = sum(
            math.hypot(positions[v]["x"] - positions[u]["x"], positions[v]["y"] - positions[u]["y"])
            for u, v in zip(path[:-1], path[1:])
        )
        expected = round(total_px, 1)
        if abs(float(gt) - expected) > 0.25:
            return False, f"Expected distance {expected}, got {gt}."

    elif cat == "station_closure_reachability":
        closed = station_by_name.get(ev.get("closed_station"))
        sa = station_by_name.get(ev.get("origin"))
        sb = station_by_name.get(ev.get("destination"))
        if not closed or not sa or not sb:
            return False, "Closed, origin, or destination station not found."
        reduced = graph.copy()
        reduced.remove_node(closed["id"])
        expected = nx.has_path(reduced, sa["id"], sb["id"])
        if gt is not expected:
            return False, f"Expected {expected}, got {gt}."

    elif cat == "global_isolated_stations":
        expected = sorted(station_by_id[sid]["name"] for sid in network.get("isolated_stations", []))
        if sorted(gt) != expected:
            return False, f"Expected isolated stations {expected}, got {gt}."

    elif cat == "combined_transfer_and_stop_count":
        sa = station_by_name.get(ev.get("origin"))
        sb = station_by_name.get(ev.get("destination"))
        if not sa or not sb:
            return False, "Origin or destination station not found."
        from src.question_generator.qa_generator import compute_min_transfers_and_stops
        _, stops, _, _ = compute_min_transfers_and_stops(graph, sa["id"], sb["id"])
        if gt != stops:
            return False, f"Expected {stops} stops, got {gt}."

    else:
        return False, f"Unrecognized question category: {cat}"

    return True, "Verified"


# ---------------------------------------------------------
# FULL TASK SUITE VALIDATION & SEPARATED FILE EXPORT
# ---------------------------------------------------------

def validate_and_split_dataset(network, layout, qa_bundle, image_path, img_report):
    """
    Validate all Q&A tasks and split into:
      1. model_prompts_bundle (Image + Questions ONLY — no ground truth)
      2. ground_truth_bundle  (Verified Ground-Truth Answers + Evidence ONLY)
      3. combined_records     (For master benchmark_dataset.jsonl)
    """
    errors = []

    if not img_report.get("is_valid", False):
        errors.append("Image validation report is not marked valid.")

    if not Path(image_path).is_file():
        errors.append(f"Rendered image missing at {image_path}.")

    graph = _rebuild_graph(network)
    seen_texts = set()
    id_leak_pattern = re.compile(r"\b(S\d{3}|R\d{2}|NET_\d+)\b")

    rel_image_path = str(Path(image_path).relative_to(PROJECT_ROOT))

    model_prompts = []
    ground_truths = []
    combined_records = []

    for q in qa_bundle.get("questions", []):
        qid = q["question_id"]
        qtext = q["question_text"]

        if qtext in seen_texts:
            errors.append(f"{qid}: Duplicate question text detected.")
            continue
        seen_texts.add(qtext)

        if id_leak_pattern.search(qtext) or id_leak_pattern.search(str(q["ground_truth"])):
            errors.append(f"{qid}: Internal technical ID leaked into question or ground truth.")
            continue

        ok, err_msg = _reverify_question_answer(q, network, layout, graph)
        if not ok:
            errors.append(f"{qid}: Ground truth verification failed -> {err_msg}")
            continue

        model_prompts.append({
            "question_id": qid,
            "dimension": q["dimension"],
            "question_text": qtext,
            "expected_answer_type": q["answer_type"]
        })

        ground_truths.append({
            "question_id": qid,
            "dimension": q["dimension"],
            "category": q["category"],
            "answer_type": q["answer_type"],
            "ground_truth": q["ground_truth"],
            "supporting_evidence": q["supporting_evidence"],
            "verified": True
        })

        combined_records.append({
            "question_id": qid,
            "network_id": network["network_id"],
            "complexity_band": network["complexity_band"],
            "image_path": rel_image_path,
            "dimension": q["dimension"],
            "category": q["category"],
            "question_text": qtext,
            "answer_type": q["answer_type"],
            "ground_truth": q["ground_truth"],
            "verified": True
        })

    if errors:
        raise ValueError(
            f"Module 3 task validation failed for {network['network_id']}: {errors}"
        )

    model_prompts_bundle = {
        "network_id": network["network_id"],
        "complexity_band": network["complexity_band"],
        "image_path": rel_image_path,
        "question_count": len(model_prompts),
        "questions": model_prompts
    }

    ground_truth_bundle = {
        "network_id": network["network_id"],
        "seed": network["seed"],
        "complexity_band": network["complexity_band"],
        "image_path": rel_image_path,
        "verified_answer_count": len(ground_truths),
        "answers": ground_truths
    }

    print(f"Task validation successful: {len(combined_records)}/{len(qa_bundle['questions'])} tasks verified.")
    return model_prompts_bundle, ground_truth_bundle, combined_records


def update_master_benchmark_jsonl(network_id, combined_records, jsonl_path=None):
    """Upsert verified tasks into data/verified_dataset/benchmark_dataset.jsonl."""
    if jsonl_path is None:
        jsonl_path = VERIFIED_DIR / "benchmark_dataset.jsonl"

    jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    existing_records = []
    if jsonl_path.is_file():
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("network_id") != network_id:
                    existing_records.append(rec)

    existing_records.extend(combined_records)

    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in existing_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Master benchmark JSONL updated ({len(existing_records)} total tasks): {jsonl_path}")
    return jsonl_path


# ---------------------------------------------------------
# FIND LATEST Q&A BUNDLE
# ---------------------------------------------------------

def find_latest_qa_bundle():
    """Find the most recently created _qa.json file in verified_dataset."""
    qa_files = list(VERIFIED_DIR.glob("NET_*_qa.json"))
    if not qa_files:
        raise FileNotFoundError("No Q&A files found. Run Module 2 (qa_generator.py) first.")
    return max(qa_files, key=lambda p: p.stat().st_mtime)


# ---------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Validate generated Q&A tasks and split into model prompts & ground truth."
    )
    parser.add_argument(
        "network_id",
        nargs="?",
        help="Optional network ID (e.g., NET_2211492762)."
    )
    args = parser.parse_args()

    if args.network_id:
        net_id = args.network_id.replace(".json", "")
        qa_file = VERIFIED_DIR / f"{net_id}_qa.json"
    else:
        qa_file = find_latest_qa_bundle()
        net_id = qa_file.stem.replace("_qa", "")

    spec_file = SPECIFICATION_DIR / f"{net_id}.json"
    layout_file = LAYOUT_DIR / f"{net_id}_layout.json"
    image_file = IMAGE_DIR / f"{net_id}.png"
    img_report_file = VERIFIED_DIR / f"{net_id}_image_validation.json"

    from src.network_generator.storage import load_network

    network = load_network(spec_file)
    with layout_file.open("r", encoding="utf-8") as f:
        layout = json.load(f)
    with qa_file.open("r", encoding="utf-8") as f:
        qa_bundle = json.load(f)
    with img_report_file.open("r", encoding="utf-8") as f:
        img_report = json.load(f)

    print("\nMODULE 3: TASK VALIDATION & DATASET PREPARATION")
    print("-----------------------------------------------")
    print("Network ID:", net_id)

    prompts_bundle, gt_bundle, combined_records = validate_and_split_dataset(
        network, layout, qa_bundle, image_file, img_report
    )

    prompts_path = VERIFIED_DIR / f"{net_id}_model_prompts.json"
    with prompts_path.open("w", encoding="utf-8") as f:
        json.dump(prompts_bundle, f, indent=4, ensure_ascii=False)

    gt_path = VERIFIED_DIR / f"{net_id}_ground_truth.json"
    with gt_path.open("w", encoding="utf-8") as f:
        json.dump(gt_bundle, f, indent=4, ensure_ascii=False)

    jsonl_path = update_master_benchmark_jsonl(net_id, combined_records)

    print("\nSeparated files created:")
    print("  1. Model Input (Image + Questions ONLY):", prompts_path)
    print("  2. Ground Truth Answer Key ONLY:        ", gt_path)
    print("  3. Master Benchmark JSONL:              ", jsonl_path)
    print("\nModule 3 completed successfully.")


if __name__ == "__main__":
    main()