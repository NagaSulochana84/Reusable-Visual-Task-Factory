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
    """
    Independently recompute the answer from raw specifications and compare
    against the recorded ground_truth. Returns (is_valid, error_message).
    """
    cat = question["category"]
    gt = question["ground_truth"]
    ev = question.get("supporting_evidence", {})

    station_by_name = {s["name"]: s for s in network["stations"]}
    route_by_name = {r["name"]: r for r in network["routes"]}

    if cat == "visual_recognition_station_count":
        route = route_by_name.get(ev.get("route_name"))
        if not route:
            return False, f"Unknown route '{ev.get('route_name')}'."
        expected = len(set(route["stations"]))
        if gt != expected:
            return False, f"Expected {expected} stations on {route['name']}, got {gt}."

    elif cat == "visual_recognition_line_identification":
        st = station_by_name.get(ev.get("station_name"))
        if not st or len(st["routes"]) != 1:
            return False, f"Station '{ev.get('station_name')}' is not a valid single-route station."
        route_id = st["routes"][0]
        expected_name = next(r["name"] for r in network["routes"] if r["id"] == route_id)
        if gt != expected_name:
            return False, f"Expected '{expected_name}', got '{gt}'."

    elif cat == "visual_crossing_trap":
        ra = route_by_name.get(ev.get("route_a"))
        rb = route_by_name.get(ev.get("route_b"))
        if not ra or not rb:
            return False, "Crossing routes not found in specification."
        shares_station = not set(ra["stations"]).isdisjoint(rb["stations"])
        if shares_station or gt is not False:
            return False, "Visual crossing routes illegally share a station or ground_truth is not False."

    elif cat == "true_interchange_connection":
        ra = route_by_name.get(ev.get("route_a"))
        rb = route_by_name.get(ev.get("route_b"))
        if not ra or not rb:
            return False, "Interchange routes not found."
        shares_station = not set(ra["stations"]).isdisjoint(rb["stations"])
        if shares_station != gt:
            return False, f"Expected {shares_station} for route intersection, got {gt}."

    elif cat == "multihop_intermediate_stop_count":
        route = route_by_name.get(ev.get("route_name"))
        sa = station_by_name.get(ev.get("start_station"))
        sb = station_by_name.get(ev.get("end_station"))
        if not route or not sa or not sb:
            return False, "Route or endpoint stations missing."
        st_list = route["stations"]
        ia, ib = st_list.index(sa["id"]), st_list.index(sb["id"])
        direct_dist = abs(ib - ia)
        if route["is_loop"]:
            direct_dist = min(direct_dist, len(st_list) - direct_dist)
        expected_intermediate = direct_dist - 1
        if gt != expected_intermediate:
            return False, f"Expected {expected_intermediate} intermediate stops, got {gt}."

    elif cat == "valid_interchange_lines":
        st = station_by_name.get(ev.get("station_name"))
        if not st:
            return False, "Interchange station not found."
        route_id_to_name = {r["id"]: r["name"] for r in network["routes"]}
        expected_lines = sorted(route_id_to_name[rid] for rid in st["routes"])
        if sorted(gt) != expected_lines or len(expected_lines) < 2:
            return False, f"Expected interchange lines {expected_lines}, got {gt}."

    elif cat == "invalid_transfer_trap":
        st = station_by_name.get(ev.get("station_name"))
        if not st or len(st["routes"]) != 1 or gt is not False:
            return False, "Invalid transfer trap failed verification."

    elif cat == "unreachable_isolated_station":
        sa = station_by_name.get(ev.get("origin"))
        sb = station_by_name.get(ev.get("destination"))
        if not sa or not sb:
            return False, "Origin or destination missing."
        reachable = nx.has_path(graph, sa["id"], sb["id"])
        if reachable or gt is not False:
            return False, "Expected unreachable isolated station pair."

    elif cat == "alternative_routes_and_transfers":
        sa = station_by_name.get(ev.get("origin"))
        sb = station_by_name.get(ev.get("destination"))
        if not sa or not sb or not nx.has_path(graph, sa["id"], sb["id"]):
            return False, "No path exists between origin and destination."
        from src.question_generator.qa_generator import compute_min_transfers_and_stops
        min_transfers, _, _, _ = compute_min_transfers_and_stops(graph, sa["id"], sb["id"])
        if gt != min_transfers:
            return False, f"Expected {min_transfers} minimum transfers, got {gt}."

    elif cat == "station_closure_reachability":
        closed = station_by_name.get(ev.get("closed_station"))
        sa = station_by_name.get(ev.get("origin"))
        sb = station_by_name.get(ev.get("destination"))
        if not closed or not sa or not sb:
            return False, "Closure stations missing."
        g_copy = graph.copy()
        g_copy.remove_node(closed["id"])
        expected_reach = nx.has_path(g_copy, sa["id"], sb["id"])
        if gt != expected_reach:
            return False, f"Expected post-closure reachability {expected_reach}, got {gt}."

    elif cat == "global_loop_identification":
        expected_loops = sum(1 for r in network["routes"] if r["is_loop"])
        if gt != expected_loops:
            return False, f"Expected {expected_loops} loop routes, got {gt}."

    elif cat == "global_isolated_stations":
        expected_iso = sorted(
            s["name"] for s in network["stations"] if graph.degree(s["id"]) == 0
        )
        if sorted(gt) != expected_iso:
            return False, f"Expected isolated stations {expected_iso}, got {gt}."

    elif cat == "combined_transfer_and_stop_count":
        seq = ev.get("station_sequence", [])
        if len(seq) < 3:
            return False, "Combined reasoning sequence too short."
        for name_a, name_b in zip(seq[:-1], seq[1:]):
            sa = station_by_name.get(name_a)
            sb = station_by_name.get(name_b)
            if not sa or not sb or not graph.has_edge(sa["id"], sb["id"]):
                return False, f"Invalid track segment '{name_a}' -> '{name_b}'."
        expected_stops = len(seq) - 1
        if gt != expected_stops:
            return False, f"Expected {expected_stops} total stops, got {gt}."

    else:
        return False, f"Unrecognized question category: {cat}"

    return True, None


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

        # 1. Clean model-facing prompt (NO ground_truth or supporting_evidence!)
        model_prompts.append({
            "question_id": qid,
            "dimension": q["dimension"],
            "question_text": qtext,
            "expected_answer_type": q["answer_type"]
        })

        # 2. Separated ground-truth answer key
        ground_truths.append({
            "question_id": qid,
            "dimension": q["dimension"],
            "category": q["category"],
            "answer_type": q["answer_type"],
            "ground_truth": q["ground_truth"],
            "supporting_evidence": q["supporting_evidence"],
            "verified": True
        })

        # 3. Combined record for master JSONL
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