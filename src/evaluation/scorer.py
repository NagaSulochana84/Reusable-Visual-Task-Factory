"""
INNODATA Track 2
Module 5: Scoring, Error Analysis, and Comparative Report

File: src/evaluation/scorer.py

Purpose:
Score model prediction files from Module 4 against verified ground-truth
answer keys from Module 3, deduplicate runs per (provider, model), diagnose
visual-reasoning failure patterns across cognitive dimensions and complexity
bands, and generate a clean, judge-ready Markdown + JSON benchmark report.
"""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path


# ---------------------------------------------------------
# PROJECT PATHS & TAXONOMY
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VERIFIED_DIR = PROJECT_ROOT / "data" / "verified_dataset"
RESULTS_DIR = PROJECT_ROOT / "data" / "evaluation_results"

ALL_15_DIMENSIONS = [
    "Dimension 1 - Basic Visual Recognition",
    "Dimension 2 - Line Identification",
    "Dimension 3 - Station Counting",
    "Dimension 4 - Neighbour Identification",
    "Dimension 5 - Connectivity Understanding",
    "Dimension 6 - Junction Recognition",
    "Dimension 7 - Interchange Reasoning",
    "Dimension 8 - Route Existence Detection",
    "Dimension 9 - Multi-hop Tracing",
    "Dimension 10 - Shortest Route Reasoning",
    "Dimension 11 - Alternative Route Reasoning",
    "Dimension 12 - Minimum Interchange Reasoning",
    "Dimension 13 - Distance Calculation",
    "Dimension 14 - Restricted-route Reasoning",
    "Dimension 15 - Combined Multi-condition Reasoning",
]


# ---------------------------------------------------------
# GROUND-TRUTH LOADER & ANSWER COMPARATOR
# ---------------------------------------------------------

def load_ground_truth_index():
    """
    Load all verified ground-truth answers keyed by question_id from
    NET_*_ground_truth.json files, NET_*_qa.json files, and benchmark_dataset.jsonl.
    """
    gt_index = {}
    qtext_by_qid = {}

    for qa_file in sorted(VERIFIED_DIR.glob("NET_*_qa.json")):
        with qa_file.open("r", encoding="utf-8") as f:
            qa_bundle = json.load(f)
        for q in qa_bundle.get("questions", []):
            if "question_id" in q and "question_text" in q:
                qtext_by_qid[q["question_id"]] = q["question_text"]

    for gt_file in sorted(VERIFIED_DIR.glob("NET_*_ground_truth.json")):
        with gt_file.open("r", encoding="utf-8") as f:
            bundle = json.load(f)
        for ans in bundle.get("answers", []):
            qid = ans["question_id"]
            gt_index[qid] = {
                "question_id": qid,
                "network_id": bundle["network_id"],
                "complexity_band": bundle["complexity_band"],
                "dimension": ans["dimension"],
                "category": ans["category"],
                "question_text": ans.get("question_text") or qtext_by_qid.get(qid, ""),
                "answer_type": ans["answer_type"],
                "ground_truth": ans["ground_truth"],
                "supporting_evidence": ans.get("supporting_evidence", {}),
            }

    jsonl_file = VERIFIED_DIR / "benchmark_dataset.jsonl"
    if jsonl_file.is_file():
        with jsonl_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                qid = rec["question_id"]
                if rec.get("question_text") and qid not in qtext_by_qid:
                    qtext_by_qid[qid] = rec["question_text"]
                if qid not in gt_index:
                    gt_index[qid] = {
                        "question_id": qid,
                        "network_id": rec["network_id"],
                        "complexity_band": rec["complexity_band"],
                        "dimension": rec["dimension"],
                        "category": rec.get("category", rec.get("dimension", "General")),
                        "question_text": rec.get("question_text") or qtext_by_qid.get(qid, ""),
                        "answer_type": rec["answer_type"],
                        "ground_truth": rec["ground_truth"] if "ground_truth" in rec else rec["ground_truth_answer"],
                        "supporting_evidence": {},
                    }
                elif not gt_index[qid].get("question_text") and rec.get("question_text"):
                    gt_index[qid]["question_text"] = rec["question_text"]

    if not gt_index:
        raise FileNotFoundError("No verified ground-truth files found. Run Module 3 first.")

    return gt_index


def load_generated_questions_by_map():
    """Load generated questions per network_id from NET_*_qa.json when available."""
    questions_by_map = {}
    for qa_file in sorted(VERIFIED_DIR.glob("NET_*_qa.json")):
        with qa_file.open("r", encoding="utf-8") as f:
            bundle = json.load(f)
        net_id = bundle.get("network_id") or qa_file.stem.replace("_qa", "")
        questions_by_map[net_id] = {
            "complexity_band": bundle.get("complexity_band", "unknown"),
            "image_filename": bundle.get("image_filename", f"{net_id}.png"),
            "questions": bundle.get("questions", []),
        }
    return questions_by_map


def evaluate_single_prediction(predicted, ground_truth, answer_type):
    """
    Compare predicted answer against ground_truth using type-aware rules.
    Returns (is_correct: bool, partial_score: float).
    """
    if predicted is None:
        return False, 0.0

    if answer_type == "integer":
        try:
            is_match = (not isinstance(predicted, bool)) and (int(predicted) == int(ground_truth))
            return is_match, 1.0 if is_match else 0.0
        except (ValueError, TypeError):
            return False, 0.0

    if answer_type == "float":
        try:
            if isinstance(predicted, bool):
                return False, 0.0
            is_match = abs(float(predicted) - float(ground_truth)) <= 0.25
            return is_match, 1.0 if is_match else 0.0
        except (ValueError, TypeError):
            return False, 0.0

    if answer_type == "boolean":
        if isinstance(predicted, bool) and isinstance(ground_truth, bool):
            is_match = predicted is ground_truth
            return is_match, 1.0 if is_match else 0.0
        return False, 0.0

    if answer_type == "string":
        is_match = str(predicted).strip().lower() == str(ground_truth).strip().lower()
        return is_match, 1.0 if is_match else 0.0

    if answer_type == "list":
        if not isinstance(predicted, list) or not isinstance(ground_truth, list):
            return False, 0.0
        pred_set = {str(x).strip().lower() for x in predicted if str(x).strip()}
        gt_set = {str(x).strip().lower() for x in ground_truth if str(x).strip()}
        if not gt_set:
            is_match = len(pred_set) == 0
            return is_match, 1.0 if is_match else 0.0
        is_match = pred_set == gt_set
        jaccard = len(pred_set & gt_set) / len(pred_set | gt_set)
        return is_match, round(jaccard, 4)

    is_match = predicted == ground_truth
    return is_match, 1.0 if is_match else 0.0


def classify_failure_mode(category, predicted, ground_truth):
    """Assign a normalized diagnostic failure category for error taxonomy aggregation."""
    if category == "visual_crossing_trap":
        return "Visual Crossing Hallucination (bridge crossing mistaken for interchange)"
    if category in {"multihop_intermediate_stop_count", "combined_transfer_and_stop_count", "shortest_route_min_stops"}:
        return "Multi-Hop Stop Counting & Path Tracing Drift"
    if category == "station_closure_reachability":
        return "Failure / Topology Misread After Station Closure"
    if category in {"valid_interchange_lines", "invalid_transfer_trap", "true_interchange_connection", "junction_lines_at_station"}:
        return "Interchange Symbol & Line Membership Confusion"
    if category in {"alternative_routes_and_transfers", "alternative_route_exists"}:
        return "Suboptimal Transfer Routing Error"
    if category in {"global_loop_identification", "global_isolated_stations", "unreachable_isolated_station", "route_existence_pair"}:
        return "Global Network Topology Misread"
    if category == "shortest_path_pixel_distance":
        return "Distance / Coordinate Calculation Error"
    return "Visual Recognition / Label Misread"


def _format_inline_value(val):
    """Format ground truth or model output cleanly for Markdown lines."""
    if isinstance(val, list):
        return ", ".join(str(x) for x in val) if val else "[]"
    return json.dumps(val, ensure_ascii=False) if isinstance(val, (dict, bool)) or val is None else str(val)


# ---------------------------------------------------------
# SINGLE-MODEL SCORING & ERROR ANALYSIS
# ---------------------------------------------------------

def score_prediction_file(pred_file, gt_index):
    """Score one Module 4 prediction JSON file and return metrics, errors, and evaluated map IDs."""
    with Path(pred_file).open("r", encoding="utf-8") as f:
        pred_bundle = json.load(f)

    # Deduplicate predictions inside a single file by question_id (keep last entry)
    dedup_preds = {}
    for item in pred_bundle.get("predictions", []):
        qid = item.get("question_id")
        if qid and qid in gt_index:
            dedup_preds[qid] = item

    total = 0
    correct_count = 0
    partial_sum = 0.0
    total_latency = 0.0

    by_dimension = defaultdict(lambda: {"total": 0, "correct": 0, "partial_sum": 0.0})
    by_complexity = defaultdict(lambda: {"total": 0, "correct": 0, "partial_sum": 0.0})
    failure_mode_counts = defaultdict(int)
    error_cases = []
    evaluated_map_ids = set()

    for qid in sorted(dedup_preds.keys()):
        item = dedup_preds[qid]
        gt_rec = gt_index[qid]
        ans_type = gt_rec["answer_type"]
        pred_val = item["predicted_answer"]
        gt_val = gt_rec["ground_truth"]
        dim = gt_rec["dimension"]
        comp = gt_rec["complexity_band"]
        cat = gt_rec["category"]
        net_id = gt_rec["network_id"]
        q_text = gt_rec.get("question_text") or item.get("question_text") or item.get("question") or ""

        is_correct, p_score = evaluate_single_prediction(pred_val, gt_val, ans_type)

        total += 1
        correct_count += int(is_correct)
        partial_sum += p_score
        total_latency += float(item.get("latency_seconds", 0.0))
        evaluated_map_ids.add(net_id)

        by_dimension[dim]["total"] += 1
        by_dimension[dim]["correct"] += int(is_correct)
        by_dimension[dim]["partial_sum"] += p_score

        by_complexity[comp]["total"] += 1
        by_complexity[comp]["correct"] += int(is_correct)
        by_complexity[comp]["partial_sum"] += p_score

        if not is_correct:
            failure_label = classify_failure_mode(cat, pred_val, gt_val)
            failure_mode_counts[failure_label] += 1
            error_cases.append({
                "question_id": qid,
                "network_id": net_id,
                "complexity_band": comp,
                "dimension": dim,
                "category": cat,
                "question_text": q_text,
                "failure_mode": failure_label,
                "predicted_answer": pred_val,
                "ground_truth": gt_val,
                "model_reasoning": (item.get("model_reasoning") or "").strip(),
            })

    accuracy_pct = round((correct_count / total) * 100, 2) if total else 0.0
    partial_pct = round((partial_sum / total) * 100, 2) if total else 0.0
    avg_latency = round(total_latency / total, 3) if total else 0.0

    dim_summary = {}
    all_dim_keys = list(ALL_15_DIMENSIONS)
    for d in sorted(by_dimension.keys()):
        if d not in all_dim_keys:
            all_dim_keys.append(d)

    for dim in all_dim_keys:
        stats = by_dimension.get(dim, {"correct": 0, "total": 0})
        tot = stats["total"]
        cor = stats["correct"]
        dim_summary[dim] = {
            "correct": cor,
            "total": tot,
            "accuracy_pct": round((cor / tot) * 100, 2) if tot > 0 else None,
        }

    comp_summary = {}
    for band in ["easy", "medium", "hard"]:
        if band in by_complexity:
            stats = by_complexity[band]
            comp_summary[band] = {
                "correct": stats["correct"],
                "total": stats["total"],
                "accuracy_pct": round((stats["correct"] / stats["total"]) * 100, 2),
            }

    return {
        "provider": pred_bundle.get("provider", "unknown"),
        "model_name": pred_bundle.get("model_name", "unknown"),
        "scope": pred_bundle.get("scope", "unknown"),
        "evaluated_at_utc": pred_bundle.get("evaluated_at_utc", ""),
        "source_file": Path(pred_file).name,
        "evaluated_tasks": total,
        "exact_matches": correct_count,
        "overall_accuracy_pct": accuracy_pct,
        "partial_credit_pct": partial_pct,
        "avg_latency_sec": avg_latency,
        "accuracy_by_complexity": comp_summary,
        "accuracy_by_dimension": dim_summary,
        "failure_mode_breakdown": dict(
            sorted(failure_mode_counts.items(), key=lambda x: x[1], reverse=True)
        ),
        "all_errors": error_cases,
        "evaluated_map_ids": sorted(evaluated_map_ids),
    }


def _deduplicate_scored_models(scored_models):
    """Keep a single canonical entry per (provider, model_name), preferring the fullest/latest run."""
    best_by_model = {}
    for m in scored_models:
        key = (m["provider"], m["model_name"])
        existing = best_by_model.get(key)
        if existing is None:
            best_by_model[key] = m
        else:
            # Prefer larger evaluated task count; break ties by latest timestamp
            if (m["evaluated_tasks"], m.get("evaluated_at_utc", "")) > (
                existing["evaluated_tasks"],
                existing.get("evaluated_at_utc", ""),
            ):
                best_by_model[key] = m
    return list(best_by_model.values())


# ---------------------------------------------------------
# COMPARATIVE REPORT GENERATOR (JSON + MARKDOWN)
# ---------------------------------------------------------

def _build_dynamic_error_taxonomy_section(ranked):
    """
    Dynamically aggregate failure categories across all VLM models (excluding blind baseline)
    and surface concrete qualitative error examples (question_id, question, ground truth, prediction).
    """
    vlm_models = [m for m in ranked if m["provider"] != "blind_baseline"]
    target_models = vlm_models if vlm_models else ranked

    mode_counts = defaultdict(int)
    mode_examples = defaultdict(list)

    for m in target_models:
        for err in m.get("all_errors", []):
            mode = err["failure_mode"]
            mode_counts[mode] += 1
            if len(mode_examples[mode]) < 2:
                mode_examples[mode].append((m["model_name"], err))

    if not mode_counts:
        return ["_Zero errors recorded across evaluated models (100% accuracy)._", ""]

    lines = [
        "| Failure Category | Error Count | Share of VLM Errors |",
        "| :--- | :---: | :---: |",
    ]
    total_vlm_errors = sum(mode_counts.values())
    for mode, count in sorted(mode_counts.items(), key=lambda x: x[1], reverse=True):
        share = round((count / total_vlm_errors) * 100, 1) if total_vlm_errors else 0.0
        lines.append(f"| **{mode}** | {count} | {share}% |")

    lines.extend(["", "### Representative Failure Examples", ""])
    for mode, _ in sorted(mode_counts.items(), key=lambda x: x[1], reverse=True):
        lines.append(f"**{mode}**")
        for model_name, err in mode_examples[mode]:
            gt_str = _format_inline_value(err["ground_truth"])
            pred_str = _format_inline_value(err["predicted_answer"])
            comp = str(err["complexity_band"]).upper()
            reason = err["model_reasoning"] or "No reasoning trace returned."
            lines.append(
                f"- `{err['question_id']}` ({comp} · `{model_name}`): *{err['question_text']}* "
                f"→ Ground Truth: `{gt_str}` | Predicted: `{pred_str}` *(Trace: {reason})*"
            )
        lines.append("")

    return lines


def _build_evaluated_questions_section(ranked):
    """
    Display only the benchmark questions (and ground-truth answers) that were part
    of the active evaluation split, grouped cleanly by map without repeating redundant tables.
    """
    active_map_ids = sorted({net_id for m in ranked for net_id in m.get("evaluated_map_ids", [])})
    if not active_map_ids:
        return ["_No evaluated maps found in the active split._", ""]

    qa_meta_by_map = load_generated_questions_by_map()
    lines = []

    for net_id in active_map_ids:
        meta = qa_meta_by_map.get(net_id, {})
        comp_label = str(meta.get("complexity_band", "unknown")).upper()
        img_name = meta.get("image_filename", f"{net_id}.png")
        q_list = meta.get("questions", [])

        lines.append(f"### Map: `{net_id}` ({comp_label} · Image: `{img_name}`)")
        lines.append("")
        if not q_list:
            lines.append("_Question metadata unavailable for this map._")
            lines.append("")
            continue

        lines.append("| Question ID | Cognitive Dimension | Question | Ground Truth |")
        lines.append("| :--- | :--- | :--- | :--- |")
        for q in q_list:
            qid = q.get("question_id", "")
            dim = q.get("dimension", "Unknown")
            q_text = (q.get("question_text") or "").replace("|", "\\|").replace("\n", " ").strip()
            gt_str = _format_inline_value(q.get("ground_truth"))
            lines.append(f"| `{qid}` | {dim} | {q_text} | `{gt_str}` |")
        lines.append("")

    return lines


def generate_comparative_reports(scored_models):
    """Write deduplicated comparative JSON and Markdown reports to data/evaluation_results/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    deduped = _deduplicate_scored_models(scored_models)
    ranked = sorted(deduped, key=lambda m: m["overall_accuracy_pct"], reverse=True)

    active_maps = sorted({net_id for m in ranked for net_id in m.get("evaluated_map_ids", [])})
    max_tasks = max((m["evaluated_tasks"] for m in ranked), default=0)

    json_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "image_family": "Metro Line Branching & Junction Networks",
        "models_evaluated": len(ranked),
        "active_maps_count": len(active_maps),
        "max_tasks_evaluated": max_tasks,
        "leaderboard": [
            {k: v for k, v in m.items() if k != "all_errors"}
            for m in ranked
        ],
    }

    json_out = RESULTS_DIR / "comparative_benchmark_report.json"
    with json_out.open("w", encoding="utf-8") as f:
        json.dump(json_report, f, indent=4, ensure_ascii=False)

    md_lines = [
        "# INNODATA Track 2 — Multimodal Metro Map Benchmark Report",
        "",
        "**Image Family:** Metro Line Branching & Junction Networks  ",
        f"**Generated (UTC):** {json_report['generated_at_utc']}  ",
        f"**Active Evaluation Split:** {max_tasks} tasks across {len(active_maps)} verified maps  ",
        f"**Models Compared:** {len(ranked)}",
        "",
        "## 1. Overall Model Leaderboard",
        "",
        "| Rank | Provider | Model | Tasks Evaluated | Exact Match | Accuracy (%) | Partial Score (%) | Avg Latency (s) |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for rank, m in enumerate(ranked, start=1):
        md_lines.append(
            f"| {rank} | `{m['provider']}` | `{m['model_name']}` | {m['evaluated_tasks']} | "
            f"{m['exact_matches']}/{m['evaluated_tasks']} | **{m['overall_accuracy_pct']}%** | "
            f"{m['partial_credit_pct']}% | {m['avg_latency_sec']}s |"
        )

    md_lines.extend([
        "",
        "## 2. Accuracy by Network Complexity Band",
        "",
        "| Model | Easy | Medium | Hard |",
        "| :--- | :---: | :---: | :---: |",
    ])

    for m in ranked:
        comp = m["accuracy_by_complexity"]
        easy_str = f"{comp['easy']['accuracy_pct']}% ({comp['easy']['correct']}/{comp['easy']['total']})" if "easy" in comp else "—"
        med_str = f"{comp['medium']['accuracy_pct']}% ({comp['medium']['correct']}/{comp['medium']['total']})" if "medium" in comp else "—"
        hard_str = f"{comp['hard']['accuracy_pct']}% ({comp['hard']['correct']}/{comp['hard']['total']})" if "hard" in comp else "—"
        md_lines.append(f"| `{m['model_name']}` | {easy_str} | {med_str} | {hard_str} |")

    # Section 3: Unified Cognitive Dimension Matrix (only dimensions present in the active split)
    sampled_dims = [
        dim for dim in ALL_15_DIMENSIONS
        if any(m["accuracy_by_dimension"].get(dim, {}).get("total", 0) > 0 for m in ranked)
    ]
    for m in ranked:
        for dim, stats in m["accuracy_by_dimension"].items():
            if stats["total"] > 0 and dim not in sampled_dims:
                sampled_dims.append(dim)

    md_lines.extend([
        "",
        "## 3. Accuracy by Cognitive Dimension",
        "",
    ])
    header_cols = ["Cognitive Dimension"] + [f"`{m['model_name']}`" for m in ranked]
    md_lines.append("| " + " | ".join(header_cols) + " |")
    md_lines.append("| :--- | " + " | ".join([":---:"] * len(ranked)) + " |")

    for dim in sampled_dims:
        row_cells = [f"**{dim}**"]
        for m in ranked:
            stats = m["accuracy_by_dimension"].get(dim, {"total": 0, "correct": 0, "accuracy_pct": None})
            if stats["total"] == 0:
                row_cells.append("—")
            else:
                row_cells.append(f"{stats['accuracy_pct']}% ({stats['correct']}/{stats['total']})")
        md_lines.append("| " + " | ".join(row_cells) + " |")

    # Section 4: Dynamic Error Taxonomy & Representative Qualitative Examples
    md_lines.extend([
        "",
        "## 4. Visual-Spatial Error Taxonomy & Failure Analysis",
        "",
    ])
    md_lines.extend(_build_dynamic_error_taxonomy_section(ranked))

    # Section 5: Clean Benchmark Questions & Ground Truth Reference (no repeated per-model tables)
    md_lines.extend([
        "## 5. Evaluated Benchmark Questions & Ground Truth Reference",
        "",
    ])
    md_lines.extend(_build_evaluated_questions_section(ranked))

    md_out = RESULTS_DIR / "comparative_benchmark_report.md"
    with md_out.open("w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    return json_out, md_out, ranked


# ---------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Module 5: Score model predictions and generate a comparative benchmark report."
    )
    parser.add_argument(
        "prediction_file",
        nargs="?",
        help="Optional specific prediction JSON path. Omit to score and compare ALL runs in evaluation_results/."
    )
    args = parser.parse_args()

    gt_index = load_ground_truth_index()

    if args.prediction_file:
        pred_files = [Path(args.prediction_file)]
    else:
        pred_files = sorted(RESULTS_DIR.glob("*__predictions.json"))

    if not pred_files:
        raise FileNotFoundError("No prediction files found in data/evaluation_results/. Run Module 4 first.")

    print("\nMODULE 5: SCORING, ERROR ANALYSIS & COMPARATIVE REPORT")
    print("------------------------------------------------------")

    scored_models = []
    for pf in pred_files:
        res = score_prediction_file(pf, gt_index)
        scored_models.append(res)
        print(
            f"Scored [{res['provider']} / {res['model_name']}] -> "
            f"{res['exact_matches']}/{res['evaluated_tasks']} ({res['overall_accuracy_pct']}%)"
        )

    json_out, md_out, ranked = generate_comparative_reports(scored_models)

    print("\nCOMPARATIVE LEADERBOARD (DEDUPLICATED):")
    for idx, m in enumerate(ranked, start=1):
        print(
            f"  #{idx} {m['provider']}/{m['model_name']}: "
            f"{m['overall_accuracy_pct']}% exact | {m['partial_credit_pct']}% partial"
        )

    print("\nReports saved:")
    print("  1. JSON Report:    ", json_out)
    print("  2. Markdown Report:", md_out)
    print("\nModule 5 completed successfully.")


if __name__ == "__main__":
    main()