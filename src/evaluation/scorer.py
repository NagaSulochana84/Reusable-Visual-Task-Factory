"""
INNODATA Track 2
Module 5: Scoring, Error Analysis, and Comparative Report

File: scorer.py

Purpose:
Score model prediction files from Module 4 against verified ground-truth
answer keys from Module 3, diagnose visual-reasoning failure patterns across
cognitive dimensions and complexity bands, and generate a comparative
Markdown + JSON evaluation report.
"""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path


# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VERIFIED_DIR = PROJECT_ROOT / "data" / "verified_dataset"
RESULTS_DIR = PROJECT_ROOT / "data" / "evaluation_results"


# ---------------------------------------------------------
# GROUND-TRUTH LOADER & ANSWER COMPARATOR
# ---------------------------------------------------------

def load_ground_truth_index():
    """
    Load all verified ground-truth answers keyed by question_id from
    NET_*_ground_truth.json files (falling back to benchmark_dataset.jsonl).
    """
    gt_index = {}

    gt_files = sorted(VERIFIED_DIR.glob("NET_*_ground_truth.json"))
    for gt_file in gt_files:
        with gt_file.open("r", encoding="utf-8") as f:
            bundle = json.load(f)
        for ans in bundle.get("answers", []):
            gt_index[ans["question_id"]] = {
                "question_id": ans["question_id"],
                "network_id": bundle["network_id"],
                "complexity_band": bundle["complexity_band"],
                "dimension": ans["dimension"],
                "category": ans["category"],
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
                if qid not in gt_index:
                    gt_index[qid] = {
                        "question_id": qid,
                        "network_id": rec["network_id"],
                        "complexity_band": rec["complexity_band"],
                        "dimension": rec["dimension"],
                        "category": rec.get("category", rec.get("dimension", "General")),
                        "answer_type": rec["answer_type"],
                        "ground_truth": rec["ground_truth"] if "ground_truth" in rec else rec["ground_truth_answer"],
                        "supporting_evidence": {},
                    }

    if not gt_index:
        raise FileNotFoundError("No verified ground-truth files found. Run Module 3 first.")

    return gt_index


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
    """Assign a human-readable diagnostic failure label for error analysis."""
    if category == "visual_crossing_trap":
        return "Visual Crossing Hallucination (mistook bridge crossing for an interchange)"
    if category in {"multihop_intermediate_stop_count", "combined_transfer_and_stop_count"}:
        if isinstance(predicted, int) and isinstance(ground_truth, int):
            diff = predicted - ground_truth
            return f"Multi-Hop Stop Counting Drift (off by {diff:+d} stop(s))"
        return "Multi-Hop Route Tracing Failure"
    if category == "station_closure_reachability":
        return "Failure/Topology Misread (incorrect reachability after station closure)"
    if category in {"valid_interchange_lines", "invalid_transfer_trap", "true_interchange_connection"}:
        return "Interchange Symbol / Line Membership Error"
    if category == "alternative_routes_and_transfers":
        return "Suboptimal Transfer Routing Error"
    if category in {"global_loop_identification", "global_isolated_stations", "unreachable_isolated_station"}:
        return "Global Network Topology Misread"
    return "Visual Recognition / Label Misread"


# ---------------------------------------------------------
# SINGLE-MODEL SCORING & ERROR ANALYSIS
# ---------------------------------------------------------

def score_prediction_file(pred_file, gt_index):
    """Score one Module 4 prediction JSON file and return detailed metrics + errors."""
    with Path(pred_file).open("r", encoding="utf-8") as f:
        pred_bundle = json.load(f)

    predictions = pred_bundle.get("predictions", [])
    total = 0
    correct_count = 0
    partial_sum = 0.0
    total_latency = 0.0

    by_dimension = defaultdict(lambda: {"total": 0, "correct": 0, "partial_sum": 0.0})
    by_complexity = defaultdict(lambda: {"total": 0, "correct": 0, "partial_sum": 0.0})
    failure_mode_counts = defaultdict(int)
    error_cases = []

    for item in predictions:
        qid = item["question_id"]
        if qid not in gt_index:
            continue

        gt_rec = gt_index[qid]
        ans_type = gt_rec["answer_type"]
        pred_val = item["predicted_answer"]
        gt_val = gt_rec["ground_truth"]
        dim = gt_rec["dimension"]
        comp = gt_rec["complexity_band"]
        cat = gt_rec["category"]

        is_correct, p_score = evaluate_single_prediction(pred_val, gt_val, ans_type)

        total += 1
        correct_count += int(is_correct)
        partial_sum += p_score
        total_latency += float(item.get("latency_seconds", 0.0))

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
                "network_id": gt_rec["network_id"],
                "complexity_band": comp,
                "dimension": dim,
                "category": cat,
                "failure_mode": failure_label,
                "predicted_answer": pred_val,
                "ground_truth": gt_val,
                "model_reasoning": item.get("model_reasoning", ""),
            })

    accuracy_pct = round((correct_count / total) * 100, 2) if total else 0.0
    partial_pct = round((partial_sum / total) * 100, 2) if total else 0.0
    avg_latency = round(total_latency / total, 3) if total else 0.0

    dim_summary = {}
    for dim, stats in sorted(by_dimension.items()):
        dim_summary[dim] = {
            "correct": stats["correct"],
            "total": stats["total"],
            "accuracy_pct": round((stats["correct"] / stats["total"]) * 100, 2),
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
        "sample_errors": error_cases[:10],
    }


# ---------------------------------------------------------
# COMPARATIVE REPORT GENERATOR (JSON + MARKDOWN)
# ---------------------------------------------------------

def generate_comparative_reports(scored_models):
    """Write comparative JSON and Markdown reports to data/evaluation_results/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    ranked = sorted(scored_models, key=lambda m: m["overall_accuracy_pct"], reverse=True)

    json_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "models_evaluated": len(ranked),
        "leaderboard": ranked,
    }

    json_out = RESULTS_DIR / "comparative_benchmark_report.json"
    with json_out.open("w", encoding="utf-8") as f:
        json.dump(json_report, f, indent=4, ensure_ascii=False)

    # Build clean Markdown comparative report
    md_lines = [
        "# INNODATA Track 2 — Multimodal Metro Map Benchmark Report",
        "",
        f"**Generated (UTC):** {json_report['generated_at_utc']}  ",
        f"**Models Compared:** {len(ranked)}",
        "",
        "## 1. Overall Model Leaderboard",
        "",
        "| Rank | Provider | Model | Tasks | Exact Match | Accuracy (%) | Partial Score (%) | Avg Latency (s) |",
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
        easy_str = f"{comp['easy']['accuracy_pct']}% ({comp['easy']['correct']}/{comp['easy']['total']})" if "easy" in comp else "N/A"
        med_str = f"{comp['medium']['accuracy_pct']}% ({comp['medium']['correct']}/{comp['medium']['total']})" if "medium" in comp else "N/A"
        hard_str = f"{comp['hard']['accuracy_pct']}% ({comp['hard']['correct']}/{comp['hard']['total']})" if "hard" in comp else "N/A"
        md_lines.append(f"| `{m['model_name']}` | {easy_str} | {med_str} | {hard_str} |")

    md_lines.extend([
        "",
        "## 3. Cognitive Dimension Breakdown & Error Analysis",
        "",
    ])

    for m in ranked:
        md_lines.append(f"### Model: `{m['provider']} / {m['model_name']}`")
        md_lines.append("")
        md_lines.append("**Accuracy by Cognitive Dimension:**")
        for dim, stats in m["accuracy_by_dimension"].items():
            md_lines.append(f"- **{dim}:** {stats['accuracy_pct']}% ({stats['correct']}/{stats['total']})")

        md_lines.append("")
        md_lines.append("**Top Visual Reasoning Failure Modes:**")
        if m["failure_mode_breakdown"]:
            for mode, count in m["failure_mode_breakdown"].items():
                md_lines.append(f"- {mode}: **{count}** error(s)")
        else:
            md_lines.append("- None (100% accuracy)")
        md_lines.append("")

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

    print("\nCOMPARATIVE LEADERBOARD:")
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