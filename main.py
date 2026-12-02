"""
INNODATA Track 2
Main Parallel Pipeline Entry Point (Modules 1 -> 2 -> 3 -> 4 -> 5)

File: main.py

Purpose:
- Runs Modules 1 & 2 in parallel across CPU cores (default: 5 maps + Q&A sets at once)
- Runs Module 3 sequentially in the main process to safely update benchmark_dataset.jsonl
- Runs Modules 4 & 5 to test the AI model and generate evaluation & validation reports
"""

import os
# Force non-GUI Matplotlib backend before any worker process imports pyplot
os.environ["MPLBACKEND"] = "Agg"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

from src.network_generator.generator import generate_network
from src.network_generator.storage import save_network, SPECIFICATION_DIR
from src.image_generator.layout import generate_layout, save_layout, LAYOUT_DIR
from src.image_generator.renderer import render_network_image, IMAGE_DIR
from src.validation.image_validator import validate_rendered_image, VERIFIED_DIR
from src.question_generator.qa_generator import generate_qa_for_network, save_qa_bundle
from src.validation.qa_validator import validate_and_split_dataset, update_master_benchmark_jsonl

try:
    from src.evaluation.model_evaluator import run_model_evaluation, RESULTS_DIR
    from src.evaluation.scorer import (
        load_ground_truth_index,
        score_prediction_file,
        generate_comparative_reports,
    )
    HAS_EVAL_MODULES = True
except ImportError:
    HAS_EVAL_MODULES = False


def _cleanup_failed_artifacts(net_id):
    """Remove intermediate files if a candidate network fails validation."""
    candidates = [
        SPECIFICATION_DIR / f"{net_id}.json",
        LAYOUT_DIR / f"{net_id}_layout.json",
        IMAGE_DIR / f"{net_id}.png",
        VERIFIED_DIR / f"{net_id}_image_validation.json",
        VERIFIED_DIR / f"{net_id}_qa.json",
    ]
    for path in candidates:
        if path.is_file():
            path.unlink()


def _worker_generate_map_and_qa(seed=None, target_questions=6, max_retries=5):
    """
    Parallel worker (Modules 1 & 2):
    Generates network, layout, PNG image, image validation report, and Q&A bundle.
    Each worker writes only to its own unique NET_<seed> files.
    """
    attempts = 1 if seed is not None else max_retries
    last_error = None

    for _ in range(1, attempts + 1):
        network = generate_network(seed=seed)
        net_id = network["network_id"]

        try:
            # --- MODULE 1: Generation, Layout, Rendering, Image Validation ---
            save_network(network)
            layout = generate_layout(network)
            save_layout(layout)

            image_path = render_network_image(network, layout)
            img_report = validate_rendered_image(network, layout, image_path)

            VERIFIED_DIR.mkdir(parents=True, exist_ok=True)
            img_report_path = VERIFIED_DIR / f"{net_id}_image_validation.json"
            with img_report_path.open("w", encoding="utf-8") as f:
                json.dump(img_report, f, indent=4, ensure_ascii=False)

            # --- MODULE 2: Question & Ground-Truth Generation ---
            qa_bundle = generate_qa_for_network(network, layout, target_count=target_questions)
            save_qa_bundle(qa_bundle)

            return {
                "network": network,
                "layout": layout,
                "image_path": str(image_path),
                "img_report": img_report,
                "qa_bundle": qa_bundle,
            }

        except ValueError as err:
            last_error = err
            _cleanup_failed_artifacts(net_id)

    raise RuntimeError(f"Worker failed to generate a valid network after {attempts} attempt(s): {last_error}")


def main():
    parser = argparse.ArgumentParser(
        description="Run the INNODATA Track 2 Visual Task Factory in parallel."
    )
    parser.add_argument(
        "--count",
        type=int,
        default=5,
        help="Number of complete verified networks + Q&A sets to generate in parallel (default: 5)."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=5,
        help="Maximum parallel worker processes for Modules 1 & 2 (default: 5)."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional fixed network seed (only used when --count is 1)."
    )
    parser.add_argument(
        "--provider",
        choices=["auto", "gemini", "openai", "blind_baseline"],
        default="auto",
        help="Evaluation provider for Module 4 (default: auto-detect API key or use blind_baseline)."
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model name (e.g., gemini-2.5-flash or gpt-4o)."
    )
    args = parser.parse_args()

    if args.count < 1:
        raise ValueError("--count must be at least 1.")

    max_workers = min(args.count, max(1, args.workers), os.cpu_count() or 4)
    seeds = [args.seed] if (args.count == 1 and args.seed is not None) else [None] * args.count

    print(f"\nRUNNING PARALLEL PIPELINE FOR {args.count} NETWORK(S) ({max_workers} WORKERS)")
    print("=" * 68)

    # --- STEP 1 (PARALLEL): Generate & Validate 5 Maps + Q&A Sets Simultaneously ---
    worker_outputs = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_worker_generate_map_and_qa, seed=s) for s in seeds]
        for future in as_completed(futures):
            item = future.result()
            worker_outputs.append(item)
            net_id = item["network"]["network_id"]
            band = item["network"]["complexity_band"].upper()
            print(f"  [Ready {len(worker_outputs)}/{args.count}] {net_id} ({band}) -> {item['image_path']}")

    # --- STEP 2 (MODULE 3): Independent Task Validation & Master JSONL Merge ---
    print("\nRunning Module 3: Validating tasks & updating benchmark_dataset.jsonl...")
    jsonl_path = None
    for item in worker_outputs:
        network = item["network"]
        net_id = network["network_id"]
        prompts_bundle, gt_bundle, combined_records = validate_and_split_dataset(
            network,
            item["layout"],
            item["qa_bundle"],
            Path(item["image_path"]),
            item["img_report"],
        )

        prompts_path = VERIFIED_DIR / f"{net_id}_model_prompts.json"
        with prompts_path.open("w", encoding="utf-8") as f:
            json.dump(prompts_bundle, f, indent=4, ensure_ascii=False)

        gt_path = VERIFIED_DIR / f"{net_id}_ground_truth.json"
        with gt_path.open("w", encoding="utf-8") as f:
            json.dump(gt_bundle, f, indent=4, ensure_ascii=False)

        jsonl_path = update_master_benchmark_jsonl(net_id, combined_records)

    print(f"  -> Master Dataset Updated: {jsonl_path}")

    # --- STEP 3 (MODULES 4 & 5): Model Testing, Evaluation & Validation Report ---
    if not HAS_EVAL_MODULES:
        print("\nModules 1-3 completed! (Copy src/evaluation/ into this folder to also auto-run Modules 4 & 5.)")
        return
    if args.provider == "auto":
        if os.environ.get("GEMINI_API_KEY"):
            provider, model_name = "gemini", args.model or "gemini-3.5-flash-lite"
        elif os.environ.get("OPENAI_API_KEY"):
            provider, model_name = "openai", args.model or "gpt-4o"
        else:
            provider, model_name = "blind_baseline", "blind-text-only"
    elif args.provider == "blind_baseline":
        provider, model_name = "blind_baseline", "blind-text-only"
    else:
        provider = args.provider
        model_name = args.model or ("gemini-3.5-flash-lite" if provider == "gemini" else "gpt-4o")

    eval_scope_net_id = worker_outputs[0]["network"]["network_id"] if args.count == 1 else None
    generated_ids = [item["network"]["network_id"] for item in worker_outputs]
    run_model_evaluation(
        provider=provider,
        model_name=model_name,
        network_ids=generated_ids,
        fallback_model="gemini-3.1-flash-lite" if provider == "gemini" else None,
    )

    gt_index = load_ground_truth_index()
    pred_files = sorted(RESULTS_DIR.glob("*__predictions.json"))
    scored_models = [score_prediction_file(pf, gt_index) for pf in pred_files]
    json_report, md_report, _ = generate_comparative_reports(scored_models)

    print("\n" + "=" * 68)
    print(f"FULL PARALLEL PIPELINE COMPLETED ({len(worker_outputs)} MAPS)")
    print(f"  -> Dataset JSONL:   {jsonl_path}")
    print(f"  -> JSON Report:     {json_report}")
    print(f"  -> Markdown Report: {md_report}")
    print("=" * 68)


if __name__ == "__main__":
    main()