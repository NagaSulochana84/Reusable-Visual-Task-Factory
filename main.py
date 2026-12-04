"""
INNODATA Track 2
Main Parallel Pipeline Entry Point (Modules 1 -> 2 -> 3 -> 4 -> 5)

File: main.py

Purpose:
- Runs Modules 1 & 2 in parallel across CPU cores (default: 5 maps + 6 Q&A each)
- Runs Module 3 sequentially in the main process to safely update benchmark_dataset.jsonl
- Runs Module 4 per-map batched multimodal evaluation on the generated batch
- Runs Module 5 scoring, cognitive-dimension breakdown, error taxonomy, and comparative reporting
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

# Direct imports so any missing dependency or file raises an explicit error immediately
from src.evaluation.model_evaluator import run_model_evaluation, RESULTS_DIR
from src.evaluation.scorer import (
    load_ground_truth_index,
    score_prediction_file,
    generate_comparative_reports,
)


def _load_dotenv_if_present():
    """Load key=value pairs from .env (handling Windows UTF-8 BOM and GOOGLE_API_KEY alias)."""
    root_dir = Path(__file__).resolve().parent
    candidates = [
        root_dir / ".env",
        root_dir / ".env.txt",
        Path.cwd() / ".env",
    ]
    loaded_from = None
    for env_path in candidates:
        if env_path.is_file():
            for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and val and key not in os.environ:
                    os.environ[key] = val
            loaded_from = env_path
            break

    # Support GOOGLE_API_KEY as an automatic fallback alias for GEMINI_API_KEY
    if not os.environ.get("GEMINI_API_KEY") and os.environ.get("GOOGLE_API_KEY"):
        os.environ["GEMINI_API_KEY"] = os.environ["GOOGLE_API_KEY"]

    if os.environ.get("GEMINI_API_KEY"):
        src_msg = f"from {loaded_from.name}" if loaded_from else "from system environment"
        print(f"  [Auth] GEMINI_API_KEY detected ({src_msg}).")
    else:
        print(f"  [Auth Warning] GEMINI_API_KEY not found in {[str(p) for p in candidates]}.")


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

def _resolve_evaluation_targets(args):
    """
    Determine all (provider, model_name, fallback_model) runs Module 4 should execute.
    Always includes blind-text-only baseline in auto mode so visual grounding delta is measured.
    """
    if args.provider == "blind_baseline":
        return [("blind_baseline", "blind-text-only", None)]

    default_gemini_models = (
        "gemini-4-hydrogen,gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite"
    )

    if args.provider == "gemini":
        raw = args.models or os.environ.get("GEMINI_MODELS", default_gemini_models)
        models = [m.strip() for m in raw.split(",") if m.strip()]
        return [("gemini", m, "gemini-3.1-flash-lite") for m in models]

    if args.provider == "openai":
        raw = args.models or os.environ.get("OPENAI_MODELS", "gpt-4o")
        models = [m.strip() for m in raw.split(",") if m.strip()]
        return [("openai", m, None) for m in models]

    # args.provider == "auto" -> evaluate configured VLMs + blind baseline
    targets = []
    if os.environ.get("GEMINI_API_KEY"):
        raw_gemini = args.models or os.environ.get("GEMINI_MODELS", default_gemini_models)
        for m in [x.strip() for x in raw_gemini.split(",") if x.strip()]:
            targets.append(("gemini", m, "gemini-3.1-flash-lite"))

    if os.environ.get("OPENAI_API_KEY"):
        raw_openai = os.environ.get("OPENAI_MODELS", "gpt-4o")
        for m in [x.strip() for x in raw_openai.split(",") if x.strip()]:
            targets.append(("openai", m, None))

    if not targets:
        print("  [Note] No GEMINI_API_KEY or OPENAI_API_KEY detected; running blind_baseline only.")

    targets.append(("blind_baseline", "blind-text-only", None))
    return targets


def main():
    _load_dotenv_if_present()

    parser = argparse.ArgumentParser(
        description="Run the complete INNODATA Track 2 Visual Task Factory end-to-end (Modules 1 -> 5)."
    )
    parser.add_argument(
    "--count", "-n",
    type=int,
    default=5,
    help="Number of metro maps to generate and evaluate (default: 5)",
    )

    parser.add_argument(
    "--models",
    type=str,
    default=None,
    help="Comma-separated Gemini models to run (overrides GEMINI_MODELS in .env)",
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
        help="Evaluation provider for Module 4 (default: auto-detect configured API keys + blind baseline)."
    )
    parser.add_argument(
        "--eval-all-existing",
        action="store_true",
        help="Evaluate all existing maps in verified_dataset/ instead of only the newly generated batch."
    )
    args = parser.parse_args()

    if args.count < 1:
        raise ValueError("--count must be at least 1.")

    max_workers = min(args.count, max(1, args.workers), os.cpu_count() or 4)
    seeds = [args.seed] if (args.count == 1 and args.seed is not None) else [None] * args.count

    print(f"\nRUNNING PARALLEL PIPELINE FOR {args.count} NETWORK(S) ({max_workers} WORKERS)")
    print("=" * 68)

    # --- STEP 1 (PARALLEL): Generate & Validate Maps + Q&A Sets Simultaneously ---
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

    # --- STEP 3 (MODULES 4 & 5): Per-Map Model Testing & Comparative Report ---
    target_network_ids = None if args.eval_all_existing else [item["network"]["network_id"] for item in worker_outputs]
    eval_targets = _resolve_evaluation_targets(args)

    # Clear stale prediction files from earlier runs so the report reflects the current active split cleanly
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for stale_pred in RESULTS_DIR.glob("*__predictions.json"):
        stale_pred.unlink(missing_ok=True)

    for provider, model_name, fallback_model in eval_targets:
        run_model_evaluation(
            provider=provider,
            model_name=model_name,
            network_ids=target_network_ids,
            fallback_model=fallback_model,
            overwrite=True,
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