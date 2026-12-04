"""
INNODATA Track 2
Module 4: Multimodal AI Model Evaluation (Per-Map Batched + Auto-Failover)

File: src/evaluation/model_evaluator.py
"""

import argparse
import base64
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VERIFIED_DIR = PROJECT_ROOT / "data" / "verified_dataset"
RESULTS_DIR = PROJECT_ROOT / "data" / "evaluation_results"

SYSTEM_INSTRUCTION = (
    "You are an expert visual transit-map analyst. Examine the provided metro map image "
    "carefully, including the legend, colored lines, station labels, double-ring interchange "
    "markers, and dashed isolated-station markers. Note that two lines crossing visually "
    "WITHOUT a double-ring interchange circle do NOT allow transfers. "
    "Return ONLY valid JSON mapping each question_id to {\"reasoning\": \"...\", \"answer\": ...} "
    "matching each question's exact expected_answer_type (integer, boolean, string, or list)."
)

def query_gemini_batch(image_path, prompt_text, model_name, max_retries=2, fallback_model=None):
    """Query Google Gemini Vision once per map with exponential backoff across a model fallback chain."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY is not set. Run: $env:GEMINI_API_KEY='your_key_here'")

    from google import genai
    from google.genai import types

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=60000),
    )
    image_bytes = Path(image_path).read_bytes()

    def _build_config(target_model):
        cfg = {
            "system_instruction": SYSTEM_INSTRUCTION,
            "temperature": 0.0,
            "response_mime_type": "application/json",
        }
        if "gemini" in target_model.lower() and "lite" not in target_model.lower():
            cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=512)
        return types.GenerateContentConfig(**cfg)

    # Ordered model chain to survive single-model 503 high-demand spikes
    candidate_models = [model_name]
    for fb in (fallback_model, "gemini-2.5-flash-lite", "gemini-3.1-flash-lite"):
        if fb and fb not in candidate_models:
            candidate_models.append(fb)

    last_err = None
    for target_model in candidate_models:
        for attempt in range(1, max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=target_model,
                    contents=[
                        types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                        prompt_text,
                    ],
                    config=_build_config(target_model),
                )
                time.sleep(1.5)
                return response.text
            except Exception as err:
                last_err = err
                err_str = str(err).lower()
                is_retryable = any(
                    k in err_str
                    for k in ("429", "500", "502", "503", "504", "timeout", "timed out", "unavailable", "high demand")
                )
                if not is_retryable:
                    raise
                if attempt < max_retries:
                    wait_sec = 60 if "429" in err_str else 3
                    print(f"    [{target_model} busy (attempt {attempt}/{max_retries}) - retrying in {wait_sec}s]...")
                    time.sleep(wait_sec)
                else:
                    print(f"    [{target_model} overloaded -> failing over to next model]...")

    raise last_err


def query_openai_batch(image_path, prompt_text, model_name):
    """Query OpenAI-compatible Vision model once per map."""

    from openai import OpenAI

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY is not set.")

    client = OpenAI(
        api_key=api_key,
        base_url=os.environ.get("OPENAI_BASE_URL") or None,
        timeout=60.0,
    )
    b64_img = base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")

    response = client.chat.completions.create(
        model=model_name,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                ],
            },
        ],
    )
    return response.choices[0].message.content


def query_blind_baseline_batch(map_tasks):
    """Automated text-only blind baseline (zero image access)."""
    defaults = {
        "integer": 1,
        "boolean": False,
        "string": "Red Line",
        "list": ["Red Line", "Blue Line"],
    }
    payload = {
        t["question_id"]: {
            "reasoning": "Blind text-only baseline without access to the metro map image.",
            "answer": defaults.get(t["expected_answer_type"]),
        }
        for t in map_tasks
    }
    return json.dumps(payload)


def _coerce_answer(val, expected_type):
    if val is None:
        return None
    if expected_type == "integer":
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        m = re.search(r"-?\d+", str(val))
        return int(m.group(0)) if m else None
    if expected_type == "boolean":
        if isinstance(val, bool):
            return val
        s = str(val).strip().lower()
        if s in ("true", "yes", "1"):
            return True
        if s in ("false", "no", "0"):
            return False
        return None
    if expected_type == "list":
        if isinstance(val, list):
            return [str(x).strip() for x in val if str(x).strip()]
        if isinstance(val, str):
            return [x.strip() for x in val.split(",") if x.strip()]
        return [str(val)]
    return str(val).strip()


def _parse_batch_json(raw_text, map_tasks):
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        parsed = json.loads(m.group(0)) if m else {}

    out = {}
    for t in map_tasks:
        qid = t["question_id"]
        entry = parsed.get(qid, {}) if isinstance(parsed, dict) else {}
        if not isinstance(entry, dict):
            entry = {"answer": entry, "reasoning": ""}
        out[qid] = {
            "answer": _coerce_answer(entry.get("answer"), t["expected_answer_type"]),
            "reasoning": str(entry.get("reasoning", "")).strip(),
        }
    return out


def load_evaluation_tasks(network_id=None, network_ids=None, limit=None):
    """Load model-facing tasks with strict zero-leakage isolation."""
    prompt_files = sorted(VERIFIED_DIR.glob("NET_*_model_prompts.json"))
    if not prompt_files:
        raise FileNotFoundError(f"No *_model_prompts.json files found in {VERIFIED_DIR}")

    allowed_ids = set(network_ids) if network_ids else ({network_id} if network_id else None)

    tasks = []
    for pf in prompt_files:
        bundle = json.loads(pf.read_text(encoding="utf-8"))
        if allowed_ids and bundle["network_id"] not in allowed_ids:
            continue
        if not (PROJECT_ROOT / bundle["image_path"]).is_file():
            continue
        for q in bundle["questions"]:
            tasks.append({
                "question_id": q["question_id"],
                "network_id": bundle["network_id"],
                "complexity_band": bundle["complexity_band"],
                "image_path": bundle["image_path"],
                "dimension": q["dimension"],
                "question": q.get("question_text") or q["question"],
                "expected_answer_type": q["expected_answer_type"],
            })
    return tasks[:limit] if limit else tasks


def build_batch_prompt(map_tasks):
    lines = [
        "Answer ALL of the following questions about the attached metro map image.",
        "Return a single JSON object where each key is the exact question_id and the value is "
        "{\"reasoning\": \"brief visual trace\", \"answer\": <typed_value>}.\n",
    ]
    for t in map_tasks:
        lines.append(
            f"- {t['question_id']} (expected_answer_type: {t['expected_answer_type']}): {t['question']}"
        )
    return "\n".join(lines)


def _save_deduplicated_predictions(provider, model_name, scope_label, new_predictions, overwrite=False):
    """Save a single canonical prediction file per (provider, model) without duplicate task_ids."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    safe_model = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name)
    prefix = f"{provider}_{safe_model}"
    out_file = RESULTS_DIR / f"{prefix}__predictions.json"

    # Clean up legacy scope-suffixed files for this same (provider, model) to prevent duplicate leaderboard rows
    for legacy_file in RESULTS_DIR.glob(f"{prefix}__*__predictions.json"):
        legacy_file.unlink(missing_ok=True)

    merged_by_qid = {}
    if not overwrite and out_file.is_file():
        try:
            existing_data = json.loads(out_file.read_text(encoding="utf-8"))
            for item in existing_data.get("predictions", []):
                qid = item.get("question_id")
                if qid:
                    merged_by_qid[qid] = item
        except (json.JSONDecodeError, OSError):
            pass

    # Upsert current run predictions (overwriting stale answers for re-evaluated question_ids)
    for item in new_predictions:
        merged_by_qid[item["question_id"]] = item

    # Retain only tasks that still exist in verified_dataset (drops deleted/stale maps)
    active_qids = {
        q["question_id"]
        for pf in VERIFIED_DIR.glob("NET_*_model_prompts.json")
        for q in json.loads(pf.read_text(encoding="utf-8")).get("questions", [])
    }
    final_predictions = [
        merged_by_qid[qid]
        for qid in sorted(merged_by_qid.keys())
        if not active_qids or qid in active_qids
    ]

    out_payload = {
        "provider": provider,
        "model_name": model_name,
        "scope": "full_benchmark" if len(final_predictions) == len(active_qids) else scope_label,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "task_count": len(final_predictions),
        "predictions": final_predictions,
    }
    out_file.write_text(json.dumps(out_payload, indent=4, ensure_ascii=False), encoding="utf-8")
    return out_file, len(final_predictions)


def run_model_evaluation(
    provider="blind_baseline",
    model_name="blind-text-only",
    network_id=None,
    network_ids=None,
    limit=None,
    fallback_model=None,
    overwrite=False,
):
    tasks = load_evaluation_tasks(network_id=network_id, network_ids=network_ids, limit=limit)
    grouped = defaultdict(list)
    for t in tasks:
        grouped[t["network_id"]].append(t)

    is_full_run = network_id is None and network_ids is None and limit is None
    effective_overwrite = overwrite or is_full_run
    scope_label = network_id if network_id else (f"batch_{len(grouped)}_maps" if network_ids else "full_benchmark")

    print("\nMODULE 4: MULTIMODAL AI MODEL EVALUATION (PER-MAP BATCHED)")
    print("-" * 58)
    print(f"Provider:   {provider}")
    print(f"Model:      {model_name}" + (f" (fallback: {fallback_model})" if fallback_model else ""))
    print(f"Scope:      {scope_label} ({len(tasks)} tasks across {len(grouped)} maps)")
    print(f"Mode:       {'Overwrite (clean slate)' if effective_overwrite else 'Incremental upsert (deduplicated)'}")
    print("Zero-Leakage Mode: ACTIVE (Ground-truth files are never accessed)\n")

    predictions = []
    for idx, (net_id, map_tasks) in enumerate(grouped.items(), start=1):
        img_full_path = PROJECT_ROOT / map_tasks[0]["image_path"]
        batch_prompt = build_batch_prompt(map_tasks)

        t0 = time.perf_counter()
        if provider == "gemini":
            raw_response = query_gemini_batch(
                img_full_path, batch_prompt, model_name, fallback_model=fallback_model
            )
        elif provider == "openai":
            raw_response = query_openai_batch(img_full_path, batch_prompt, model_name)
        else:
            raw_response = query_blind_baseline_batch(map_tasks)
        elapsed = round(time.perf_counter() - t0, 3)

        parsed_map = _parse_batch_json(raw_response, map_tasks)
        print(f"[Map {idx}/{len(grouped)}] {net_id} ({len(map_tasks)} tasks) -> Completed in {elapsed}s")

        per_task_latency = round(elapsed / max(1, len(map_tasks)), 3)
        for t in map_tasks:
            qid = t["question_id"]
            ans_obj = parsed_map[qid]
            print(f"  {qid} -> Predicted: {ans_obj['answer']}")
            predictions.append({
                "question_id": qid,
                "network_id": net_id,
                "complexity_band": t["complexity_band"],
                "dimension": t["dimension"],
                "expected_answer_type": t["expected_answer_type"],
                "predicted_answer": ans_obj["answer"],
                "model_reasoning": ans_obj["reasoning"],
                "raw_response": raw_response,
                "latency_seconds": per_task_latency,
            })

    out_file, total_saved = _save_deduplicated_predictions(
        provider=provider,
        model_name=model_name,
        scope_label=scope_label,
        new_predictions=predictions,
        overwrite=effective_overwrite,
    )
    print(f"\nModel predictions saved ({total_saved} unique tasks): {out_file}")
    print("Module 4 completed successfully.")
    return out_file


def main():
    parser = argparse.ArgumentParser(description="Module 4: Batched Multimodal Evaluation.")
    parser.add_argument("--provider", choices=["gemini", "openai", "blind_baseline"], default="blind_baseline")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--fallback-model", default="gemini-3.1-flash-lite")
    parser.add_argument("--network-id", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing predictions for this model.")
    args = parser.parse_args()

    model_label = "blind-text-only" if args.provider == "blind_baseline" else args.model
    run_model_evaluation(
        provider=args.provider,
        model_name=model_label,
        network_id=args.network_id,
        limit=args.limit,
        fallback_model=args.fallback_model if args.provider == "gemini" else None,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()