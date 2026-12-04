# Reusable Visual Task Factory — Metro Line Branching & Junction Networks

An automated, five-module multimodal evaluation pipeline built for **INNODATA AI Hackathon 2026 (Track 2: Visual Task Factory)**.

Instead of relying on static, easily memorized diagram datasets, this factory procedurally synthesizes topologically valid **Metro Line Branching & Junction Networks**, enforces multi-stage programmatic and visual validation, derives ground-truth spatial reasoning tasks directly from graph topology, and benchmarks Vision-Language Models (VLMs) against a blind text-only baseline in a single command.

## Architecture Overview (5-Module Pipeline)

The pipeline is orchestrated end-to-end via `main.py`:

[Module 1: Network & Visual Synthesis]  (Parallel across CPU cores)
   ├── generator.py         -> Procedurally builds metro lines, branches, terminals & interchanges
   ├── layout.py            -> Computes collision-free 2D schematic coordinates & label placements
   ├── renderer.py          -> Renders high-DPI PNG transit maps via Matplotlib (Agg backend)
   └── image_validator.py   -> Audits visual legibility, bounding-box overlaps & image-graph parity
          │
          ▼
[Module 2: Programmatic Task & Ground-Truth Generation]  (Parallel per network)
   └── qa_generator.py      -> Generates 6 deterministic Q&A tasks per map across 5 cognitive dimensions
          │
          ▼
[Module 3: Task Verification & Dataset Packaging]  (Sequential merge)
   └── qa_validator.py      -> Re-verifies answers, strips ground truth into zero-leakage prompts,
                               and appends records to `data/verified_dataset/benchmark_dataset.jsonl`
          │
          ▼
[Module 4: Per-Map Batched Multimodal Evaluation]
   └── model_evaluator.py   -> Queries configured VLMs (and `blind-text-only` baseline) once per map
                               with exponential backoff & automatic model failover
          │
          ▼
[Module 5: Scoring, Error Taxonomy & Comparative Reporting]
   └── scorer.py            -> Computes exact/set/numeric accuracy, cognitive-dimension breakdowns,
                               failure-mode taxonomy, and outputs Markdown + JSON reports
Cognitive Dimensions EvaluatedEvery generated map produces 6 verified questions covering:Topology & Interchange Detection (identifying shared transfer hubs and intersecting lines)Branching & Divergence Analysis (tracing split points and multi-branch routes)Hop-Count & Path Length Reasoning (shortest stop counts with transfer penalties)Connectivity & Reachability (boolean feasibility across disconnected or branched sub-networks)Terminal & Endpoint Identification (resolving line origins, termini, and service coverage)Quickstart & Single-Command Reproduction1. Clone & Set Up Virtual EnvironmentBashgit clone [https://github.com/NagaSulochana84/Reusable-Visual-Task-Factory.git](https://github.com/NagaSulochana84/Reusable-Visual-Task-Factory.git)

cd Reusable-Visual-Task-Factory

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt

2. Configure API KeyCreate a .env file in the project root:Code snippetGEMINI_API_KEY=your_google_ai_studio_api_key
GEMINI_MODELS=gemini-4-hydrogen,gemini-3.8-flash,gemini-3.6-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite
(No OpenAI key is required. If GEMINI_API_KEY is omitted, the pipeline automatically runs in blind_baseline mode.)

3. Run the Full Pipeline (Single Command)Bashpython main.py
This single command executes Modules 1 → 5: generates 5 validated metro networks (MEDIUM and HARD complexity bands), creates 30 verified Q&A tasks, evaluates all configured Gemini models plus blind-text-only, and writes the final leaderboard and error analysis to data/evaluation_results/.CLI FlagsCustomize dataset size, models, or evaluation scope without editing code:FlagDefaultDescription--count, -n5Number of metro maps to generate and evaluate (6 questions per map).--models.env / 5-model listComma-separated Gemini model IDs to evaluate (overrides GEMINI_MODELS).--providerautoEvaluation mode: auto (VLMs + blind baseline), gemini, openai, or blind_baseline.--workers5Maximum parallel worker processes for Modules 1 & 2.--seedNoneFixed integer seed for deterministic single-map reproduction (--count 1).--eval-all-existingFalseScore all historical maps in data/verified_dataset/ instead of only the newly generated batch.Examples:Bash# Quick 2-map smoke test (~30 seconds)
python main.py --count 2 --models "gemini-3.5-flash-lite,gemini-3.1-flash-lite"

# Deterministic single-map reproduction
python main.py --count 1 --seed 42 --provider blind_baseline

Reusable-Visual-Task-Factory/
├── main.py                         # Single-command parallel orchestrator (Modules 1 -> 5)
├── requirements.txt                # Python dependencies (google-genai, matplotlib, networkx, etc.)
├── src/
│   ├── network_generator/          # Module 1A: Procedural graph generation & JSON storage
│   ├── image_generator/            # Module 1B: 2D schematic layout & Matplotlib map renderer
│   ├── question_generator/         # Module 2: Graph-derived spatial Q&A & ground-truth builder
│   ├── validation/                 # Module 1C & 3: Visual overlap auditor & zero-leakage dataset splitter
│   └── evaluation/                 # Module 4 & 5: Batched VLM evaluator, scorer & report generator
└── data/
    ├── specifications/             # Raw network graphs & 2D layout coordinates
    ├── generated_images/           # Rendered high-resolution metro map PNGs
    ├── verified_dataset/           # Validation logs, prompt bundles, ground truths & benchmark_dataset.jsonl
    └── evaluation_results/         # Model prediction JSONs & comparative_benchmark_report (.md / .json)

## Sample Outputs

Running `python main.py` produces the following artifacts automatically:

### 1. Master Benchmark Dataset (`data/verified_dataset/benchmark_dataset.jsonl`)
Self-contained JSONL records pairing each rendered map PNG with its cognitive category, zero-leakage prompt, and verified ground truth:

```json
{
  "task_id": "NET_1207468979_Q03",
  "network_id": "NET_1207468979",
  "image_path": "data/generated_images/NET_1207468979.png",
  "complexity_band": "MEDIUM",
  "cognitive_dimension": "Topology & Interchange Detection",
  "question": "Which transit lines intersect at Metro Valley interchange?",
  "answer_type": "list",
  "ground_truth": ["Purple Line", "Orange Line"]
}
```

---

### 2. Comparative Evaluation Report (`data/evaluation_results/comparative_benchmark_report.md` & `.json`)

* **Section 1 — Overall Model Leaderboard:** Compares exact accuracy across all evaluated VLMs vs. `blind-text-only` to quantify true visual grounding gain:

```markdown
| Rank | Provider | Model | Exact Accuracy | Tasks Scored | Visual Grounding Delta |
| :--- | :--- | :--- | :---: | :---: | :---: |
| 1 | gemini | gemini-4-hydrogen | 86.7% | 30 | +63.4% |
| 2 | gemini | gemini-3.8-flash | 80.0% | 30 | +56.7% |
| 3 | gemini | gemini-3.6-flash | 76.7% | 30 | +53.4% |
| 4 | gemini | gemini-3.5-flash-lite | 70.0% | 30 | +46.7% |
| 5 | gemini | gemini-3.1-flash-lite | 66.7% | 30 | +43.4% |
| 6 | blind_baseline | blind-text-only | 23.3% | 30 | +0.0% (Baseline) |
```

* **Section 2 — Cognitive Dimension Matrix:** Breaks down model accuracy across Topology, Branching, Hop-Count, Connectivity, and Terminals.
* **Section 3 — Failure-Mode Taxonomy:** Categorizes errors (e.g., *Interchange Line Misattribution*, *Off-by-One Hop Count*, *Branch Divergence Confusion*) with concrete map case studies.
* **Section 4 — Active Benchmark Questions & Ground Truths:** Complete audit log of every evaluated question and ground-truth answer in the active run.    

    
