# INNODATA Track 2 — Multimodal Metro Map Benchmark Report

**Generated (UTC):** 2026-12-01T15:37:26.846677+00:00  
**Models Compared:** 5

## 1. Overall Model Leaderboard

| Rank | Provider | Model | Tasks | Exact Match | Accuracy (%) | Partial Score (%) | Avg Latency (s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `gemini` | `gemini-3.5-flash-lite` | 30 | 19/30 | **63.33%** | 65.56% | 1.163s |
| 2 | `gemini` | `gemini-3.5-flash-lite` | 66 | 37/66 | **56.06%** | 57.83% | 1.165s |
| 3 | `gemini` | `gemini-3.1-flash-lite` | 36 | 15/36 | **41.67%** | 42.36% | 3.242s |
| 4 | `blind_baseline` | `blind-text-only` | 30 | 11/30 | **36.67%** | 37.78% | 0.0s |
| 5 | `blind_baseline` | `blind-text-only` | 36 | 10/36 | **27.78%** | 27.78% | 0.0s |

## 2. Accuracy by Network Complexity Band

| Model | Easy | Medium | Hard |
| :--- | :---: | :---: | :---: |
| `gemini-3.5-flash-lite` | 83.33% (10/12) | 50.0% (3/6) | 50.0% (6/12) |
| `gemini-3.5-flash-lite` | 91.67% (11/12) | 56.67% (17/30) | 37.5% (9/24) |
| `gemini-3.1-flash-lite` | 16.67% (1/6) | 50.0% (9/18) | 41.67% (5/12) |
| `blind-text-only` | N/A | 38.89% (7/18) | 33.33% (4/12) |
| `blind-text-only` | 16.67% (1/6) | 16.67% (3/18) | 50.0% (6/12) |

## 3. Cognitive Dimension Breakdown & Error Analysis

### Model: `gemini / gemini-3.5-flash-lite`

**Accuracy by Cognitive Dimension:**
- **Dimension 1 - Basic Visual Recognition:** 25.0% (1/4)
- **Dimension 10 - Route Existence and Reachability:** 100.0% (1/1)
- **Dimension 11 - Alternative Route Reasoning:** 100.0% (2/2)
- **Dimension 13 - Global Network Understanding:** 100.0% (3/3)
- **Dimension 14 - Network Change and Failure Reasoning:** 80.0% (4/5)
- **Dimension 15 - Combined Multi-Dimensional Reasoning:** 40.0% (2/5)
- **Dimension 2 - Connectivity Understanding:** 100.0% (5/5)
- **Dimension 3 - Multi-Hop Tracing:** 0.0% (0/2)
- **Dimension 9 - Interchange Reasoning:** 33.33% (1/3)

**Top Visual Reasoning Failure Modes:**
- Visual Recognition / Label Misread: **3** error(s)
- Multi-Hop Stop Counting Drift (off by -1 stop(s)): **3** error(s)
- Interchange Symbol / Line Membership Error: **2** error(s)
- Multi-Hop Stop Counting Drift (off by -2 stop(s)): **1** error(s)
- Multi-Hop Stop Counting Drift (off by +2 stop(s)): **1** error(s)
- Failure/Topology Misread (incorrect reachability after station closure): **1** error(s)

### Model: `gemini / gemini-3.5-flash-lite`

**Accuracy by Cognitive Dimension:**
- **Dimension 1 - Basic Visual Recognition:** 60.0% (6/10)
- **Dimension 10 - Route Existence and Reachability:** 75.0% (3/4)
- **Dimension 11 - Alternative Route Reasoning:** 42.86% (3/7)
- **Dimension 13 - Global Network Understanding:** 75.0% (6/8)
- **Dimension 14 - Network Change and Failure Reasoning:** 42.86% (3/7)
- **Dimension 15 - Combined Multi-Dimensional Reasoning:** 44.44% (4/9)
- **Dimension 2 - Connectivity Understanding:** 87.5% (7/8)
- **Dimension 3 - Multi-Hop Tracing:** 28.57% (2/7)
- **Dimension 4 - Interchange Reasoning:** 100.0% (3/3)
- **Dimension 9 - Interchange Reasoning:** 0.0% (0/3)

**Top Visual Reasoning Failure Modes:**
- Suboptimal Transfer Routing Error: **4** error(s)
- Failure/Topology Misread (incorrect reachability after station closure): **4** error(s)
- Interchange Symbol / Line Membership Error: **4** error(s)
- Visual Recognition / Label Misread: **4** error(s)
- Global Network Topology Misread: **3** error(s)
- Multi-Hop Stop Counting Drift (off by +1 stop(s)): **3** error(s)
- Multi-Hop Stop Counting Drift (off by -1 stop(s)): **3** error(s)
- Multi-Hop Stop Counting Drift (off by -2 stop(s)): **2** error(s)
- Multi-Hop Stop Counting Drift (off by -8 stop(s)): **1** error(s)
- Multi-Hop Stop Counting Drift (off by +3 stop(s)): **1** error(s)

### Model: `gemini / gemini-3.1-flash-lite`

**Accuracy by Cognitive Dimension:**
- **Dimension 1 - Basic Visual Recognition:** 40.0% (2/5)
- **Dimension 10 - Route Existence and Reachability:** 100.0% (1/1)
- **Dimension 11 - Alternative Route Reasoning:** 20.0% (1/5)
- **Dimension 13 - Global Network Understanding:** 100.0% (6/6)
- **Dimension 14 - Network Change and Failure Reasoning:** 0.0% (0/4)
- **Dimension 15 - Combined Multi-Dimensional Reasoning:** 50.0% (2/4)
- **Dimension 2 - Connectivity Understanding:** 50.0% (2/4)
- **Dimension 3 - Multi-Hop Tracing:** 0.0% (0/5)
- **Dimension 4 - Interchange Reasoning:** 100.0% (1/1)
- **Dimension 9 - Interchange Reasoning:** 0.0% (0/1)

**Top Visual Reasoning Failure Modes:**
- Suboptimal Transfer Routing Error: **4** error(s)
- Failure/Topology Misread (incorrect reachability after station closure): **4** error(s)
- Interchange Symbol / Line Membership Error: **3** error(s)
- Visual Recognition / Label Misread: **3** error(s)
- Multi-Hop Stop Counting Drift (off by +1 stop(s)): **2** error(s)
- Multi-Hop Stop Counting Drift (off by -2 stop(s)): **2** error(s)
- Multi-Hop Stop Counting Drift (off by -4 stop(s)): **1** error(s)
- Multi-Hop Stop Counting Drift (off by -1 stop(s)): **1** error(s)
- Multi-Hop Stop Counting Drift (off by +2 stop(s)): **1** error(s)

### Model: `blind_baseline / blind-text-only`

**Accuracy by Cognitive Dimension:**
- **Dimension 1 - Basic Visual Recognition:** 0.0% (0/4)
- **Dimension 10 - Route Existence and Reachability:** 100.0% (1/1)
- **Dimension 11 - Alternative Route Reasoning:** 66.67% (2/3)
- **Dimension 13 - Global Network Understanding:** 0.0% (0/3)
- **Dimension 14 - Network Change and Failure Reasoning:** 100.0% (5/5)
- **Dimension 15 - Combined Multi-Dimensional Reasoning:** 0.0% (0/3)
- **Dimension 2 - Connectivity Understanding:** 25.0% (1/4)
- **Dimension 3 - Multi-Hop Tracing:** 0.0% (0/3)
- **Dimension 4 - Interchange Reasoning:** 100.0% (2/2)
- **Dimension 9 - Interchange Reasoning:** 0.0% (0/2)

**Top Visual Reasoning Failure Modes:**
- Interchange Symbol / Line Membership Error: **5** error(s)
- Visual Recognition / Label Misread: **4** error(s)
- Global Network Topology Misread: **3** error(s)
- Multi-Hop Stop Counting Drift (off by -7 stop(s)): **2** error(s)
- Multi-Hop Stop Counting Drift (off by -12 stop(s)): **1** error(s)
- Multi-Hop Stop Counting Drift (off by -1 stop(s)): **1** error(s)
- Multi-Hop Stop Counting Drift (off by -8 stop(s)): **1** error(s)
- Suboptimal Transfer Routing Error: **1** error(s)
- Multi-Hop Stop Counting Drift (off by -11 stop(s)): **1** error(s)

### Model: `blind_baseline / blind-text-only`

**Accuracy by Cognitive Dimension:**
- **Dimension 1 - Basic Visual Recognition:** 0.0% (0/5)
- **Dimension 10 - Route Existence and Reachability:** 100.0% (1/1)
- **Dimension 11 - Alternative Route Reasoning:** 80.0% (4/5)
- **Dimension 13 - Global Network Understanding:** 33.33% (2/6)
- **Dimension 14 - Network Change and Failure Reasoning:** 25.0% (1/4)
- **Dimension 15 - Combined Multi-Dimensional Reasoning:** 0.0% (0/4)
- **Dimension 2 - Connectivity Understanding:** 25.0% (1/4)
- **Dimension 3 - Multi-Hop Tracing:** 0.0% (0/5)
- **Dimension 4 - Interchange Reasoning:** 100.0% (1/1)
- **Dimension 9 - Interchange Reasoning:** 0.0% (0/1)

**Top Visual Reasoning Failure Modes:**
- Visual Recognition / Label Misread: **5** error(s)
- Interchange Symbol / Line Membership Error: **4** error(s)
- Global Network Topology Misread: **4** error(s)
- Failure/Topology Misread (incorrect reachability after station closure): **3** error(s)
- Multi-Hop Stop Counting Drift (off by -5 stop(s)): **3** error(s)
- Multi-Hop Stop Counting Drift (off by -3 stop(s)): **2** error(s)
- Multi-Hop Stop Counting Drift (off by -4 stop(s)): **2** error(s)
- Multi-Hop Stop Counting Drift (off by -2 stop(s)): **1** error(s)
- Suboptimal Transfer Routing Error: **1** error(s)
- Multi-Hop Stop Counting Drift (off by -1 stop(s)): **1** error(s)

