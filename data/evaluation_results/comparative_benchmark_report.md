# INNODATA Track 2 — Multimodal Metro Map Benchmark Report

**Image Family:** Metro Line Branching & Junction Networks  
**Generated (UTC):** 2026-12-04T16:28:02.342344+00:00  
**Active Evaluation Split:** 12 tasks across 2 verified maps  
**Models Compared:** 3

## 1. Overall Model Leaderboard

| Rank | Provider | Model | Tasks Evaluated | Exact Match | Accuracy (%) | Partial Score (%) | Avg Latency (s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `gemini` | `gemini-3.1-flash-lite` | 12 | 9/12 | **75.0%** | 75.0% | 1.795s |
| 2 | `gemini` | `gemini-3.5-flash-lite` | 12 | 9/12 | **75.0%** | 75.0% | 1.108s |
| 3 | `blind_baseline` | `blind-text-only` | 12 | 2/12 | **16.67%** | 19.44% | 0.0s |

## 2. Accuracy by Network Complexity Band

| Model | Easy | Medium | Hard |
| :--- | :---: | :---: | :---: |
| `gemini-3.1-flash-lite` | — | 75.0% (9/12) | — |
| `gemini-3.5-flash-lite` | — | 75.0% (9/12) | — |
| `blind-text-only` | — | 16.67% (2/12) | — |

## 3. Accuracy by Cognitive Dimension

| Cognitive Dimension | `gemini-3.1-flash-lite` | `gemini-3.5-flash-lite` | `blind-text-only` |
| :--- | :---: | :---: | :---: |
| **Dimension 4 - Neighbour Identification** | 100.0% (1/1) | 100.0% (1/1) | 0.0% (0/1) |
| **Dimension 5 - Connectivity Understanding** | 100.0% (2/2) | 100.0% (2/2) | 100.0% (2/2) |
| **Dimension 6 - Junction Recognition** | 100.0% (2/2) | 100.0% (2/2) | 0.0% (0/2) |
| **Dimension 7 - Interchange Reasoning** | 100.0% (2/2) | 100.0% (2/2) | 0.0% (0/2) |
| **Dimension 8 - Route Existence Detection** | 100.0% (2/2) | 100.0% (2/2) | 0.0% (0/2) |
| **Dimension 9 - Multi-hop Tracing** | 0.0% (0/1) | 0.0% (0/1) | 0.0% (0/1) |
| **Dimension 13 - Distance Calculation** | 0.0% (0/2) | 0.0% (0/2) | 0.0% (0/2) |

## 4. Visual-Spatial Error Taxonomy & Failure Analysis

| Failure Category | Error Count | Share of VLM Errors |
| :--- | :---: | :---: |
| **Distance / Coordinate Calculation Error** | 4 | 66.7% |
| **Multi-Hop Stop Counting & Path Tracing Drift** | 2 | 33.3% |

### Representative Failure Examples

**Distance / Coordinate Calculation Error**
- `NET_4107503892_Q05` (MEDIUM · `gemini-3.1-flash-lite`): *Using the rendered map coordinates, what is the total straight-line segment distance (in pixels, rounded to 1 decimal place) along the shortest station path from 'Maple Park' to 'River Gardens'?* → Ground Truth: `424.7` | Predicted: `275.0` *(Trace: The path from Maple Park to River Gardens via Royal Nagar and Golden Point involves segments: Maple Park to Royal Nagar (approx 55px), Royal Nagar to Golden Point (approx 110px), Golden Point to River Gardens (approx 110px). Total is 275.0.)*
- `NET_505714611_Q06` (MEDIUM · `gemini-3.1-flash-lite`): *Using the rendered map coordinates, what is the total straight-line segment distance (in pixels, rounded to 1 decimal place) along the shortest station path from 'East Harbor' to 'Hill Nagar'?* → Ground Truth: `400.4` | Predicted: `500.0` *(Trace: The path from East Harbor to Hill Nagar on the Green Line goes: East Harbor -> Cedar Circle -> North Plaza -> Grand Valley -> Hill Nagar. Measuring the segments: East Harbor to Cedar Circle (approx 115px), Cedar Circle to North Plaza (approx 155px), North Plaza to Grand Valley (approx 115px), Grand Valley to Hill Nagar (approx 115px). Total = 115 + 155 + 115 + 115 = 500.0.)*

**Multi-Hop Stop Counting & Path Tracing Drift**
- `NET_505714611_Q05` (MEDIUM · `gemini-3.1-flash-lite`): *Following the Green Line directly from 'Cedar Circle' to 'River Harbor' along the shortest segment, how many intermediate stations lie strictly between them?* → Ground Truth: `8` | Predicted: `3` *(Trace: The path from Cedar Circle to River Harbor on the Green Line passes through East Harbor, Lake Colony, and Metro Town. The stations strictly between Cedar Circle and River Harbor are East Harbor, Lake Colony, and Metro Town.)*
- `NET_505714611_Q05` (MEDIUM · `gemini-3.5-flash-lite`): *Following the Green Line directly from 'Cedar Circle' to 'River Harbor' along the shortest segment, how many intermediate stations lie strictly between them?* → Ground Truth: `8` | Predicted: `3` *(Trace: Following the Green Line from Cedar Circle to River Harbor going south via Lake Colony: Cedar Circle -> (Lake Colony) -> Metro Colony -> Metro Town -> River Harbor. The intermediate stations strictly between Cedar Circle and River Harbor are Lake Colony, Metro Colony, and Metro Town, totaling 3 stations.)*

## 5. Evaluated Benchmark Questions & Ground Truth Reference

### Map: `NET_4107503892` (MEDIUM · Image: `NET_4107503892.png`)

| Question ID | Cognitive Dimension | Question | Ground Truth |
| :--- | :--- | :--- | :--- |
| `NET_4107503892_Q01` | Dimension 5 - Connectivity Understanding | At the point on the map where the Blue Line and the Orange Line visually cross each other, is there an interchange station connecting these two lines where a passenger can transfer? | `false` |
| `NET_4107503892_Q02` | Dimension 7 - Interchange Reasoning | Which metro lines intersect and allow transfers at 'Oak Heights'? | `Orange Line, Yellow Line` |
| `NET_4107503892_Q03` | Dimension 6 - Junction Recognition | Which metro lines meet at the junction station 'River Park'? | `Orange Line, Purple Line` |
| `NET_4107503892_Q04` | Dimension 8 - Route Existence Detection | Does a valid connected path exist between 'Golden Nagar' and 'Golden Point' on the metro network? | `true` |
| `NET_4107503892_Q05` | Dimension 13 - Distance Calculation | Using the rendered map coordinates, what is the total straight-line segment distance (in pixels, rounded to 1 decimal place) along the shortest station path from 'Maple Park' to 'River Gardens'? | `424.7` |
| `NET_4107503892_Q06` | Dimension 4 - Neighbour Identification | Which stations are immediate neighbouring stations directly connected to 'North Junction'? | `Metro Colony, River Park` |

### Map: `NET_505714611` (MEDIUM · Image: `NET_505714611.png`)

| Question ID | Cognitive Dimension | Question | Ground Truth |
| :--- | :--- | :--- | :--- |
| `NET_505714611_Q01` | Dimension 8 - Route Existence Detection | Does a valid connected path exist between 'North Plaza' and 'Metro Bridge' on the metro network? | `true` |
| `NET_505714611_Q02` | Dimension 5 - Connectivity Understanding | At the point on the map where the Blue Line and the Yellow Line visually cross each other, is there an interchange station connecting these two lines where a passenger can transfer? | `false` |
| `NET_505714611_Q03` | Dimension 7 - Interchange Reasoning | Which metro lines intersect and allow transfers at 'Cedar Circle'? | `Blue Line, Green Line` |
| `NET_505714611_Q04` | Dimension 6 - Junction Recognition | Which metro lines meet at the junction station 'North Harbor'? | `Orange Line, Yellow Line` |
| `NET_505714611_Q05` | Dimension 9 - Multi-hop Tracing | Following the Green Line directly from 'Cedar Circle' to 'River Harbor' along the shortest segment, how many intermediate stations lie strictly between them? | `8` |
| `NET_505714611_Q06` | Dimension 13 - Distance Calculation | Using the rendered map coordinates, what is the total straight-line segment distance (in pixels, rounded to 1 decimal place) along the shortest station path from 'East Harbor' to 'Hill Nagar'? | `400.4` |

