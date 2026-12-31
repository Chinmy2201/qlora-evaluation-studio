# 2–3 Minute Demonstration Script

## Scope classification to state up front

- **Implemented Client-Side Features:** lexical evaluation, JSON/CSV export, dataset validation/split preview, and local-only experiment history.
- **Educational Estimators & Config Builders:** QLoRA parameter/configuration estimate and memory planning estimate.
- **Future GPU-Backend Capabilities:** model loading, SFT, real adapters, live inference, real CUDA profiling, and embedding/LLM-as-judge evaluation are not part of this demo build.

## Walkthrough (about 2 minutes 40 seconds)

### 0:00–0:15 — Frame the application

Open `index.html` from the hosted static page and point out the scope banner: **Static Client-Side Workbench — No Live Model Inference or GPU Training**.

Say: “This build is a browser-side workbench. I’ll show the implemented comparison and planning tools, and I’ll keep their limits explicit.”

### 0:15–0:40 — Step 1: Prepare data

Open **Dataset & Experiments**, select **Load Sample Dataset**, and review the total/valid/excluded/duplicate counts and deterministic split preview. Point out that invalid and duplicate rows are reported rather than silently discarded.

Say: “This is a validation and split preview, not a training-data upload.”

### 0:40–1:00 — Step 2: Set a baseline

Open **Evaluation Studio & Arena**, click **Load Sample Suite**, and select a metric in **Highlight by metric**. Show that the visible comparisons are calculated from the sample outputs.

Say: “The suite is synthetic sample text, not live model output or a benchmark result.”

### 1:00–1:35 — Step 3: Plan fine-tuning

Open **QLoRA Config Builder**, inspect a preset, and show the editable rank/alpha and target-module controls with the educational parameter estimate. Select **Send Parameters to Memory Auditor**.

On **Hardware Memory Auditor**, point out the transferred model/adapter inputs, binary MiB/GiB breakdown, and **Planning Estimate Only** notice. Do not present the result as measured GPU usage or a guarantee of fit.

Say: “The QLoRA panel builds configuration JSON and estimates adapter parameters; it does not load weights or train. The memory panel is a planning model, not CUDA profiling.”

### 1:35–2:00 — Step 4: Evaluate outputs

Return to **Evaluation Studio & Arena**. Edit a sample output and observe the lexical scores and per-example winner update. Point out **Normalization & Metric Rules** and, if time allows, the **Manual Review (Human Check)** selector.

Say: “These scores are lexical overlap only—not semantic similarity and not hallucination detection. The review selector is manual.”

### 2:00–2:35 — Step 5: Review experiments

Return to **Dataset & Experiments**, enter a non-sensitive experiment name and optional notes, and select **Save Current Snapshot**. Show the local history notice and saved record. Optionally open **View saved details** or use **Export All (JSON)**.

Say: “History is stored only in this browser’s localStorage on this device, not in the cloud. Snapshot data omits benchmark prompt/reference/output text. Do not save secrets.”

### 2:35–2:45 — Close

Summarize: “The implemented client-side features help inspect provided text and organize local experiments. The estimators are educational planning aids. Loading pretrained weights, SFT, real adapters, inference, CUDA profiling, and model-judge evaluation are future GPU-backend capabilities, not features of this build.”

