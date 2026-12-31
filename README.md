---
title: LLM Fine-Tuning & Evaluation Workbench
emoji: 🧪
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
---

# LLM Fine-Tuning & Evaluation Workbench

A static browser workbench for inspecting text outputs, drafting QLoRA configuration, estimating memory requirements, and organizing local experiment notes. It does not perform live inference or GPU training.

## Project Purpose

The project intentionally separates the current implementation into three categories:

| Category | Current scope |
| --- | --- |
| **Implemented Client-Side Features** | Lexical evaluation of user-provided or sample outputs, JSON/CSV report export, dataset validation, deterministic split preview, and browser-local experiment history. |
| **Educational Estimators & Config Builders** | A QLoRA configuration builder and adapter parameter calculator, plus a Hardware Memory Auditor that produces binary-unit planning estimates. |
| **Future GPU-Backend Capabilities** | Loading pretrained weights, running SFT, saving real LoRA adapters, live model inference, real CUDA memory profiling, and embedding/LLM-as-judge evaluation are not implemented. |

## Architecture

The deployed app is static HTML5, CSS3, and Vanilla JavaScript ES modules. It has no application backend, no `/api/` calls, and no external CDN dependencies. See [Architecture](./docs/architecture.md) for the entry point, module responsibilities, data flow, and safe DOM rendering details.

## Modules Overview

### Module A — Evaluation Studio & Arena

**Implemented Client-Side Feature.** Compare two text outputs against the same reference with normalized Exact Match, multiset token precision/recall/F1, ROUGE-1 F1, and ROUGE-L F1. Edit examples, inspect macro-averages and metric winners, add a manual-only human-review label, and export reports as JSON or CSV. The comparison is lexical, not semantic.

### Module B — QLoRA Config Builder

**Educational Estimator & Config Builder.** Choose educational model presets or edit configuration fields. The module validates settings, calculates adapter parameter estimates using an explicitly stated square-projection assumption, and exports configuration JSON. It does not download weights, run SFT, create adapter weights, or generate responses.

### Module C — Hardware Memory Auditor

**Educational Estimator & Config Builder.** Review a component breakdown in bytes, binary MiB, and binary GiB based on editable inputs and simplified assumptions. Every result is a **Planning Estimate Only**, not measured VRAM, a fit guarantee, or a substitute for profiling a real run.

### Dataset & Experiments

**Implemented Client-Side Features.** Validate JSON dataset rows and report missing, empty, wrong-type, and duplicate entries; preview a deterministic train/evaluation split; and save experiment summaries locally. History uses only this browser's `localStorage` on this device and is not cloud-synced. Snapshots omit benchmark prompt, reference, and output text.

## Demo Dataset

[`data/benchmark_suite.json`](./data/benchmark_suite.json) contains five neutral synthetic examples across structured extraction, SQL, summarization, support triage, and scheduling. The included Model A and Model B texts are static sample outputs, not live model outputs and not benchmark evidence.

## Local Setup & Test Commands

No npm packages need to be installed. Node.js 22 is used by the repository CI and provides the built-in `node:test` runner.

Run the tests from the repository root:

```sh
npm test
```

Check JavaScript syntax on macOS/Linux:

```sh
for file in static/js/*.js; do node --check "$file" || exit 1; done
```

Check JavaScript syntax in PowerShell:

```powershell
Get-ChildItem .\static\js\*.js | ForEach-Object {
  node --check $_.FullName
  if ($LASTEXITCODE -ne 0) { throw "Syntax check failed: $($_.Name)" }
}
```

For local preview, run a static file server from the repository root. For example, Python's standard-library server (no additional Python packages required):

```sh
python -m http.server 8000
```

Then open `http://localhost:8000/`. This serves static files only; it is not an application backend. Serving over HTTP is recommended for browser ES modules and loading the sample JSON.

## Hugging Face Static Space & GitHub Deployment

The front matter above configures a Hugging Face **Static** Space with `index.html` as its app file. Publish the root `index.html` together with the referenced `static/` and `data/` directories so relative asset and sample-data paths remain available.

For GitHub Pages, configure the repository's Pages source to publish the repository root (or publish an equivalent static artifact that preserves the same relative paths). The existing GitHub Actions workflow checks JavaScript syntax and runs `npm test` on pushes and pull requests; it does **not** deploy the site.

## Honest Limitations

- Lexical metrics do not assess meaning or establish factual correctness. They are not semantic similarity and do not detect hallucinations.
- Synthetic sample outputs are for demonstrating the interface and metric calculations only.
- QLoRA values and adapter counts are educational configuration estimates, not training outcomes.
- Memory outputs are simplified planning estimates; actual CUDA usage depends on runtime factors such as allocator fragmentation, kernels, KV cache, and framework overhead.
- Dataset splits are previews only. The workbench does not train on the rows.
- Experiment history is browser-local, subject to storage limits/clearing, and has no cloud synchronization.

For the detailed boundaries and the not-yet-implemented GPU-backend roadmap, see [Limitations](./docs/limitations.md). The [evaluation protocol](./docs/evaluation-protocol.md) documents normalization, formulas, ties, and interpretation.

## Future GPU-Backend Roadmap

**Future GPU-Backend Capabilities — not implemented:** loading pretrained weights, running SFT, saving real LoRA adapters, live model inference, real CUDA memory profiling, and embedding-based or LLM-as-judge evaluation. These capabilities would require a separately implemented and documented backend; the current static app does not invoke them.

