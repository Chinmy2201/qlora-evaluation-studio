# Current Scope and Limitations

## Scope classification

| Category | What it means in this workbench |
| --- | --- |
| Implemented Client-Side Features | Browser-side lexical scoring, JSON/CSV reports, dataset validation and deterministic split preview, plus local experiment history. |
| Educational Estimators & Config Builders | Editable QLoRA configuration and parameter estimate; simplified Hardware Memory Auditor planning estimate. |
| Future GPU-Backend Capabilities | Real model loading, SFT, adapter creation, inference, CUDA profiling, and embedding/LLM-as-judge evaluation remain future work. |

## Current MVP boundaries

- The Evaluation Studio compares static sample text or outputs provided by the user. It makes no model calls. Lexical metrics do not assess meaning, truth, or hallucination.
- The five examples in `data/benchmark_suite.json` are synthetic interface samples. Their scores are not benchmark evidence or a model-performance claim.
- The dataset validator reports malformed rows, missing/empty/wrong-type fields, and duplicate rows. It previews a deterministic split of valid rows; it does not train or evaluate a model from that split.
- The QLoRA module builds and exports configuration values and estimates adapter parameter counts under a square-projection assumption. It does not download weights, run SFT, produce adapter weights, or generate responses.

## Memory planning assumptions

The Hardware Memory Auditor labels its output **Planning Estimate Only**. It uses simplified bytes-per-parameter assumptions and a user-editable activation multiplier, with conversions of `1 MiB = 1024^2` bytes and `1 GiB = 1024^3` bytes. The status is not a compatibility guarantee and the values are not measured VRAM.

Real training memory can differ because of CUDA allocator fragmentation, kernels, KV cache, framework overhead, model architecture, optimizer implementation, and other runtime details. This calculator is not a substitute for profiling a real training run.

## Persistence and privacy boundary

Experiment history is stored only in the current browser's `localStorage` on this device and is not cloud-synced. It can be lost when browser storage is cleared, is subject to browser storage limits, and is not a backup. Snapshots contain module summaries/configuration rather than benchmark prompt, reference, or output text. Credential-like content is rejected by the history helpers, but users should not enter passwords, tokens, secrets, or credentials.

## Future GPU-backend roadmap (not implemented)

A separately designed backend could add:

- Loading pretrained weights.
- Running supervised fine-tuning (SFT).
- Saving real LoRA adapters.
- Live model inference.
- Real CUDA memory profiling.
- Embedding-based or LLM-as-judge evaluation.

These are roadmap categories only; none is available in the current static application.

