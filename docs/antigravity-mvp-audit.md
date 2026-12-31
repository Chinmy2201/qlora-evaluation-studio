# Antigravity MVP Audit — QLoRA Evaluation Studio

**Audit Date:** 2026-12-31  
**Workspace:** `D:\Projects\QLoRA_Evaluation_Studio_Project_Bundle (2)`  
**Git Status:** Not a Git repository (`NO_GIT_REPO`)  
**Target Deployment:** GitHub (`qlora-evaluation-studio`) + Hugging Face Static Space (`sdk: static`, `app_file: index.html`)

---

## 1. Original Bundle Inventory (Immutable Reference)

| Path | Role in Original Bundle |
| :--- | :--- |
| `app.py` | FastAPI server on port `8165` serving `templates/index.html`, `/static`, and `/api/*` endpoints |
| `demo_cli.py` | CLI demonstration script |
| `requirements.txt` | Python dependencies (`torch`, `transformers`, `peft`, `accelerate`, `bitsandbytes`, `rouge-score`, `evaluate`, `fastapi`, `uvicorn`, `pydantic`, `numpy`, `scipy`, `matplotlib`) |
| `run.sh` | Shell launch script |
| `README.md` | Original project documentation |
| `data/benchmark_test_suite.json` | 8-case JSON benchmark suite (`FinTechOps`, `ClinicalEHR`, `CustomerSupport`, `StructuredSQL`) |
| `qlora_engine/nf4_quantizer.py` | NF4 quantile table, block-wise quantization/dequantization, double quantization demo, scheme comparison |
| `qlora_engine/qlora_trainer.py` | Toy `QLoRAModel` + `NF4QuantizedLinear` + `QLoRATrainerPipeline` |
| `qlora_engine/evaluation_metrics.py` | ROUGE-N, ROUGE-L, BLEU, Exact Match, Token F1, bow-cosine similarity, format compliance |
| `qlora_engine/benchmark_judge.py` | Head-to-head `BenchmarkJudge` and full-suite aggregator |
| `qlora_engine/memory_paged_auditor.py` | Arithmetic VRAM estimator for Full FT, LoRA (FP16), and QLoRA (4-bit NF4) |
| `templates/index.html` | Jinja/HTML template using external CDNs (Google Fonts, Font Awesome, Chart.js) and `localhost:8050`/`8160` links |
| `static/css/style.css` | Original stylesheet |
| `static/js/main.js` | Frontend JS calling 8 FastAPI `/api/*` endpoints |

---

## 2. Confirmed Source-Level Defects & Honesty Risks

1. **Toy Random Network Instead of Pretrained LLM (`qlora_engine/qlora_trainer.py`)**
   - `NF4QuantizedLinear` initializes weights with `np.random.randn(...)`, and `QLoRAModel` is a small custom module (`vocab_size=128`, `d_model=48`) trained on random `torch.randint` tokens.
   - **Action:** Do not claim or simulate real LLM fine-tuning in the static MVP. Replace with an honest **QLoRA Training Lab / Configuration Builder** that calculates LoRA parameter counts and exports a valid JSON config.

2. **Rule-Based Inference Instead of Model Generation (`qlora_engine/qlora_trainer.py`)**
   - `QLoRATrainerPipeline.run_inference` uses `if/elif` keyword matching (`"fraud"`, `"transfer"`, `"headache"`, `"sql"`) and hardcodes `format_compliance_pct` (`10.0` vs `100.0`).
   - **Action:** Do not reuse. Make it explicit in the Evaluation Studio that users supply or edit Model A and Model B outputs—no live inference occurs.

3. **Double Quantization Disconnected from Training (`qlora_engine/qlora_trainer.py`, `nf4_quantizer.py`)**
   - `NF4QuantizedLinear` stores `self.use_double_quant` but never applies `NF4Quantizer.apply_double_quantization` to `scales_c1` during `quantize_block_nf4` or `dequantize_weights`.
   - **Action:** In the static Configuration Builder & Memory Auditor, clearly model Double Quantization as a configuration flag and memory-overhead assumption (`0.500` vs `0.127` bits/param).

4. **Simulated Paged Optimizer Reporting (`qlora_engine/qlora_trainer.py`, `memory_paged_auditor.py`)**
   - `train_qlora` uses standard `torch.optim.AdamW` yet labels memory output `"adam_states_paged_kb"`. `MemoryPagedAuditor` caps GPU optimizer memory at `min(lora_adam_gb, 0.05)` when `use_paged_adam=True`.
   - **Action:** In the static Hardware Memory Auditor, present all VRAM numbers as **planning estimates** with explicit formulas, binary units (`MiB`/`GiB`), and clear disclaimers.

5. **Biased Benchmark Judge & Identical Reference Outputs (`qlora_engine/benchmark_judge.py`, `data/benchmark_test_suite.json`)**
   - In `data/benchmark_test_suite.json`, `finetuned_output` is 100% identical to `ground_truth` across all 8 test cases (`tc_01`–`tc_08`).
   - In `BenchmarkJudge.judge_pair`, `finetuned_model` receives artificial floor scores (`max(9.0, ...)` for instruction adherence, `max(8.5, ...)` for grounding fidelity, fixed `9.5` conciseness), creating a hard-coded bias.
   - **Action:** Remove biased judging logic. Build a neutral **Model A vs Model B** comparison against identical reference answers, reporting Exact Match, Token Precision/Recall/F1, ROUGE-1 F1, and ROUGE-L F1 with unbiased winner/tie detection. Create a clean, neutral synthetic demo dataset (`data/benchmark_suite.json`).

6. **Misleading Metric Naming (`qlora_engine/evaluation_metrics.py`)**
   - `compute_semantic_cosine_similarity` computes bag-of-words token-count cosine similarity, not semantic embedding similarity.
   - **Action:** Do not label lexical overlap metrics as semantic similarity, and do not claim lexical metrics detect hallucinations.

7. **Backend & External CDN Dependencies (`app.py`, `templates/index.html`, `static/js/main.js`)**
   - `main.js` relies on 8 `/api/*` FastAPI endpoints.
   - `templates/index.html` loads Google Fonts, Font Awesome CDN, and Chart.js CDN, plus dead links to `localhost:8050` and `localhost:8160`.
   - **Action:** Build a 100% self-contained static web app (HTML5, CSS3, Vanilla ES Modules) at root `index.html` with zero backend requirements and zero external CDN dependencies.

---

## 3. Reusable Logic & Reference Algorithms

- **`qlora_engine/evaluation_metrics.py`**: Reference logic for ROUGE-1 (unigram multiset overlap), ROUGE-L (LCS DP), Exact Match, and Token Precision/Recall/F1 can be cleanly ported and hardened in `static/js/metrics.js`.
- **`qlora_engine/memory_paged_auditor.py`**: Reference model specs and binary unit (`1024**3`) VRAM component structure can inform `static/js/memory.js`, upgraded to expose every component, formula, and assumption transparently.
- **`data/benchmark_test_suite.json`**: Useful as structural inspiration for multi-domain examples, but must be replaced with a neutral `data/benchmark_suite.json` where Model A and Model B outputs are realistic, distinct, and not artificially identical to the reference.

---

## 4. Deployment Risks & Mitigations

| Risk | Mitigation |
| :--- | :--- |
| Hugging Face Static Space has no Python/FastAPI runtime | Root `index.html` + Vanilla JS ES modules; zero server calls |
| Relative asset path breakage on HF Space | Use clean relative paths (`./static/css/app.css`, `./static/js/app.js`, `./data/benchmark_suite.json`) |
| Accidentally publishing original Python/FastAPI bundle or secrets | Keep original files untouched/excluded via `.gitignore` or clean staging; never store tokens or `.env` files |
| Unsafe HTML rendering of user-imported JSON | Use `textContent` and safe DOM creation APIs exclusively; never `innerHTML` with user data or `eval()` |
