# Architecture

## Scope classification

| Category | Current status |
| --- | --- |
| Implemented Client-Side Features | Browser-side lexical evaluation, report export, dataset validation and split preview, and local experiment history. |
| Educational Estimators & Config Builders | QLoRA configuration/parameter estimate and binary-unit memory planning estimate. |
| Future GPU-Backend Capabilities | Model loading, training, inference, real profiling, and embedding/LLM-as-judge evaluation are not implemented. |

## Static application structure

The deployed application is the root `index.html` and its local assets:

- `index.html` defines the five accessible workbench views and loads the stylesheet and JavaScript entry point using relative paths.
- `static/css/app.css` contains the dashboard, module, focus, and responsive layout styles.
- `static/js/app.js` controls tab selection and keyboard navigation, and initializes the module panels. It also exposes an in-memory bridge used for QLoRA-to-memory handoff and experiment snapshots.
- `static/js/metrics.js` provides pure text normalization, tokenization, lexical metrics, pair evaluation, and metric documentation.
- `static/js/benchmark.js` implements the editable evaluation arena, static sample loading, imports, result summaries, and JSON/CSV reports.
- `static/js/qlora.js` implements a configuration form, validation, an educational adapter-parameter estimate, and configuration JSON export.
- `static/js/memory.js` implements a planning-only memory calculator using binary MiB/GiB units.
- `static/js/experiments.js` validates datasets, previews deterministic splits, and stores experiment summaries in browser `localStorage`.
- `data/benchmark_suite.json` contains five neutral synthetic examples used for interface and metric demonstrations.

The JavaScript files are native ES modules. The app imports only local modules, and it uses no external CDN assets or application API endpoints. The sample-suite buttons fetch a local JSON file at `./data/benchmark_suite.json`; this is static asset loading, not a backend API call.

## Runtime and data flow

`index.html` loads `static/js/app.js`. The app initializes the benchmark, QLoRA, memory, and experiment panels and wires the tab controls. The metric functions are shared by the evaluation and dataset-validation modules.

Evaluation examples and edits are held in browser memory for the active page. Report exports are generated in the browser. QLoRA-to-memory transfer and module summaries use a lightweight in-memory bridge; they do not transmit data to a server. Experiment records are the only application state persisted by the workbench, and they are stored in the current browser's `localStorage`. Snapshots omit benchmark prompt, reference, and output text. They are not cloud-synced.

Dynamic interface text is rendered using DOM creation and `textContent`; user text is assigned to form values or escaped by JSON/CSV serialization. The application does not use `eval()` or render imported text through `innerHTML`.

## Why there is no deployed Python runtime

The static entry point references `index.html`, local CSS, and browser ES modules. It does not load `app.py`, Python modules, templates, or the legacy `static/js/main.js`. Hosting this app as a static site therefore needs only a static file host; it does not start FastAPI or any Python service. A local static file server may be used during development so module imports and JSON fetches work consistently, but it is not an application API.

