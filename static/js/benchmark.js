import {
  evaluateModelPair,
  evaluatePrediction,
  METRICS_DOCUMENTATION,
} from "./metrics.js";

const METRICS = [
  { key: "exactMatch", label: "Exact Match" },
  { key: "tokenPrecision", label: "Token Precision" },
  { key: "tokenRecall", label: "Token Recall" },
  { key: "tokenF1", label: "Token F1" },
  { key: "rouge1F1", label: "ROUGE-1 F1" },
  { key: "rougeLF1", label: "ROUGE-L F1" },
];
const TIE_EPSILON = 1e-9;
const REVIEW_OPTIONS = [
  ["not-reviewed", "Not Reviewed"],
  ["grounded", "Grounded"],
  ["needs-review", "Needs Review / Unsupported Claim"],
];

function createElement(tagName, className, text) {
  const element = document.createElement(tagName);
  if (className) {
    element.className = className;
  }
  if (text !== undefined) {
    element.textContent = text;
  }
  return element;
}

function getWinner(modelAScore, modelBScore) {
  if (Math.abs(modelAScore - modelBScore) <= TIE_EPSILON) {
    return "Tie";
  }
  return modelAScore > modelBScore ? "Model A" : "Model B";
}

function displayError(error) {
  return error instanceof Error ? error.message : String(error);
}

export function parseAndValidateBenchmarkJson(jsonText) {
  let parsed;
  try {
    parsed = JSON.parse(jsonText);
  } catch (error) {
    return {
      success: false,
      examples: [],
      error: `Invalid JSON: ${displayError(error)}`,
    };
  }

  const examples = Array.isArray(parsed)
    ? parsed
    : parsed !== null && typeof parsed === "object" && Array.isArray(parsed.examples)
      ? parsed.examples
      : null;

  if (!examples) {
    return {
      success: false,
      examples: [],
      error: 'Invalid benchmark schema: expected an array or an object with an "examples" array.',
    };
  }

  const requiredFields = ["prompt", "reference", "modelAOutput", "modelBOutput"];
  const validatedExamples = [];

  for (const [index, example] of examples.entries()) {
    if (example === null || typeof example !== "object" || Array.isArray(example)) {
      return {
        success: false,
        examples: [],
        error: `Invalid benchmark schema: example ${index + 1} must be an object.`,
      };
    }

    for (const field of requiredFields) {
      if (typeof example[field] !== "string") {
        return {
          success: false,
          examples: [],
          error: `Invalid benchmark schema: example ${index + 1} is missing required string field "${field}".`,
        };
      }
    }

    validatedExamples.push({
      id: typeof example.id === "string" && example.id.trim() !== ""
        ? example.id
        : `imported-${index + 1}`,
      category: typeof example.category === "string" && example.category.trim() !== ""
        ? example.category
        : "Imported",
      prompt: example.prompt,
      reference: example.reference,
      modelAOutput: example.modelAOutput,
      modelBOutput: example.modelBOutput,
      manualReview: REVIEW_OPTIONS[0][0],
    });
  }

  return { success: true, examples: validatedExamples, error: null };
}

function reportExample(example, result) {
  return {
    id: example.id ?? "",
    category: example.category ?? "",
    prompt: example.prompt ?? "",
    reference: example.reference ?? "",
    modelAOutput: example.modelAOutput ?? "",
    modelBOutput: example.modelBOutput ?? "",
    manualReview: example.manualReview ?? REVIEW_OPTIONS[0][0],
    evaluation: result ?? null,
  };
}

export function buildEvaluationReportJson(examples, evaluationResult) {
  const report = {
    reportName: "Client-Side Benchmark Evaluation",
    scope: "Evaluates user-provided or static sample outputs only; no live model inference occurs.",
    metricsDocumentation: METRICS_DOCUMENTATION,
    macroAverages: evaluationResult.macroAverages,
    winners: evaluationResult.winners,
    examples: examples.map((example, index) =>
      reportExample(example, evaluationResult.results[index])),
  };

  return JSON.stringify(report, null, 2);
}

function escapeCsv(value) {
  const text = value === null || value === undefined ? "" : String(value);
  return `"${text.replaceAll('"', '""')}"`;
}

export function buildEvaluationReportCsv(examples, evaluationResult) {
  const headers = [
    "id",
    "category",
    "prompt",
    "reference",
    "modelAOutput",
    "modelBOutput",
    "manualReview",
    ...METRICS.map(({ key }) => `modelA_${key}`),
    ...METRICS.map(({ key }) => `modelB_${key}`),
  ];
  const rows = [headers.map(escapeCsv).join(",")];

  for (const [index, example] of examples.entries()) {
    const result = evaluationResult.results[index];
    const fields = [
      example.id,
      example.category,
      example.prompt,
      example.reference,
      example.modelAOutput,
      example.modelBOutput,
      example.manualReview,
      ...METRICS.map(({ key }) => result?.modelA?.[key]),
      ...METRICS.map(({ key }) => result?.modelB?.[key]),
    ];
    rows.push(fields.map(escapeCsv).join(","));
  }

  return rows.join("\r\n");
}

function renderMetricDocumentation() {
  const details = createElement("details", "benchmark-rules");
  const summary = createElement("summary", "", "Normalization & Metric Rules");
  const normalizationHeading = createElement("h4", "", "Normalization");
  const normalizationList = createElement("ul");

  for (const rule of METRICS_DOCUMENTATION.normalization) {
    normalizationList.append(createElement("li", "", rule));
  }

  const metricsHeading = createElement("h4", "", "Metrics");
  const metricsList = createElement("ul");
  for (const [name, description] of Object.entries(METRICS_DOCUMENTATION.metrics)) {
    const item = createElement("li");
    const label = createElement("strong", "", `${name}: `);
    item.append(label, document.createTextNode(description));
    metricsList.append(item);
  }

  const limitations = createElement("p", "benchmark-limitations");
  limitations.textContent = METRICS_DOCUMENTATION.limitations.join(" ");
  details.append(summary, normalizationHeading, normalizationList, metricsHeading, metricsList, limitations);
  return details;
}

function makeButton(label, className, onClick) {
  const button = createElement("button", className, label);
  button.type = "button";
  button.addEventListener("click", onClick);
  return button;
}

function createField({ id, label, value, rows, onInput }) {
  const wrapper = createElement("label", "benchmark-field");
  const caption = createElement("span", "", label);
  const textarea = createElement("textarea", "benchmark-textarea");
  textarea.id = id;
  textarea.value = value;
  textarea.rows = rows;
  textarea.addEventListener("input", onInput);
  wrapper.append(caption, textarea);
  return { wrapper, textarea };
}

function formatScore(score) {
  return `${(score * 100).toFixed(1)}%`;
}

function createScoreModel(label, modelKey, scoreValue, winner) {
  const model = createElement("div", "benchmark-score-model");
  model.classList.toggle("is-metric-winner", winner === label);
  const name = createElement("span", "benchmark-score-name", label);
  const score = createElement("strong", "", formatScore(scoreValue));
  model.dataset.model = modelKey;
  model.append(name, score);
  return model;
}

export function initBenchmarkPanel(container) {
  container.replaceChildren();
  container.className = "benchmark-workspace";
  container.dataset.moduleReady = "true";

  let examples = [];
  let evaluationResult = evaluateModelPair(examples);
  let selectedMetric = "tokenF1";
  let customExampleCounter = 0;

  const notice = createElement(
    "p",
    "benchmark-notice",
    "Evaluations use user-provided or static sample outputs only. No live model inference occurs.",
  );
  notice.setAttribute("role", "note");

  const errorBanner = createElement("div", "benchmark-error");
  errorBanner.setAttribute("role", "alert");
  errorBanner.hidden = true;

  const toolbar = createElement("div", "benchmark-toolbar");
  const actions = createElement("div", "benchmark-actions");
  const sampleButton = makeButton("Load Sample Suite", "benchmark-button benchmark-button-primary", () => {
    void loadSampleSuite();
  });
  const importButton = createElement("button", "benchmark-button", "Import JSON File");
  importButton.type = "button";
  const fileInput = createElement("input", "benchmark-file-input");
  fileInput.type = "file";
  fileInput.accept = ".json";
  fileInput.tabIndex = -1;
  fileInput.setAttribute("aria-hidden", "true");
  fileInput.addEventListener("change", async () => {
    const [file] = fileInput.files ?? [];
    fileInput.value = "";
    if (!file) {
      return;
    }
    try {
      applyImportedJson(await file.text());
    } catch (error) {
      showError(`Unable to read the selected JSON file: ${displayError(error)}`);
    }
  });
  importButton.addEventListener("click", () => fileInput.click());

  const addButton = makeButton("Add Empty Example", "benchmark-button", () => {
    customExampleCounter += 1;
    examples.push({
      id: `custom-${customExampleCounter}`,
      category: "Custom",
      prompt: "",
      reference: "",
      modelAOutput: "",
      modelBOutput: "",
      manualReview: REVIEW_OPTIONS[0][0],
    });
    renderExamples();
    updateEvaluation();
  });
  const reevaluateButton = makeButton("Re-Evaluate All", "benchmark-button", updateEvaluation);
  const exportJsonButton = makeButton("Export Report (JSON)", "benchmark-button", () => {
    downloadReport("json");
  });
  const exportCsvButton = makeButton("Export Report (CSV)", "benchmark-button", () => {
    downloadReport("csv");
  });
  actions.append(sampleButton, importButton, fileInput, addButton, reevaluateButton, exportJsonButton, exportCsvButton);

  const metricControl = createElement("label", "benchmark-metric-control");
  const metricLabel = createElement("span", "", "Highlight by metric");
  const metricSelect = createElement("select", "benchmark-select");
  metricSelect.setAttribute("aria-label", "Metric used to highlight the winning model");
  for (const { key, label } of METRICS) {
    const option = createElement("option", "", label);
    option.value = key;
    metricSelect.append(option);
  }
  metricSelect.value = selectedMetric;
  metricSelect.addEventListener("change", () => {
    selectedMetric = metricSelect.value;
    updateEvaluation();
  });
  metricControl.append(metricLabel, metricSelect);
  toolbar.append(actions, metricControl);

  const rules = renderMetricDocumentation();
  const summarySection = createElement("section", "benchmark-summary");
  summarySection.setAttribute("aria-labelledby", "benchmark-summary-title");
  const summaryHeading = createElement("div", "benchmark-section-heading");
  const summaryCopy = createElement("div");
  const summaryTitle = createElement("h3", "", "Macro-average Summary");
  summaryTitle.id = "benchmark-summary-title";
  const summaryDescription = createElement(
    "p",
    "benchmark-summary-description",
    "Scores average each example equally. Missing output or reference content contributes zero.",
  );
  summaryCopy.append(summaryTitle, summaryDescription);
  summaryHeading.append(summaryCopy);
  const summaryGrid = createElement("div", "benchmark-summary-grid");
  const exampleSection = createElement("section", "benchmark-examples");
  exampleSection.setAttribute("aria-labelledby", "benchmark-examples-title");
  const exampleHeading = createElement("div", "benchmark-section-heading");
  const exampleTitle = createElement("h3", "", "Examples");
  exampleTitle.id = "benchmark-examples-title";
  const exampleCount = createElement("span", "benchmark-example-count", "0 examples");
  exampleHeading.append(exampleTitle, exampleCount);
  const exampleList = createElement("div", "benchmark-example-list");
  summarySection.append(summaryHeading, summaryGrid);
  exampleSection.append(exampleHeading, exampleList);

  container.append(notice, errorBanner, toolbar, rules, summarySection, exampleSection);

  function showError(message) {
    errorBanner.textContent = message;
    errorBanner.hidden = false;
  }

  function clearError() {
    errorBanner.textContent = "";
    errorBanner.hidden = true;
  }

  function applyImportedJson(jsonText) {
    const parsed = parseAndValidateBenchmarkJson(jsonText);
    if (!parsed.success) {
      showError(parsed.error);
      return false;
    }

    examples = parsed.examples;
    clearError();
    renderExamples();
    updateEvaluation();
    return true;
  }

  async function loadSampleSuite() {
    sampleButton.disabled = true;
    clearError();
    try {
      const response = await fetch("./data/benchmark_suite.json");
      if (!response.ok) {
        throw new Error(`Sample suite request failed with HTTP ${response.status}.`);
      }
      applyImportedJson(await response.text());
    } catch (error) {
      showError(`Unable to load the sample suite: ${displayError(error)}`);
    } finally {
      sampleButton.disabled = false;
    }
  }

  function makeReviewSelect(example, index) {
    const label = createElement("label", "benchmark-review-control");
    const caption = createElement("span", "", "Manual Review (Human Check)");
    const select = createElement("select", "benchmark-select");
    select.setAttribute("aria-label", `Manual Review (Human Check) for example ${index + 1}`);
    for (const [value, text] of REVIEW_OPTIONS) {
      const option = createElement("option", "", text);
      option.value = value;
      select.append(option);
    }
    select.value = example.manualReview ?? REVIEW_OPTIONS[0][0];
    select.addEventListener("change", () => {
      examples[index].manualReview = select.value;
    });
    label.append(caption, select);
    return label;
  }

  function makeModelEditor(example, index, modelKey, outputField, displayName) {
    const modelSection = createElement("section", "benchmark-model");
    const heading = createElement("div", "benchmark-model-heading");
    const title = createElement("h4", "", displayName);
    const missingBadge = createElement("span", "benchmark-missing-badge", "Missing output");
    missingBadge.hidden = true;
    missingBadge.dataset.missingFor = modelKey;
    heading.append(title, missingBadge);
    const { wrapper: outputFieldWrapper } = createField({
      id: `benchmark-${index}-${outputField}`,
      label: `${displayName} output`,
      value: example[outputField],
      rows: 5,
      onInput: (event) => {
        examples[index][outputField] = event.currentTarget.value;
        updateEvaluation();
      },
    });
    const metricsList = createElement("dl", "benchmark-example-metrics");
    for (const { key, label } of METRICS) {
      const row = createElement("div", "benchmark-example-metric");
      row.dataset.metricRow = key;
      row.append(createElement("dt", "", label), createElement("dd", "", "0.0%"));
      metricsList.append(row);
    }
    modelSection.dataset.model = modelKey;
    modelSection.append(heading, outputFieldWrapper, metricsList);
    return modelSection;
  }

  function renderExamples() {
    exampleList.replaceChildren();
    exampleCount.textContent = `${examples.length} ${examples.length === 1 ? "example" : "examples"}`;

    if (examples.length === 0) {
      exampleList.append(createElement(
        "p",
        "benchmark-empty-state",
        "No examples yet. Load the sample suite, import JSON, or add an empty example.",
      ));
      return;
    }

    for (const [index, example] of examples.entries()) {
      const card = createElement("article", "benchmark-example-card");
      card.dataset.exampleIndex = String(index);
      const heading = createElement("div", "benchmark-example-heading");
      const titleGroup = createElement("div", "benchmark-example-title-group");
      const title = createElement("h4", "", example.category || `Example ${index + 1}`);
      const identifier = createElement("span", "benchmark-example-id", example.id || `example-${index + 1}`);
      titleGroup.append(title, identifier);
      const winnerBadge = createElement("span", "benchmark-winner-badge", "Tie");
      winnerBadge.dataset.exampleWinner = "true";
      heading.append(titleGroup, winnerBadge);

      const inputFields = createElement("div", "benchmark-context-fields");
      const promptField = createField({
        id: `benchmark-${index}-prompt`,
        label: "Prompt",
        value: example.prompt,
        rows: 3,
        onInput: (event) => {
          examples[index].prompt = event.currentTarget.value;
        },
      });
      const referenceField = createField({
        id: `benchmark-${index}-reference`,
        label: "Reference",
        value: example.reference,
        rows: 3,
        onInput: (event) => {
          examples[index].reference = event.currentTarget.value;
          updateEvaluation();
        },
      });
      inputFields.append(promptField.wrapper, referenceField.wrapper);

      const modelGrid = createElement("div", "benchmark-model-grid");
      const modelA = makeModelEditor(example, index, "modelA", "modelAOutput", "Model A");
      const modelB = makeModelEditor(example, index, "modelB", "modelBOutput", "Model B");
      modelGrid.append(modelA, modelB);
      card.append(heading, inputFields, modelGrid, makeReviewSelect(example, index));
      exampleList.append(card);
    }
  }

  function renderSummary() {
    summaryGrid.replaceChildren();
    const averageA = evaluationResult.macroAverages.modelA;
    const averageB = evaluationResult.macroAverages.modelB;

    for (const { key, label } of METRICS) {
      const winner = evaluationResult.winners[key];
      const counts = { "Model A": 0, "Model B": 0, Tie: 0 };
      for (const result of evaluationResult.results) {
        counts[getWinner(result.modelA[key], result.modelB[key])] += 1;
      }

      const card = createElement("article", "benchmark-metric-card");
      card.classList.toggle("is-selected-metric", key === selectedMetric);
      card.dataset.summaryMetric = key;
      const cardHeader = createElement("div", "benchmark-metric-card-heading");
      cardHeader.append(
        createElement("h4", "", label),
        createElement("span", `benchmark-winner-badge ${winner === "Tie" ? "is-tie" : "is-winner"}`, winner),
      );
      const scoreRow = createElement("div", "benchmark-summary-scores");
      const modelAScore = createScoreModel("Model A", "modelA", averageA[key], winner);
      const modelBScore = createScoreModel("Model B", "modelB", averageB[key], winner);
      scoreRow.append(modelAScore, modelBScore);
      const countLine = createElement(
        "p",
        "benchmark-winner-counts",
        `Per-example: A ${counts["Model A"]} · B ${counts["Model B"]} · ties ${counts.Tie}`,
      );
      card.append(cardHeader, scoreRow, countLine);
      summaryGrid.append(card);
    }
  }

  function updateExampleCards() {
    for (const [index] of evaluationResult.results.entries()) {
      const card = exampleList.querySelector(`[data-example-index="${index}"]`);
      if (!card) {
        continue;
      }
      const example = examples[index];
      const liveResult = {
        modelA: evaluatePrediction(example.modelAOutput, example.reference),
        modelB: evaluatePrediction(example.modelBOutput, example.reference),
      };
      const winner = getWinner(liveResult.modelA[selectedMetric], liveResult.modelB[selectedMetric]);
      const winnerBadge = card.querySelector("[data-example-winner]");
      winnerBadge.textContent = winner;
      winnerBadge.classList.toggle("is-tie", winner === "Tie");
      winnerBadge.classList.toggle("is-winner", winner !== "Tie");

      for (const [modelKey, modelResult] of [["modelA", liveResult.modelA], ["modelB", liveResult.modelB]]) {
        const modelSection = card.querySelector(`[data-model="${modelKey}"]`);
        const missingBadge = modelSection.querySelector(`[data-missing-for="${modelKey}"]`);
        missingBadge.hidden = !modelResult.missingPrediction;
        modelSection.classList.toggle(
          "is-example-winner",
          winner === (modelKey === "modelA" ? "Model A" : "Model B"),
        );
        for (const { key } of METRICS) {
          const row = modelSection.querySelector(`[data-metric-row="${key}"]`);
          row.classList.toggle("is-selected-metric", key === selectedMetric);
          row.classList.toggle(
            "is-metric-winner",
            key === selectedMetric && winner === (modelKey === "modelA" ? "Model A" : "Model B"),
          );
          row.querySelector("dd").textContent = formatScore(modelResult[key]);
        }
      }
    }
  }

  function updateEvaluation() {
    evaluationResult = evaluateModelPair(examples);
    renderSummary();
    updateExampleCards();
    globalThis.qloraEvaluationWorkbench?.setState("benchmarkSummary", {
      exampleCount: examples.length,
      selectedMetric,
      macroAverages: evaluationResult.macroAverages,
      winners: evaluationResult.winners,
    });
  }

  function downloadReport(format) {
    try {
      const content = format === "json"
        ? buildEvaluationReportJson(examples, evaluationResult)
        : buildEvaluationReportCsv(examples, evaluationResult);
      const mimeType = format === "json" ? "application/json" : "text/csv";
      const blob = new Blob([content], { type: `${mimeType};charset=utf-8` });
      const url = URL.createObjectURL(blob);
      const link = createElement("a");
      link.href = url;
      link.download = `benchmark-evaluation.${format}`;
      document.body.append(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 0);
      clearError();
    } catch (error) {
      showError(`Unable to export the ${format.toUpperCase()} report: ${displayError(error)}`);
    }
  }

  renderExamples();
  updateEvaluation();
}
