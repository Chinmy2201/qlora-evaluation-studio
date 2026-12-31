import { normalizeText } from "./metrics.js";

export const STORAGE_KEY = "qlora_eval_studio_experiments_v1";

const REQUIRED_DATASET_FIELDS = ["prompt", "reference", "modelAOutput", "modelBOutput"];
const TARGET_MODULES = [
  "q_proj",
  "k_proj",
  "v_proj",
  "o_proj",
  "gate_proj",
  "up_proj",
  "down_proj",
];
const CREDENTIAL_PATTERNS = [
  /(?:password|passwd|passphrase|token|secret|api[_ -]?key|credential)\s*(?:=|:|\bis\b)\s*\S+/i,
  /\bbearer\s+[a-z0-9._~+/-]{12,}/i,
  /\b(?:sk-[a-z0-9_-]{16,}|gh[pousr]_[a-z0-9]{20,}|github_pat_[a-z0-9_]{20,}|akia[0-9a-z]{16})\b/i,
  /\b[a-z0-9_-]{40,}\b/i,
];

let generatedIdCounter = 0;

function getDefaultStorage() {
  try {
    return globalThis.localStorage;
  } catch {
    return undefined;
  }
}

function errorMessage(error) {
  return error instanceof Error ? error.message : String(error);
}

function unavailableStorageResult() {
  return {
    ok: false,
    records: [],
    error: "Browser localStorage is unavailable in this context.",
  };
}

function isRecord(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function secretLikeText(value) {
  return CREDENTIAL_PATTERNS.some((pattern) => pattern.test(value));
}

function containsCredentialLikeValue(value) {
  if (typeof value === "string") {
    return secretLikeText(value);
  }
  if (Array.isArray(value)) {
    return value.some(containsCredentialLikeValue);
  }
  if (!isRecord(value)) {
    return false;
  }

  const sensitiveKey = /(password|passwd|passphrase|token|secret|credential|api.?key)/i;
  return Object.entries(value).some(([key, child]) =>
    sensitiveKey.test(key) || containsCredentialLikeValue(child));
}

function storageRecords(storage) {
  if (storage === null || storage === undefined) {
    return unavailableStorageResult();
  }

  let rawValue;
  try {
    if (typeof storage.getItem !== "function") {
      return unavailableStorageResult();
    }
    rawValue = storage.getItem(STORAGE_KEY);
  } catch (error) {
    return {
      ok: false,
      records: [],
      error: `Could not read experiment history from localStorage: ${errorMessage(error)}`,
    };
  }

  if (rawValue === null) {
    return { ok: true, records: [], error: null };
  }

  let records;
  try {
    records = JSON.parse(rawValue);
  } catch (error) {
    return {
      ok: false,
      records: [],
      error: `Saved experiment history contains invalid JSON: ${errorMessage(error)}`,
    };
  }

  if (
    !Array.isArray(records)
    || records.some((record) =>
      !isRecord(record)
      || typeof record.id !== "string"
      || typeof record.name !== "string"
      || typeof record.savedAt !== "string"
      || containsCredentialLikeValue(record))
  ) {
    return {
      ok: false,
      records: [],
      error: "Saved experiment history has an invalid structure or credential-like content; it was not changed.",
    };
  }

  return { ok: true, records, error: null };
}

export function loadSavedExperiments(storage = getDefaultStorage()) {
  return storageRecords(storage);
}

function validateSafeRecordText(name, notes, snapshot) {
  let serializedSnapshot;
  try {
    serializedSnapshot = JSON.stringify(snapshot);
  } catch (error) {
    return `Experiment snapshot must be JSON-serializable: ${errorMessage(error)}`;
  }

  if (
    secretLikeText(name)
    || secretLikeText(notes)
    || containsCredentialLikeValue(snapshot)
    || (serializedSnapshot !== undefined && secretLikeText(serializedSnapshot))
  ) {
    return "Experiment history cannot store password-, token-, secret-, or credential-like content.";
  }
  return null;
}

function writeRecords(storage, records, failurePrefix) {
  if (storage === null || storage === undefined) {
    return { ok: false, records, error: "Browser localStorage is unavailable in this context." };
  }
  try {
    if (typeof storage.setItem !== "function") {
      return { ok: false, records, error: "Browser localStorage is unavailable in this context." };
    }
    storage.setItem(STORAGE_KEY, JSON.stringify(records));
    return { ok: true, records, error: null };
  } catch (error) {
    const isQuotaError = error?.name === "QuotaExceededError"
      || error?.name === "NS_ERROR_DOM_QUOTA_REACHED"
      || error?.code === 22
      || error?.code === 1014;
    return {
      ok: false,
      records,
      error: isQuotaError
        ? "Browser storage quota exceeded; the experiment was not saved."
        : `${failurePrefix}: ${errorMessage(error)}`,
    };
  }
}

export function saveExperimentRecord(record, storage = getDefaultStorage()) {
  if (!isRecord(record)) {
    return { ok: false, records: [], error: "Experiment record must be an object." };
  }

  const recordName = typeof record.name === "string"
    ? record.name
    : typeof record.title === "string"
      ? record.title
      : "";
  if (recordName.trim() === "") {
    return { ok: false, records: [], error: "Experiment name is required." };
  }
  const notes = record.notes === undefined ? "" : record.notes;
  if (typeof notes !== "string") {
    return { ok: false, records: [], error: "Experiment notes must be text." };
  }

  let snapshot;
  try {
    snapshot = record.snapshot === undefined
      ? null
      : JSON.parse(JSON.stringify(record.snapshot));
  } catch (error) {
    return {
      ok: false,
      records: [],
      error: `Experiment snapshot must be JSON-serializable: ${errorMessage(error)}`,
    };
  }

  const secretError = validateSafeRecordText(recordName, notes, snapshot);
  if (secretError) {
    return { ok: false, records: [], error: secretError };
  }

  const loaded = storageRecords(storage);
  if (!loaded.ok) {
    return loaded;
  }

  generatedIdCounter += 1;
  const newRecord = {
    id: `experiment-${Date.now()}-${generatedIdCounter}`,
    name: recordName.trim(),
    notes,
    savedAt: new Date().toISOString(),
    snapshot,
  };
  const saved = writeRecords(
    storage,
    [newRecord, ...loaded.records],
    "Could not save experiment history",
  );
  return saved.ok ? saved : { ...saved, records: loaded.records };
}

export function deleteExperimentRecord(id, storage = getDefaultStorage()) {
  const loaded = storageRecords(storage);
  if (!loaded.ok) {
    return loaded;
  }

  const updated = loaded.records.filter((record) => record.id !== id);
  const deleted = writeRecords(storage, updated, "Could not delete the experiment");
  return deleted.ok ? deleted : { ...deleted, records: loaded.records };
}

export function clearAllExperiments(storage = getDefaultStorage()) {
  return writeRecords(storage, [], "Could not clear experiment history");
}

export function exportExperimentsJson(records) {
  if (!Array.isArray(records)) {
    throw new TypeError("Experiment records must be an array.");
  }
  const serialized = JSON.stringify(records, null, 2);
  if (containsCredentialLikeValue(records) || secretLikeText(serialized)) {
    throw new Error("Export blocked because the history contains credential-like content.");
  }
  return serialized;
}

function invalidDatasetResult(parseError) {
  return {
    valid: false,
    parseError,
    totalRows: 0,
    validCount: 0,
    excludedCount: 0,
    duplicateCount: 0,
    validRows: [],
    excludedRows: [],
    duplicateGroups: [],
  };
}

function normalizeIdentifier(value) {
  return typeof value === "string" ? value.normalize("NFKC").trim().toLowerCase() : "";
}

function groupOccurrences(rows, keySelector, type) {
  const groups = new Map();
  for (const [index, row] of rows.entries()) {
    const key = keySelector(row);
    if (key === null) {
      continue;
    }
    const indices = groups.get(key) ?? [];
    indices.push(index);
    groups.set(key, indices);
  }

  return Array.from(groups, ([key, indices]) => ({ type, key, indices }))
    .filter((group) => group.indices.length > 1);
}

function rowFieldType(value) {
  if (value === null) {
    return "null";
  }
  if (Array.isArray(value)) {
    return "array";
  }
  return typeof value;
}

export function validateBenchmarkDataset(rawInput) {
  let parsed = rawInput;
  if (typeof rawInput === "string") {
    try {
      parsed = JSON.parse(rawInput);
    } catch (error) {
      return invalidDatasetResult(`Malformed JSON: ${errorMessage(error)}`);
    }
  }

  const rows = Array.isArray(parsed)
    ? parsed
    : isRecord(parsed) && Array.isArray(parsed.examples)
      ? parsed.examples
      : null;
  if (rows === null) {
    return invalidDatasetResult('Invalid dataset structure: expected an array or an object with an "examples" array.');
  }

  const rowReasons = rows.map((row) => {
    const reasons = [];
    if (!isRecord(row)) {
      reasons.push("Row must be an object.");
      return reasons;
    }

    for (const field of REQUIRED_DATASET_FIELDS) {
      if (!Object.prototype.hasOwnProperty.call(row, field)) {
        reasons.push(`Missing required field "${field}".`);
      } else if (typeof row[field] !== "string") {
        reasons.push(`Field "${field}" must be a string (received ${rowFieldType(row[field])}).`);
      } else if (row[field].trim() === "") {
        reasons.push(`Field "${field}" must not be empty.`);
      }
    }
    return reasons;
  });

  const duplicateGroups = [
    ...groupOccurrences(
      rows,
      (row) => isRecord(row) && normalizeIdentifier(row.id) !== ""
        ? `id:${normalizeIdentifier(row.id)}`
        : null,
      "duplicate_id",
    ),
    ...groupOccurrences(
      rows,
      (row) => {
        if (
          !isRecord(row)
          || typeof row.prompt !== "string"
          || typeof row.reference !== "string"
        ) {
          return null;
        }
        const prompt = normalizeText(row.prompt);
        const reference = normalizeText(row.reference);
        return prompt === "" || reference === ""
          ? null
          : `prompt_reference:${JSON.stringify([prompt, reference])}`;
      },
      "duplicate_prompt_reference",
    ),
  ];

  const duplicateRowReasons = rows.map(() => []);
  const duplicateRows = new Set();
  for (const group of duplicateGroups) {
    const firstValidIndex = group.indices.find((index) => rowReasons[index].length === 0);
    if (firstValidIndex === undefined) {
      continue;
    }

    for (const index of group.indices) {
      if (index === firstValidIndex || rowReasons[index].length > 0) {
        continue;
      }
      const matchDescription = group.type === "duplicate_id"
        ? `duplicate ID "${rows[firstValidIndex].id}"`
        : "matching normalized prompt and reference";
      duplicateRowReasons[index].push(
        `Duplicate row: ${matchDescription}; first valid match is row ${firstValidIndex + 1}.`,
      );
      duplicateRows.add(index);
    }
  }

  const validRows = [];
  const excludedRows = [];
  for (const [index, row] of rows.entries()) {
    const reasons = [...rowReasons[index], ...duplicateRowReasons[index]];
    if (reasons.length > 0) {
      excludedRows.push({
        index,
        id: isRecord(row) && typeof row.id === "string" ? row.id : null,
        reasons,
      });
    } else {
      validRows.push(row);
    }
  }

  return {
    valid: excludedRows.length === 0,
    parseError: null,
    totalRows: rows.length,
    validCount: validRows.length,
    excludedCount: excludedRows.length,
    duplicateCount: duplicateRows.size,
    validRows,
    excludedRows,
    duplicateGroups: duplicateGroups.map((group) => ({
      type: group.type,
      value: group.type === "duplicate_id"
        ? group.key.slice(group.key.indexOf(":") + 1)
        : "normalized prompt and reference",
      indices: [...group.indices],
    })),
  };
}

export function buildDeterministicSplitPreview(validRows, evalRatio = 0.2) {
  if (!Array.isArray(validRows)) {
    throw new TypeError("validRows must be an array.");
  }
  if (typeof evalRatio !== "number" || !Number.isFinite(evalRatio) || evalRatio < 0 || evalRatio > 1) {
    throw new RangeError("evalRatio must be a finite number between 0 and 1.");
  }

  const totalCount = validRows.length;
  let evalCount = Math.round(totalCount * evalRatio);
  if (totalCount > 1 && evalRatio > 0 && evalRatio < 1) {
    evalCount = Math.min(totalCount - 1, Math.max(1, evalCount));
  }

  const evalIndices = new Set();
  for (let position = 0; position < evalCount; position += 1) {
    evalIndices.add(Math.floor(((position + 1) * totalCount) / evalCount) - 1);
  }

  const trainPreview = [];
  const evalPreview = [];
  for (const [index, row] of validRows.entries()) {
    (evalIndices.has(index) ? evalPreview : trainPreview).push(row);
  }

  return {
    trainPreview,
    evalPreview,
    trainCount: trainPreview.length,
    evalCount: evalPreview.length,
    totalCount,
    evalRatio,
  };
}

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

function makeButton(text, className, handler) {
  const button = createElement("button", className, text);
  button.type = "button";
  button.addEventListener("click", handler);
  return button;
}

function makeCountCard(label) {
  const card = createElement("div", "experiments-count-card");
  card.append(
    createElement("span", "experiments-count-label", label),
    createElement("strong", "experiments-count-value", "0"),
  );
  return card;
}

function makeCountValue(card) {
  return card.querySelector(".experiments-count-value");
}

function safeNumber(value) {
  if (value === "") {
    return null;
  }
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

function takeConfigurationSnapshot(datasetSummary) {
  const bridge = globalThis.qloraEvaluationWorkbench;
  const benchmarkPanel = document.querySelector("#benchmark-panel");
  const qloraPanel = document.querySelector("#qlora-panel");
  const memoryPanel = document.querySelector("#memory-panel");
  const benchmarkState = bridge?.getState("benchmarkSummary");
  const qloraState = bridge?.getState("qloraSummary");
  const memoryState = bridge?.getState("memorySummary");
  const benchmarkMetric = benchmarkPanel?.querySelector('[aria-label="Metric used to highlight the winning model"]');
  const benchmark = benchmarkState
    ? {
        exampleCount: benchmarkState.exampleCount,
        selectedMetric: benchmarkState.selectedMetric,
        macroAverages: benchmarkState.macroAverages,
        winners: benchmarkState.winners,
        note: "Prompt, reference, and model output text are intentionally excluded from snapshots.",
      }
    : {
        exampleCount: benchmarkPanel?.querySelectorAll(".benchmark-example-card").length ?? 0,
        selectedMetric: benchmarkMetric?.value ?? null,
        note: "Prompt, reference, and model output text are intentionally excluded from snapshots.",
      };

  const qlora = nullRecord();
  if (isRecord(qloraState?.configuration)) {
    Object.assign(qlora, qloraState.configuration, {
      valid: qloraState.valid,
      estimate: qloraState.estimate,
    });
  }
  const qloraFields = [
    ["preset", "qlora-preset", "string"],
    ["paramsBillions", "qlora-params-billions", "number"],
    ["hiddenSize", "qlora-hidden-size", "number"],
    ["numLayers", "qlora-num-layers", "number"],
    ["quantType", "qlora-quant-type", "string"],
    ["doubleQuant", "qlora-double-quant", "checkbox"],
    ["computeDtype", "qlora-compute-dtype", "string"],
    ["loraRank", "qlora-rank", "number"],
    ["loraAlpha", "qlora-alpha", "number"],
    ["loraDropout", "qlora-dropout", "number"],
    ["learningRate", "qlora-learning-rate", "number"],
    ["epochs", "qlora-epochs", "number"],
    ["microBatchSize", "qlora-micro-batch-size", "number"],
    ["gradientAccumulation", "qlora-gradient-accumulation", "number"],
    ["maxSeqLength", "qlora-max-seq-length", "number"],
  ];
  for (const [key, id, valueType] of qloraFields) {
    if (Object.prototype.hasOwnProperty.call(qlora, key)) {
      continue;
    }
    const input = qloraPanel?.querySelector(`#${id}`);
    if (input) {
      qlora[key] = valueType === "checkbox"
        ? input.checked
        : valueType === "number"
          ? safeNumber(input.value)
          : input.value;
    }
  }
  if (!Object.prototype.hasOwnProperty.call(qlora, "targetModules")) {
    qlora.targetModules = Array.from(
      qloraPanel?.querySelectorAll("[data-target-module]:checked") ?? [],
      (input) => input.value,
    ).filter((moduleName) => TARGET_MODULES.includes(moduleName));
  }

  const memory = nullRecord();
  if (isRecord(memoryState?.inputs)) {
    Object.assign(memory, memoryState.inputs, {
      valid: memoryState.valid,
      status: memoryState.status,
      totals: memoryState.totals,
    });
  }
  for (const input of memoryPanel?.querySelectorAll("[data-memory-field]") ?? []) {
    const key = input.dataset.memoryField;
    if (Object.prototype.hasOwnProperty.call(memory, key)) {
      continue;
    }
    memory[key] = input.type === "checkbox"
      ? input.checked
      : input.type === "number"
        ? safeNumber(input.value)
        : input.value;
  }

  return {
    source: "Current browser workbench settings",
    benchmark,
    qlora,
    memory,
    datasetValidation: datasetSummary
      ? {
          totalRows: datasetSummary.totalRows,
          validCount: datasetSummary.validCount,
          excludedCount: datasetSummary.excludedCount,
          duplicateCount: datasetSummary.duplicateCount,
        }
      : null,
  };
}

function nullRecord() {
  return Object.create(null);
}

function applyConfigurationSnapshot(snapshot, status) {
  if (!isRecord(snapshot)) {
    status.textContent = "This saved record has no configuration snapshot to load.";
    return;
  }

  const qloraPanel = document.querySelector("#qlora-panel");
  const memoryPanel = document.querySelector("#memory-panel");
  const benchmarkPanel = document.querySelector("#benchmark-panel");
  const qloraIds = {
    preset: "qlora-preset",
    paramsBillions: "qlora-params-billions",
    hiddenSize: "qlora-hidden-size",
    numLayers: "qlora-num-layers",
    quantType: "qlora-quant-type",
    doubleQuant: "qlora-double-quant",
    computeDtype: "qlora-compute-dtype",
    loraRank: "qlora-rank",
    loraAlpha: "qlora-alpha",
    loraDropout: "qlora-dropout",
    learningRate: "qlora-learning-rate",
    epochs: "qlora-epochs",
    microBatchSize: "qlora-micro-batch-size",
    gradientAccumulation: "qlora-gradient-accumulation",
    maxSeqLength: "qlora-max-seq-length",
  };
  let loadedValues = 0;
  let benchmarkRestored = false;

  if (benchmarkPanel && isRecord(snapshot.benchmark)) {
    const metricSelect = benchmarkPanel.querySelector(
      '[aria-label="Metric used to highlight the winning model"]',
    );
    if (
      metricSelect
      && Array.from(metricSelect.options, (option) => option.value)
        .includes(snapshot.benchmark.selectedMetric)
    ) {
      metricSelect.value = snapshot.benchmark.selectedMetric;
      metricSelect.dispatchEvent(new Event("change", { bubbles: true }));
      loadedValues += 1;
      benchmarkRestored = true;
    }
  }

  if (qloraPanel && isRecord(snapshot.qlora)) {
    for (const [key, id] of Object.entries(qloraIds)) {
      if (!Object.prototype.hasOwnProperty.call(snapshot.qlora, key)) {
        continue;
      }
      const input = qloraPanel.querySelector(`#${id}`);
      if (!input) {
        continue;
      }
      if (input.type === "checkbox") {
        input.checked = snapshot.qlora[key] === true;
      } else if (typeof snapshot.qlora[key] === "string" || typeof snapshot.qlora[key] === "number") {
        input.value = String(snapshot.qlora[key]);
      }
      input.dispatchEvent(new Event("input", { bubbles: true }));
      input.dispatchEvent(new Event("change", { bubbles: true }));
      loadedValues += 1;
    }
    if (Array.isArray(snapshot.qlora.targetModules)) {
      for (const input of qloraPanel.querySelectorAll("[data-target-module]")) {
        input.checked = TARGET_MODULES.includes(input.value)
          && snapshot.qlora.targetModules.includes(input.value);
        input.dispatchEvent(new Event("change", { bubbles: true }));
      }
    }
  }

  if (memoryPanel && isRecord(snapshot.memory)) {
    for (const input of memoryPanel.querySelectorAll("[data-memory-field]")) {
      const key = input.dataset.memoryField;
      if (!Object.prototype.hasOwnProperty.call(snapshot.memory, key)) {
        continue;
      }
      const value = snapshot.memory[key];
      if (input.type === "checkbox") {
        input.checked = value === true;
      } else if (typeof value === "string" || typeof value === "number") {
        input.value = String(value);
      }
      input.dispatchEvent(new Event("input", { bubbles: true }));
      loadedValues += 1;
    }
  }

  const benchmarkConfirmation = benchmarkRestored
    ? ` Benchmark summary selection restored for ${
        Number.isInteger(snapshot.benchmark.exampleCount) ? snapshot.benchmark.exampleCount : "saved"
      } examples; dataset text was not stored.`
    : "";
  status.textContent = loadedValues > 0
    ? `Saved configuration settings were restored.${benchmarkConfirmation}`
    : "No matching QLoRA or memory settings were available to load.";
}

function downloadJson(filename, content) {
  const blob = new Blob([content], { type: "application/json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const link = createElement("a");
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
}

export function initExperimentsPanel(container) {
  container.replaceChildren();
  container.className = "experiments-workspace";
  container.dataset.moduleReady = "true";

  let lastDatasetReport = null;
  let savedExperiments = [];

  const datasetSection = createElement("section", "experiments-section");
  datasetSection.setAttribute("aria-labelledby", "dataset-validator-title");
  const datasetHeader = createElement("div", "experiments-section-heading");
  const datasetHeaderCopy = createElement("div");
  const datasetTitle = createElement("h3", "", "Dataset Validator & Split Preview");
  datasetTitle.id = "dataset-validator-title";
  const datasetDescription = createElement(
    "p",
    "",
    "Validate benchmark rows before use. Invalid rows and duplicate examples are reported with reasons; they are never silently removed.",
  );
  datasetHeaderCopy.append(datasetTitle, datasetDescription);
  datasetHeader.append(datasetHeaderCopy);

  const datasetActions = createElement("div", "experiments-dataset-actions");
  const loadSampleButton = makeButton("Load Sample Dataset", "experiments-button experiments-button-primary", () => {
    void loadSampleDataset();
  });
  const fileInput = createElement("input", "experiments-file-input");
  fileInput.type = "file";
  fileInput.accept = ".json";
  fileInput.tabIndex = -1;
  fileInput.setAttribute("aria-hidden", "true");
  const fileButton = makeButton("Validate JSON File", "experiments-button", () => fileInput.click());
  const pasteLabel = createElement("label", "experiments-json-label");
  pasteLabel.append(createElement("span", "", "Paste dataset JSON"));
  const pasteInput = createElement("textarea", "experiments-json-input");
  pasteInput.rows = 8;
  pasteInput.spellcheck = false;
  pasteInput.setAttribute("aria-label", "Paste benchmark dataset JSON");
  pasteInput.placeholder = '{"examples":[{"prompt":"...","reference":"...","modelAOutput":"...","modelBOutput":"..."}]}';
  pasteLabel.append(pasteInput);
  const validateButton = makeButton("Validate Dataset", "experiments-button", () => {
    renderDatasetReport(validateBenchmarkDataset(pasteInput.value));
  });
  datasetActions.append(loadSampleButton, fileButton, fileInput);

  const datasetError = createElement("div", "experiments-error");
  datasetError.setAttribute("role", "alert");
  datasetError.hidden = true;
  const reportContainer = createElement("div", "experiments-dataset-report");
  reportContainer.setAttribute("aria-live", "polite");
  datasetSection.append(
    datasetHeader,
    datasetActions,
    pasteLabel,
    validateButton,
    datasetError,
    reportContainer,
  );

  const historySection = createElement("section", "experiments-section");
  historySection.setAttribute("aria-labelledby", "experiment-history-title");
  const historyNotice = createElement("aside", "experiments-local-notice");
  historyNotice.setAttribute("role", "note");
  historyNotice.append(
    createElement("strong", "", "Local-only experiment history"),
    createElement(
      "p",
      "",
      "Experiment history is saved ONLY in this browser's localStorage on this device and is NOT cloud-synced. Do not enter passwords, tokens, secrets, or credentials. Snapshots omit benchmark prompt, reference, and output text.",
    ),
  );
  const historyHeading = createElement("div", "experiments-section-heading");
  const historyHeaderCopy = createElement("div");
  const historyTitle = createElement("h3", "", "Local Experiment History");
  historyTitle.id = "experiment-history-title";
  const historyDescription = createElement(
    "p",
    "",
    "Saved records contain a name, notes, and a structured configuration summary; they remain on this device.",
  );
  historyHeaderCopy.append(historyTitle, historyDescription);
  historyHeading.append(historyHeaderCopy);

  const historyForm = createElement("div", "experiments-save-form");
  const nameField = createElement("label", "experiments-form-field");
  nameField.append(createElement("span", "", "Experiment Name"));
  const nameInput = createElement("input", "experiments-text-input");
  nameInput.type = "text";
  nameInput.maxLength = 120;
  nameInput.autocomplete = "off";
  nameField.append(nameInput);
  const notesField = createElement("label", "experiments-form-field");
  notesField.append(createElement("span", "", "Notes"));
  const notesInput = createElement("textarea", "experiments-notes-input");
  notesInput.rows = 3;
  notesInput.maxLength = 2000;
  notesField.append(notesInput);
  const saveButton = makeButton("Save Current Snapshot", "experiments-button experiments-button-primary", saveCurrentSnapshot);
  historyForm.append(nameField, notesField, saveButton);

  const historyStatus = createElement("p", "experiments-history-status");
  historyStatus.setAttribute("role", "status");
  historyStatus.setAttribute("aria-live", "polite");
  const exportAllButton = makeButton("Export All (JSON)", "experiments-button", exportAll);
  const historyList = createElement("div", "experiments-history-list");
  historySection.append(
    historyNotice,
    historyHeading,
    historyForm,
    historyStatus,
    exportAllButton,
    historyList,
  );

  container.append(datasetSection, historySection);

  async function loadSampleDataset() {
    loadSampleButton.disabled = true;
    clearDatasetError();
    try {
      const response = await fetch("./data/benchmark_suite.json");
      if (!response.ok) {
        throw new Error(`Sample dataset request failed with HTTP ${response.status}.`);
      }
      renderDatasetReport(validateBenchmarkDataset(await response.text()));
    } catch (error) {
      showDatasetError(`Unable to load the sample dataset: ${errorMessage(error)}`);
    } finally {
      loadSampleButton.disabled = false;
    }
  }

  function clearDatasetError() {
    datasetError.textContent = "";
    datasetError.hidden = true;
  }

  function showDatasetError(message) {
    datasetError.textContent = message;
    datasetError.hidden = false;
  }

  function renderDatasetReport(report) {
    lastDatasetReport = report;
    reportContainer.replaceChildren();
    if (report.parseError) {
      clearDatasetError();
      showDatasetError(report.parseError);
    } else {
      clearDatasetError();
    }

    const counts = createElement("div", "experiments-count-grid");
    const countCards = [
      ["Total rows", report.totalRows],
      ["Valid rows", report.validCount],
      ["Excluded rows", report.excludedCount],
      ["Duplicate rows", report.duplicateCount],
    ];
    for (const [label, value] of countCards) {
      const card = makeCountCard(label);
      makeCountValue(card).textContent = String(value);
      counts.append(card);
    }
    reportContainer.append(counts);

    if (report.excludedRows.length > 0) {
      const excludedDetails = createElement("details", "experiments-report-details");
      excludedDetails.open = true;
      excludedDetails.append(
        createElement("summary", "", "Excluded rows and reasons"),
      );
      const excludedList = createElement("ul", "experiments-row-list");
      for (const excluded of report.excludedRows) {
        const label = excluded.id === null ? "" : ` (id: ${excluded.id})`;
        const item = createElement(
          "li",
          "",
          `Row ${excluded.index + 1}${label}: ${excluded.reasons.join(" ")}`,
        );
        excludedList.append(item);
      }
      excludedDetails.append(excludedList);
      reportContainer.append(excludedDetails);
    }

    if (report.duplicateGroups.length > 0) {
      const duplicateDetails = createElement("details", "experiments-report-details");
      duplicateDetails.open = true;
      duplicateDetails.append(createElement("summary", "", "Duplicate groups"));
      const duplicateList = createElement("ul", "experiments-row-list");
      for (const group of report.duplicateGroups) {
        const rows = group.indices.map((index) => index + 1).join(", ");
        const groupDescription = group.type === "duplicate_id"
          ? `Duplicate ID "${group.value}" on rows ${rows}.`
          : `Matching normalized prompt + reference on rows ${rows}.`;
        duplicateList.append(createElement("li", "", groupDescription));
      }
      duplicateDetails.append(duplicateList);
      reportContainer.append(duplicateDetails);
    }

    const split = buildDeterministicSplitPreview(report.validRows, 0.2);
    const splitSection = createElement("div", "experiments-split-preview");
    splitSection.append(
      createElement(
        "p",
        "",
        `Deterministic 80/20 preview: ${split.trainCount} training rows and ${split.evalCount} evaluation rows.`,
      ),
    );
    const splitGrid = createElement("div", "experiments-split-grid");
    for (const [label, splitRows] of [
      ["Train preview", split.trainPreview],
      ["Evaluation preview", split.evalPreview],
    ]) {
      const group = createElement("div", "experiments-split-group");
      group.append(createElement("h4", "", `${label} (${splitRows.length})`));
      const list = createElement("ul", "experiments-row-list");
      if (splitRows.length === 0) {
        list.append(createElement("li", "", "No rows in this preview."));
      }
      for (const row of splitRows) {
        const labelText = [row.id, row.category].filter(
          (value) => typeof value === "string" && value.trim() !== "",
        ).join(" · ") || "Example";
        list.append(createElement("li", "", labelText));
      }
      group.append(list);
      splitGrid.append(group);
    }
    splitSection.append(splitGrid);
    reportContainer.append(splitSection);
  }

  fileInput.addEventListener("change", async () => {
    const [file] = fileInput.files ?? [];
    fileInput.value = "";
    if (!file) {
      return;
    }
    clearDatasetError();
    try {
      renderDatasetReport(validateBenchmarkDataset(await file.text()));
    } catch (error) {
      showDatasetError(`Unable to read the selected dataset file: ${errorMessage(error)}`);
    }
  });

  function refreshHistory() {
    const result = loadSavedExperiments();
    savedExperiments = result.records;
    renderHistory(result);
  }

  function renderHistory(result) {
    historyList.replaceChildren();
    if (!result.ok) {
      historyStatus.textContent = result.error;
      historyStatus.classList.add("has-error");
      historyList.append(createElement(
        "p",
        "experiments-empty-state",
        "History is unavailable. Existing data was not changed.",
      ));
      return;
    }

    historyStatus.textContent = result.records.length === 0
      ? "No experiments saved in this browser yet."
      : `${result.records.length} experiment${result.records.length === 1 ? "" : "s"} saved locally on this device.`;
    historyStatus.classList.remove("has-error");
    if (result.records.length === 0) {
      historyList.append(createElement("p", "experiments-empty-state", "Saved experiment records will appear here."));
      return;
    }

    for (const record of result.records) {
      const card = createElement("article", "experiments-record-card");
      const recordHeader = createElement("div", "experiments-record-header");
      const recordTitle = createElement("h4", "", record.name);
      const date = createElement("time", "experiments-record-date", record.savedAt);
      date.dateTime = record.savedAt;
      recordHeader.append(recordTitle, date);
      const recordActions = createElement("div", "experiments-record-actions");
      const details = createElement("details", "experiments-record-details");
      const detailSummary = createElement("summary", "", "View saved details");
      const note = createElement("p", "experiments-record-notes", record.notes || "No notes.");
      const snapshot = createElement("pre", "experiments-record-snapshot");
      snapshot.textContent = JSON.stringify(record.snapshot, null, 2);
      details.append(detailSummary, note, snapshot);

      const viewButton = makeButton("View", "experiments-button", () => {
        details.open = !details.open;
        if (details.open) {
          details.scrollIntoView({ block: "nearest", behavior: "smooth" });
        }
      });
      const loadButton = makeButton("Load", "experiments-button", () => {
        applyConfigurationSnapshot(record.snapshot, historyStatus);
      });
      const exportButton = makeButton("Export JSON", "experiments-button", () => {
        try {
          downloadJson(
            "experiment-record.json",
            exportExperimentsJson([record]),
          );
          historyStatus.textContent = `Exported "${record.name}" as JSON.`;
          historyStatus.classList.remove("has-error");
        } catch (error) {
          historyStatus.textContent = `Could not export experiment JSON: ${errorMessage(error)}`;
          historyStatus.classList.add("has-error");
        }
      });
      const deleteButton = makeButton("Delete", "experiments-button experiments-button-danger", () => {
        const deleted = deleteExperimentRecord(record.id);
        if (!deleted.ok) {
          renderHistory(deleted);
          return;
        }
        savedExperiments = deleted.records;
        historyStatus.textContent = `Deleted "${record.name}" from this browser's local history.`;
        historyStatus.classList.remove("has-error");
        renderHistory(deleted);
      });
      recordActions.append(viewButton, loadButton, exportButton, deleteButton);
      card.append(recordHeader, recordActions, details);
      historyList.append(card);
    }
  }

  function saveCurrentSnapshot() {
    const name = nameInput.value;
    const notes = notesInput.value;
    const snapshot = takeConfigurationSnapshot(lastDatasetReport);
    const result = saveExperimentRecord({ name, notes, snapshot });
    if (!result.ok) {
      historyStatus.textContent = result.error;
      historyStatus.classList.add("has-error");
      return;
    }
    savedExperiments = result.records;
    nameInput.value = "";
    notesInput.value = "";
    historyStatus.classList.remove("has-error");
    renderHistory(result);
    historyStatus.textContent = `Saved "${result.records[0].name}" to this browser's localStorage on this device.`;
  }

  function exportAll() {
    if (savedExperiments.length === 0) {
      historyStatus.textContent = "There are no saved experiments to export.";
      return;
    }
    try {
      downloadJson("qlora-evaluation-studio-experiments.json", exportExperimentsJson(savedExperiments));
      historyStatus.textContent = "Exported all saved experiments as JSON.";
      historyStatus.classList.remove("has-error");
    } catch (error) {
      historyStatus.textContent = `Could not export experiment history: ${errorMessage(error)}`;
      historyStatus.classList.add("has-error");
    }
  }

  refreshHistory();
}
