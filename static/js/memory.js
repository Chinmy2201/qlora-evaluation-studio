export const BYTES_PER_MIB = 1024 ** 2;
export const BYTES_PER_GIB = 1024 ** 3;

const WEIGHT_FORMATS = ["nf4", "int8", "fp16_bf16", "fp32"];
const ADAPTER_DTYPES = ["fp32", "bf16", "fp16"];
const OPTIMIZER_ASSUMPTIONS = ["adamw_fp32", "adamw_8bit", "sgd_momentum", "none"];
const GRADIENT_DTYPES = ["fp32", "bf16", "fp16"];
const BASE_WEIGHT_BYTES_PER_PARAM = {
  nf4: 0.5,
  int8: 1,
  fp16_bf16: 2,
  fp32: 4,
};
const DTYPE_BYTES_PER_ELEMENT = {
  fp32: 4,
  bf16: 2,
  fp16: 2,
};
const OPTIMIZER_BYTES_PER_PARAM = {
  adamw_fp32: 8,
  adamw_8bit: 2,
  sgd_momentum: 4,
  none: 0,
};
const REQUIRED_COMPONENT_KEYS = [
  "baseWeights",
  "quantMetadata",
  "adapterWeights",
  "adapterGradients",
  "optimizerStates",
  "activationsAndTemp",
  "safetyReserve",
];
const WEIGHT_METADATA_SUGGESTIONS = {
  nf4: 0.127,
  int8: 0,
  fp16_bf16: 0,
  fp32: 0,
};

function isFiniteNumber(value) {
  return typeof value === "number" && Number.isFinite(value);
}

export function validateMemoryInputs(inputs) {
  const errors = [];
  if (inputs === null || typeof inputs !== "object" || Array.isArray(inputs)) {
    return { valid: false, errors: ["Memory inputs must be an object."] };
  }

  if (!isFiniteNumber(inputs.paramsBillions) || inputs.paramsBillions <= 0) {
    errors.push("Model parameter count (billions) must be a finite number greater than 0.");
  }
  if (!WEIGHT_FORMATS.includes(inputs.weightFormat)) {
    errors.push(`Weight format must be one of: ${WEIGHT_FORMATS.join(", ")}.`);
  }
  if (
    !isFiniteNumber(inputs.quantMetadataBitsPerParam)
    || inputs.quantMetadataBitsPerParam < 0
  ) {
    errors.push("Quantization metadata bits per parameter must be a finite number greater than or equal to 0.");
  }
  if (!Number.isInteger(inputs.adapterParams) || inputs.adapterParams < 0) {
    errors.push("Adapter parameter count must be a non-negative integer.");
  }
  if (!ADAPTER_DTYPES.includes(inputs.adapterDtype)) {
    errors.push(`Adapter dtype must be one of: ${ADAPTER_DTYPES.join(", ")}.`);
  }
  if (!OPTIMIZER_ASSUMPTIONS.includes(inputs.optimizerAssumption)) {
    errors.push(`Optimizer assumption must be one of: ${OPTIMIZER_ASSUMPTIONS.join(", ")}.`);
  }
  if (typeof inputs.includeGradients !== "boolean") {
    errors.push("Include gradients must be true or false.");
  }
  if (!GRADIENT_DTYPES.includes(inputs.gradientDtype)) {
    errors.push(`Gradient dtype must be one of: ${GRADIENT_DTYPES.join(", ")}.`);
  }
  if (!Number.isInteger(inputs.microBatchSize) || inputs.microBatchSize < 1) {
    errors.push("Micro-batch size must be an integer of at least 1.");
  }
  if (!Number.isInteger(inputs.seqLength) || inputs.seqLength < 1) {
    errors.push("Sequence length must be an integer of at least 1.");
  }
  if (!Number.isInteger(inputs.hiddenSize) || inputs.hiddenSize < 64) {
    errors.push("Hidden size must be an integer of at least 64.");
  }
  if (!Number.isInteger(inputs.numLayers) || inputs.numLayers < 1) {
    errors.push("Number of layers must be an integer of at least 1.");
  }
  const activationBytesPerElement = inputs.activationBytesPerElement === undefined
    ? 2
    : inputs.activationBytesPerElement;
  if (!isFiniteNumber(activationBytesPerElement) || activationBytesPerElement < 0) {
    errors.push("Activation bytes per element must be a finite number greater than or equal to 0.");
  }
  if (!isFiniteNumber(inputs.availableVramGiB) || inputs.availableVramGiB <= 0) {
    errors.push("Available VRAM must be a finite number greater than 0 GiB.");
  }
  if (!isFiniteNumber(inputs.safetyReserveGiB) || inputs.safetyReserveGiB < 0) {
    errors.push("Safety reserve must be a finite number greater than or equal to 0 GiB.");
  }

  return { valid: errors.length === 0, errors };
}

function memoryQuantity(bytes) {
  return {
    bytes,
    mib: bytes / BYTES_PER_MIB,
    gib: bytes / BYTES_PER_GIB,
  };
}

export function calculateMemoryEstimate(inputs) {
  const validation = validateMemoryInputs(inputs);
  if (!validation.valid) {
    throw new RangeError(`Cannot estimate invalid memory inputs: ${validation.errors.join(" ")}`);
  }

  const params = inputs.paramsBillions * 1e9;
  const baseWeightsBytes = params * BASE_WEIGHT_BYTES_PER_PARAM[inputs.weightFormat];
  const quantMetadataBytes = params * (inputs.quantMetadataBitsPerParam / 8);
  const adapterWeightsBytes = inputs.adapterParams * DTYPE_BYTES_PER_ELEMENT[inputs.adapterDtype];
  const adapterGradientsBytes = inputs.includeGradients
    ? inputs.adapterParams * DTYPE_BYTES_PER_ELEMENT[inputs.gradientDtype]
    : 0;
  const optimizerStatesBytes = inputs.adapterParams
    * OPTIMIZER_BYTES_PER_PARAM[inputs.optimizerAssumption];
  const activationsAndTempBytes = inputs.microBatchSize
    * inputs.seqLength
    * inputs.hiddenSize
    * inputs.numLayers
    * (inputs.activationBytesPerElement === undefined ? 2 : inputs.activationBytesPerElement);
  const safetyReserveBytes = inputs.safetyReserveGiB * BYTES_PER_GIB;

  const componentBytes = {
    baseWeights: baseWeightsBytes,
    quantMetadata: quantMetadataBytes,
    adapterWeights: adapterWeightsBytes,
    adapterGradients: adapterGradientsBytes,
    optimizerStates: optimizerStatesBytes,
    activationsAndTemp: activationsAndTempBytes,
    safetyReserve: safetyReserveBytes,
  };
  const totalPlanningRequirementBytes = REQUIRED_COMPONENT_KEYS.reduce(
    (total, key) => total + componentBytes[key],
    0,
  );
  const components = Object.fromEntries(
    REQUIRED_COMPONENT_KEYS.map((key) => [key, memoryQuantity(componentBytes[key])]),
  );
  const totalPlanningRequirement = memoryQuantity(totalPlanningRequirementBytes);
  const availableVram = memoryQuantity(inputs.availableVramGiB * BYTES_PER_GIB);
  const vramBalanceGiB = inputs.availableVramGiB - totalPlanningRequirement.gib;
  const vramBalance = memoryQuantity(vramBalanceGiB * BYTES_PER_GIB);

  const numericResults = [
    ...Object.values(components).flatMap((quantity) => [quantity.bytes, quantity.mib, quantity.gib]),
    ...[totalPlanningRequirement, availableVram, vramBalance]
      .flatMap((quantity) => [quantity.bytes, quantity.mib, quantity.gib]),
    vramBalanceGiB,
  ];
  if (!numericResults.every(Number.isFinite)) {
    throw new RangeError("Memory estimate exceeds the supported numeric range.");
  }

  let status;
  if (vramBalanceGiB >= 1) {
    status = "LIKELY_FITS";
  } else if (vramBalanceGiB >= 0) {
    status = "TIGHT_FIT";
  } else {
    status = "ESTIMATED_SHORTFALL";
  }

  const formulas = [
    `Base weights = ${params} parameters × ${BASE_WEIGHT_BYTES_PER_PARAM[inputs.weightFormat]} bytes/parameter (${inputs.weightFormat}).`,
    `Quantization metadata = ${params} parameters × (${inputs.quantMetadataBitsPerParam} bits/parameter ÷ 8).`,
    `Adapter weights = ${inputs.adapterParams} adapter parameters × ${DTYPE_BYTES_PER_ELEMENT[inputs.adapterDtype]} bytes/parameter (${inputs.adapterDtype}).`,
    `Adapter gradients = ${inputs.includeGradients ? `${inputs.adapterParams} × ${DTYPE_BYTES_PER_ELEMENT[inputs.gradientDtype]} bytes/parameter (${inputs.gradientDtype})` : "0 because gradients are excluded"}.`,
    `Optimizer states = ${inputs.adapterParams} adapter parameters × ${OPTIMIZER_BYTES_PER_PARAM[inputs.optimizerAssumption]} bytes/parameter (${inputs.optimizerAssumption}).`,
    `Activations and temporary tensors = micro-batch × sequence length × hidden size × layers × activation bytes/element.`,
    `Safety reserve = ${inputs.safetyReserveGiB} GiB × ${BYTES_PER_GIB} bytes/GiB.`,
    "Total planning requirement = base weights + quantization metadata + adapter weights + adapter gradients + optimizer states + activations/temporary tensors + safety reserve.",
    `VRAM balance = ${inputs.availableVramGiB} GiB available − ${totalPlanningRequirement.gib} GiB total planning requirement.`,
  ];
  const assumptions = [
    "Model parameter count uses decimal billions (1 billion parameters = 1,000,000,000); memory conversions use binary units (1 MiB = 1,048,576 bytes; 1 GiB = 1,073,741,824 bytes).",
    "Weight and optimizer bytes-per-parameter values are simplified planning assumptions for the selected formats.",
    "Activation bytes per element defaults to 2 for checkpointed activations and is user-adjustable; activation and temporary storage is approximated by microBatchSize × seqLength × hiddenSize × numLayers × activationBytesPerElement.",
    "Adapter parameter count is supplied by the user; this auditor does not derive or inspect a model architecture.",
  ];
  const warnings = [
    "Planning Estimate Only — this is not measured VRAM, not a guarantee that a model will fit, and not a substitute for profiling a real training run. Actual usage depends on CUDA allocator fragmentation, kernels, KV cache, and framework overhead.",
  ];

  return {
    scope: "Planning Estimate Only",
    components,
    totals: {
      totalPlanningRequirement,
      availableVram,
      vramBalance,
      vramBalanceGiB,
    },
    status,
    formulas,
    assumptions,
    warnings,
  };
}

const DEFAULT_INPUTS = {
  paramsBillions: 8,
  weightFormat: "nf4",
  quantMetadataBitsPerParam: 0.127,
  adapterParams: 16_777_216,
  adapterDtype: "bf16",
  optimizerAssumption: "adamw_fp32",
  includeGradients: true,
  gradientDtype: "bf16",
  microBatchSize: 2,
  seqLength: 2048,
  hiddenSize: 4096,
  numLayers: 32,
  activationBytesPerElement: 2,
  availableVramGiB: 24,
  safetyReserveGiB: 1.5,
};

const FIELD_DEFINITIONS = [
  ["paramsBillions", "Model parameters (billions)", "number", 0.001, "any"],
  ["weightFormat", "Base weight format", "select", null, null],
  ["quantMetadataBitsPerParam", "Quantization metadata (bits/parameter)", "number", 0, "any"],
  ["adapterParams", "Adapter parameters", "number", 0, 1],
  ["adapterDtype", "Adapter dtype", "select", null, null],
  ["optimizerAssumption", "Optimizer state assumption", "select", null, null],
  ["includeGradients", "Include adapter gradients", "checkbox", null, null],
  ["gradientDtype", "Gradient dtype", "select", null, null],
  ["microBatchSize", "Micro-batch size", "number", 1, 1],
  ["seqLength", "Sequence length", "number", 1, 1],
  ["hiddenSize", "Hidden size", "number", 64, 1],
  ["numLayers", "Number of layers", "number", 1, 1],
  ["activationBytesPerElement", "Activation bytes per element (checkpointed default: 2)", "number", 0, "any"],
  ["availableVramGiB", "Available VRAM (GiB)", "number", 0.001, "any"],
  ["safetyReserveGiB", "Safety reserve (GiB)", "number", 0, "any"],
];

const SELECT_OPTIONS = {
  weightFormat: [
    ["nf4", "NF4 (0.5 B/parameter)"],
    ["int8", "INT8 (1 B/parameter)"],
    ["fp16_bf16", "FP16 / BF16 (2 B/parameter)"],
    ["fp32", "FP32 (4 B/parameter)"],
  ],
  adapterDtype: [["fp32", "FP32"], ["bf16", "BF16"], ["fp16", "FP16"]],
  optimizerAssumption: [
    ["adamw_fp32", "AdamW (FP32 states, 8 B/parameter)"],
    ["adamw_8bit", "AdamW 8-bit (2 B/parameter)"],
    ["sgd_momentum", "SGD with momentum (4 B/parameter)"],
    ["none", "None (0 B/parameter)"],
  ],
  gradientDtype: [["fp32", "FP32"], ["bf16", "BF16"], ["fp16", "FP16"]],
};

const LINE_ITEMS = [
  ["baseWeights", "Base weights"],
  ["quantMetadata", "Quantization metadata"],
  ["adapterWeights", "Adapter weights"],
  ["adapterGradients", "Adapter gradients"],
  ["optimizerStates", "Optimizer states"],
  ["activationsAndTemp", "Activations & temporary tensors"],
  ["safetyReserve", "Safety reserve"],
  ["totalPlanningRequirement", "Total planning requirement"],
  ["vramBalance", "VRAM balance (remaining / shortfall)"],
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

function formatFixed(value, places = 3) {
  return Number.isFinite(value) ? value.toFixed(places) : "—";
}

function formatBytes(value) {
  return Number.isFinite(value) ? new Intl.NumberFormat().format(value) : "—";
}

function makeField(definition, prefix, currentValue) {
  const [key, label, type, min, step] = definition;
  const wrapper = createElement("label", "memory-field");
  const caption = createElement("span", "memory-field-label", label);
  let input;

  if (type === "select") {
    input = createElement("select", "memory-select");
    for (const [value, optionLabel] of SELECT_OPTIONS[key]) {
      const option = createElement("option", "", optionLabel);
      option.value = value;
      input.append(option);
    }
    input.value = currentValue;
  } else {
    input = createElement("input", "memory-input");
    input.type = type;
    if (type === "checkbox") {
      input.checked = currentValue;
    } else {
      input.value = String(currentValue);
      input.min = String(min);
      input.step = String(step);
      input.required = true;
    }
  }

  input.id = `${prefix}-${key}`;
  input.dataset.memoryField = key;
  wrapper.append(caption, input);
  return { wrapper, input };
}

function readValue(input, key) {
  if (input.type === "checkbox") {
    return input.checked;
  }
  if (input.type === "number") {
    return Number(input.value);
  }
  return input.value;
}

function appendListItems(list, items) {
  list.replaceChildren();
  for (const item of items) {
    list.append(createElement("li", "", item));
  }
}

export function initMemoryPanel(container) {
  container.replaceChildren();
  container.className = "memory-workspace";
  container.dataset.moduleReady = "true";
  const bridge = globalThis.qloraEvaluationWorkbench;

  const scopeNotice = createElement("aside", "memory-scope-notice");
  scopeNotice.setAttribute("role", "note");
  scopeNotice.append(
    createElement("strong", "", "Planning Estimate Only"),
    createElement(
      "p",
      "",
      "These outputs are not measured VRAM, are not a guarantee that a model will fit, and are not a substitute for profiling a real training run. Actual usage depends on CUDA allocator fragmentation, kernels, KV cache, and framework overhead.",
    ),
  );

  const form = createElement("form", "memory-form");
  form.noValidate = true;
  form.addEventListener("submit", (event) => event.preventDefault());
  const fieldGrid = createElement("div", "memory-field-grid");
  const inputs = { ...DEFAULT_INPUTS };
  const controls = new Map();
  const weightFormatField = makeField(
    FIELD_DEFINITIONS.find(([key]) => key === "weightFormat"),
    "memory",
    inputs.weightFormat,
  );
  for (const definition of FIELD_DEFINITIONS) {
    const [key] = definition;
    const field = key === "weightFormat"
      ? weightFormatField
      : makeField(definition, "memory", inputs[key]);
    controls.set(key, field.input);
    fieldGrid.append(field.wrapper);
  }
  form.append(fieldGrid);

  const errors = createElement("div", "memory-validation");
  errors.setAttribute("role", "alert");
  errors.setAttribute("aria-live", "polite");
  errors.hidden = true;
  const results = createElement("section", "memory-results");
  results.setAttribute("aria-labelledby", "memory-results-heading");
  const resultHeading = createElement("div", "memory-results-heading");
  const headingCopy = createElement("div");
  const heading = createElement("h3", "", "Memory breakdown");
  heading.id = "memory-results-heading";
  headingCopy.append(heading, createElement(
    "p",
    "",
    "All values are planning estimates using binary MiB and GiB units.",
  ));
  const statusBadge = createElement("span", "memory-status-badge", "Planning Estimate Only");
  statusBadge.setAttribute("aria-live", "polite");
  resultHeading.append(headingCopy, statusBadge);

  const tableWrap = createElement("div", "memory-table-wrap");
  const table = createElement("table", "memory-breakdown-table");
  const tableCaption = createElement(
    "caption",
    "visually-hidden",
    "Planning estimate breakdown in binary MiB and GiB. Not measured VRAM.",
  );
  const tableHead = createElement("thead");
  const headerRow = createElement("tr");
  for (const label of ["Component", "Bytes", "MiB (binary)", "GiB (binary)"]) {
    headerRow.append(createElement("th", "", label));
  }
  tableHead.append(headerRow);
  const tableBody = createElement("tbody");
  const rowElements = new Map();
  for (const [key, label] of LINE_ITEMS) {
    const row = createElement("tr", key === "totalPlanningRequirement" ? "memory-total-row" : "");
    row.dataset.memoryRow = key;
    row.append(createElement("th", "", label));
    for (const unit of ["bytes", "mib", "gib"]) {
      const cell = createElement("td", "memory-number", "—");
      cell.dataset.memoryUnit = unit;
      row.append(cell);
    }
    rowElements.set(key, row);
    tableBody.append(row);
  }
  table.append(tableCaption, tableHead, tableBody);
  tableWrap.append(table);

  const barSection = createElement("section", "memory-visual-section");
  barSection.append(createElement("h4", "", "Planning requirement composition"));
  const barDescription = createElement(
    "p",
    "memory-bar-description",
    "Segments show each component's share of the total planning requirement; this is not a measured usage chart.",
  );
  const bar = createElement("div", "memory-stacked-bar");
  bar.setAttribute("role", "img");
  bar.setAttribute("aria-label", "Estimated memory component proportions");
  const barLegend = createElement("ul", "memory-bar-legend");
  const barItems = [
    ["baseWeights", "Base weights"],
    ["quantMetadata", "Quantization metadata"],
    ["adapterWeights", "Adapter weights"],
    ["adapterGradients", "Adapter gradients"],
    ["optimizerStates", "Optimizer states"],
    ["activationsAndTemp", "Activations & temporary tensors"],
    ["safetyReserve", "Safety reserve"],
  ];
  const barSegments = new Map();
  for (const [key, label] of barItems) {
    const segment = createElement("span", `memory-bar-segment memory-segment-${key}`);
    segment.dataset.memorySegment = key;
    segment.title = label;
    segment.setAttribute("aria-hidden", "true");
    barSegments.set(key, segment);
    bar.append(segment);
    const legendItem = createElement("li", "memory-legend-item");
    legendItem.append(
      createElement("span", `memory-legend-swatch memory-segment-${key}`, ""),
      createElement("span", "", label),
    );
    barLegend.append(legendItem);
  }
  barSection.append(barDescription, bar, barLegend);

  const details = createElement("details", "memory-methodology");
  const detailsSummary = createElement("summary", "", "Formulas, assumptions & warnings");
  const formulasHeading = createElement("h4", "", "Formulas");
  const formulasList = createElement("ul", "memory-method-list");
  const assumptionsHeading = createElement("h4", "", "Assumptions");
  const assumptionsList = createElement("ul", "memory-method-list");
  const warningsHeading = createElement("h4", "", "Warnings");
  const warningsList = createElement("ul", "memory-method-list memory-warning-list");
  details.append(
    detailsSummary,
    formulasHeading,
    formulasList,
    assumptionsHeading,
    assumptionsList,
    warningsHeading,
    warningsList,
  );
  results.append(resultHeading, tableWrap, barSection, details);
  container.append(scopeNotice, form, errors, results);

  function currentInputs() {
    const values = {};
    for (const [key, input] of controls) {
      values[key] = readValue(input, key);
    }
    return values;
  }

  function clearEstimate() {
    for (const row of rowElements.values()) {
      for (const cell of row.querySelectorAll("[data-memory-unit]")) {
        cell.textContent = "—";
      }
    }
    for (const segment of barSegments.values()) {
      segment.style.width = "0%";
    }
    statusBadge.textContent = "Planning Estimate Only";
    statusBadge.className = "memory-status-badge";
    statusBadge.setAttribute("aria-label", "Planning Estimate Only; waiting for valid inputs");
    appendListItems(formulasList, []);
    appendListItems(assumptionsList, []);
    appendListItems(warningsList, []);
  }

  function renderEstimate(estimate) {
    const valuesByRow = {
      ...estimate.components,
      totalPlanningRequirement: estimate.totals.totalPlanningRequirement,
      vramBalance: estimate.totals.vramBalance,
    };
    for (const [key, quantity] of Object.entries(valuesByRow)) {
      const row = rowElements.get(key);
      row.querySelector('[data-memory-unit="bytes"]').textContent = formatBytes(quantity.bytes);
      row.querySelector('[data-memory-unit="mib"]').textContent = formatFixed(quantity.mib, 2);
      row.querySelector('[data-memory-unit="gib"]').textContent = formatFixed(quantity.gib, 4);
    }

    const totalBytes = estimate.totals.totalPlanningRequirement.bytes;
    for (const [key, segment] of barSegments) {
      const bytes = estimate.components[key].bytes;
      const percent = totalBytes === 0 ? 0 : Math.min(100, (bytes / totalBytes) * 100);
      segment.style.width = `${percent.toFixed(4)}%`;
    }

    statusBadge.textContent = `${estimate.status.replaceAll("_", " ")} · Planning Estimate Only`;
    statusBadge.className = `memory-status-badge memory-status-${estimate.status.toLowerCase()}`;
    statusBadge.setAttribute(
      "aria-label",
      `${estimate.status.replaceAll("_", " ")}; Planning Estimate Only`,
    );
    appendListItems(formulasList, estimate.formulas);
    appendListItems(assumptionsList, estimate.assumptions);
    appendListItems(warningsList, estimate.warnings);
  }

  function refresh() {
    const current = currentInputs();
    const validation = validateMemoryInputs(current);
    if (!validation.valid) {
      errors.hidden = false;
      errors.replaceChildren(createElement("strong", "", "Correct these inputs to update the planning estimate."));
      const list = createElement("ul", "memory-error-list");
      appendListItems(list, validation.errors);
      errors.append(list);
      clearEstimate();
      bridge?.setState("memorySummary", {
        valid: false,
        inputs: current,
        status: null,
        errors: [...validation.errors],
      });
      return;
    }

    errors.hidden = true;
    errors.replaceChildren();
    try {
      const estimate = calculateMemoryEstimate(current);
      renderEstimate(estimate);
      bridge?.setState("memorySummary", {
        valid: true,
        inputs: current,
        status: estimate.status,
        totals: estimate.totals,
      });
    } catch (error) {
      errors.hidden = false;
      errors.textContent = `Unable to calculate a planning estimate: ${
        error instanceof Error ? error.message : String(error)
      }`;
      clearEstimate();
      bridge?.setState("memorySummary", {
        valid: false,
        inputs: current,
        status: null,
        errors: [error instanceof Error ? error.message : String(error)],
      });
    }
  }

  function applyQloraPrefill(prefill) {
    if (prefill === null || typeof prefill !== "object") {
      return;
    }
    const transferableFields = [
      "paramsBillions",
      "hiddenSize",
      "numLayers",
      "adapterParams",
      "quantMetadataBitsPerParam",
    ];
    let changed = false;
    for (const key of transferableFields) {
      const value = prefill[key];
      const input = controls.get(key);
      if (
        input
        && typeof value === "number"
        && Number.isFinite(value)
        && (key === "quantMetadataBitsPerParam" ? value >= 0 : value > 0)
      ) {
        input.value = String(value);
        changed = true;
      }
    }
    if (changed) {
      refresh();
    }
  }

  for (const [key, input] of controls) {
    input.addEventListener("input", refresh);
    input.addEventListener("change", () => {
      if (key === "weightFormat") {
        controls.get("quantMetadataBitsPerParam").value =
          String(WEIGHT_METADATA_SUGGESTIONS[input.value]);
      }
      refresh();
    });
  }

  bridge?.subscribe("memoryPrefill", applyQloraPrefill);
  refresh();
}
