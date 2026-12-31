const TARGET_MODULE_OPTIONS = [
  "q_proj",
  "k_proj",
  "v_proj",
  "o_proj",
  "gate_proj",
  "up_proj",
  "down_proj",
];
const QUANT_TYPES = ["nf4", "fp4", "int8", "none"];
const COMPUTE_DTYPES = ["bf16", "fp16"];
const EDUCATIONAL_LIMITATIONS = [
  "This is a configuration builder and educational parameter estimator only.",
  "It does not download pretrained weights, run SFT, create LoRA weights, or generate model responses.",
  "Real training is Future GPU-Backend Functionality.",
];

export const MODEL_PRESETS = [
  {
    id: "1.1b",
    label: "Educational 1.1B",
    paramsBillions: 1.1,
    hiddenSize: 2048,
    numLayers: 22,
  },
  {
    id: "7b",
    label: "Educational 7B",
    paramsBillions: 7,
    hiddenSize: 4096,
    numLayers: 32,
  },
  {
    id: "8b",
    label: "Educational 8B",
    paramsBillions: 8,
    hiddenSize: 4096,
    numLayers: 32,
  },
  {
    id: "13b",
    label: "Educational 13B",
    paramsBillions: 13,
    hiddenSize: 5120,
    numLayers: 40,
  },
  {
    id: "custom",
    label: "Custom",
    paramsBillions: null,
    hiddenSize: null,
    numLayers: null,
  },
];

function isFiniteNumber(value) {
  return typeof value === "number" && Number.isFinite(value);
}

export function validateQloraConfig(config) {
  const errors = [];
  if (config === null || typeof config !== "object" || Array.isArray(config)) {
    return { valid: false, errors: ["Configuration must be an object."] };
  }

  if (typeof config.baseModelId !== "string" || config.baseModelId.trim() === "") {
    errors.push("Base model identifier is required.");
  }
  if (!isFiniteNumber(config.paramsBillions) || config.paramsBillions <= 0) {
    errors.push("Model parameter count must be a finite number greater than 0 (billions).");
  }
  if (!Number.isInteger(config.hiddenSize) || config.hiddenSize < 64) {
    errors.push("Hidden size must be an integer of at least 64.");
  }
  if (!Number.isInteger(config.numLayers) || config.numLayers < 1) {
    errors.push("Layer count must be an integer of at least 1.");
  }

  const quantType = config.quantType === undefined ? "nf4" : config.quantType;
  if (!QUANT_TYPES.includes(quantType)) {
    errors.push(`Quantization type must be one of: ${QUANT_TYPES.join(", ")}.`);
  }
  const doubleQuant = config.doubleQuant === undefined ? true : config.doubleQuant;
  if (typeof doubleQuant !== "boolean") {
    errors.push("Double quantization must be true or false.");
  }
  const computeDtype = config.computeDtype === undefined ? "bf16" : config.computeDtype;
  if (!COMPUTE_DTYPES.includes(computeDtype)) {
    errors.push(`Compute dtype must be one of: ${COMPUTE_DTYPES.join(", ")}.`);
  }

  if (!Number.isInteger(config.loraRank) || config.loraRank < 1) {
    errors.push("LoRA rank must be an integer of at least 1.");
  }
  if (!isFiniteNumber(config.loraAlpha) || config.loraAlpha <= 0) {
    errors.push("LoRA alpha must be a finite number greater than 0.");
  }
  if (
    !isFiniteNumber(config.loraDropout)
    || config.loraDropout < 0
    || config.loraDropout >= 1
  ) {
    errors.push("LoRA dropout must be a number greater than or equal to 0 and less than 1.");
  }
  if (!Array.isArray(config.targetModules) || config.targetModules.length === 0) {
    errors.push("Select at least one target module.");
  } else {
    const invalidModules = config.targetModules.filter(
      (module) => !TARGET_MODULE_OPTIONS.includes(module),
    );
    if (invalidModules.length > 0) {
      errors.push(`Target modules must be selected from: ${TARGET_MODULE_OPTIONS.join(", ")}.`);
    }
    if (new Set(config.targetModules).size !== config.targetModules.length) {
      errors.push("Target modules must not contain duplicates.");
    }
  }

  if (!isFiniteNumber(config.learningRate) || config.learningRate <= 0) {
    errors.push("Learning rate must be a finite number greater than 0.");
  }
  if (!Number.isInteger(config.epochs) || config.epochs < 1) {
    errors.push("Epochs must be an integer of at least 1.");
  }
  if (!Number.isInteger(config.microBatchSize) || config.microBatchSize < 1) {
    errors.push("Micro-batch size must be an integer of at least 1.");
  }
  if (!Number.isInteger(config.gradientAccumulation) || config.gradientAccumulation < 1) {
    errors.push("Gradient accumulation must be an integer of at least 1.");
  }
  if (!Number.isInteger(config.maxSeqLength) || config.maxSeqLength < 64) {
    errors.push("Maximum sequence length must be an integer of at least 64.");
  }

  return { valid: errors.length === 0, errors };
}

export function calculateLoraParameterEstimate(config) {
  const validation = validateQloraConfig(config);
  if (!validation.valid) {
    throw new RangeError(`Cannot estimate an invalid configuration: ${validation.errors.join(" ")}`);
  }

  const paramsPerLayerPerModule = 2 * config.loraRank * config.hiddenSize;
  const totalAdapterParams = config.targetModules.length
    * config.numLayers
    * paramsPerLayerPerModule;

  return {
    paramsPerLayerPerModule,
    totalAdapterParams,
    trainablePercent: (totalAdapterParams / (config.paramsBillions * 1e9)) * 100,
    loraScaling: config.loraAlpha / config.loraRank,
    effectiveBatchSize: config.microBatchSize * config.gradientAccumulation,
    assumptions: [
      "Each selected projection is assumed to be square: in_features = out_features = hidden_size.",
      "Biases and non-selected modules are excluded from this adapter parameter estimate.",
    ],
  };
}

export function buildQloraConfigExport(config, estimate) {
  const validation = validateQloraConfig(config);
  if (!validation.valid) {
    throw new RangeError(`Cannot export an invalid configuration: ${validation.errors.join(" ")}`);
  }

  const parameterEstimate = estimate ?? calculateLoraParameterEstimate(config);
  return {
    metadata: {
      mode: "configuration_and_estimate_only",
      simulated_training: false,
      scope: EDUCATIONAL_LIMITATIONS[0],
      limitations: [...EDUCATIONAL_LIMITATIONS],
    },
    model: {
      baseModelId: config.baseModelId.trim(),
      paramsBillions: config.paramsBillions,
      hiddenSize: config.hiddenSize,
      numLayers: config.numLayers,
    },
    quantization: {
      quantType: config.quantType === undefined ? "nf4" : config.quantType,
      doubleQuant: config.doubleQuant === undefined ? true : config.doubleQuant,
      computeDtype: config.computeDtype === undefined ? "bf16" : config.computeDtype,
    },
    lora: {
      rank: config.loraRank,
      alpha: config.loraAlpha,
      dropout: config.loraDropout,
      targetModules: [...config.targetModules],
    },
    training: {
      learningRate: config.learningRate,
      epochs: config.epochs,
      microBatchSize: config.microBatchSize,
      gradientAccumulation: config.gradientAccumulation,
      effectiveBatchSize: parameterEstimate.effectiveBatchSize,
      maxSeqLength: config.maxSeqLength,
      status: "Future GPU-Backend Functionality",
    },
    parameterEstimate: {
      ...parameterEstimate,
      assumptions: [...parameterEstimate.assumptions],
    },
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

function createNumberInput({ id, label, value, min, step, helpText }) {
  const wrapper = createElement("label", "qlora-field");
  const labelText = createElement("span", "qlora-field-label", label);
  const input = createElement("input", "qlora-input");
  input.id = id;
  input.type = "number";
  input.value = String(value);
  input.min = String(min);
  input.step = String(step);
  input.required = true;
  wrapper.append(labelText, input);
  if (helpText) {
    const help = createElement("small", "qlora-field-help", helpText);
    help.id = `${id}-help`;
    input.setAttribute("aria-describedby", help.id);
    wrapper.append(help);
  }
  return { wrapper, input };
}

function createSelect({ id, label, options, value }) {
  const wrapper = createElement("label", "qlora-field");
  const labelText = createElement("span", "qlora-field-label", label);
  const select = createElement("select", "qlora-select");
  select.id = id;
  for (const optionValue of options) {
    const option = createElement("option", "", optionValue.label);
    option.value = optionValue.value;
    select.append(option);
  }
  select.value = value;
  wrapper.append(labelText, select);
  return { wrapper, input: select };
}

function createSectionHeading(title, detail) {
  const wrapper = createElement("div", "qlora-section-heading");
  wrapper.append(createElement("h3", "", title), createElement("p", "", detail));
  return wrapper;
}

function defaultConfig() {
  const preset = MODEL_PRESETS.find((item) => item.id === "7b");
  return {
    preset: preset.id,
    baseModelId: "example/base-model-7b",
    paramsBillions: preset.paramsBillions,
    hiddenSize: preset.hiddenSize,
    numLayers: preset.numLayers,
    quantType: "nf4",
    doubleQuant: true,
    computeDtype: "bf16",
    loraRank: 16,
    loraAlpha: 32,
    loraDropout: 0.05,
    targetModules: ["q_proj", "k_proj", "v_proj", "o_proj"],
    learningRate: 0.0002,
    epochs: 3,
    microBatchSize: 1,
    gradientAccumulation: 4,
    maxSeqLength: 2048,
  };
}

function formatInteger(value) {
  return Number.isFinite(value) ? new Intl.NumberFormat().format(value) : "—";
}

function formatPercent(value) {
  return Number.isFinite(value) ? `${value.toFixed(4)}%` : "—";
}

export function initQloraPanel(container) {
  container.replaceChildren();
  container.className = "qlora-workspace";
  container.dataset.moduleReady = "true";
  const bridge = globalThis.qloraEvaluationWorkbench;

  const config = defaultConfig();
  const notice = createElement("aside", "qlora-scope-notice");
  notice.setAttribute("role", "note");
  const noticeTitle = createElement(
    "strong",
    "",
    "Configuration builder and educational parameter estimator only.",
  );
  const noticeText = createElement(
    "p",
    "",
    "This module does not download pretrained weights, run SFT, create LoRA weights, or generate model responses.",
  );
  const futureLabel = createElement(
    "span",
    "qlora-future-label",
    "Real training: Future GPU-Backend Functionality",
  );
  notice.append(noticeTitle, noticeText, futureLabel);

  const intro = createElement(
    "p",
    "qlora-intro",
    "Explore configuration choices and a simplified adapter parameter estimate. Values are educational planning inputs, not a guarantee of hardware fit or training behavior.",
  );
  const form = createElement("form", "qlora-form");
  form.noValidate = true;

  const modelSection = createElement("section", "qlora-form-section");
  modelSection.append(createSectionHeading(
    "Base model assumptions",
    "Presets are illustrative shapes, not a model catalogue or downloaded assets.",
  ));
  const modelFields = createElement("div", "qlora-field-grid qlora-model-grid");
  const presetField = createSelect({
    id: "qlora-preset",
    label: "Educational model preset",
    options: MODEL_PRESETS.map((preset) => ({ value: preset.id, label: preset.label })),
    value: config.preset,
  });
  const baseModelField = createElement("label", "qlora-field");
  const baseModelLabel = createElement("span", "qlora-field-label", "Base model identifier");
  const baseModelInput = createElement("input", "qlora-input");
  baseModelInput.id = "qlora-base-model-id";
  baseModelInput.type = "text";
  baseModelInput.value = config.baseModelId;
  baseModelInput.autocomplete = "off";
  baseModelInput.required = true;
  baseModelField.append(baseModelLabel, baseModelInput);

  const paramsField = createNumberInput({
    id: "qlora-params-billions",
    label: "Model parameters (billions)",
    value: config.paramsBillions,
    min: 0.001,
    step: "any",
  });
  const hiddenField = createNumberInput({
    id: "qlora-hidden-size",
    label: "Hidden size",
    value: config.hiddenSize,
    min: 64,
    step: 1,
  });
  const layersField = createNumberInput({
    id: "qlora-num-layers",
    label: "Number of layers",
    value: config.numLayers,
    min: 1,
    step: 1,
  });
  modelFields.append(
    presetField.wrapper,
    baseModelField,
    paramsField.wrapper,
    hiddenField.wrapper,
    layersField.wrapper,
  );
  modelSection.append(modelFields);

  const quantSection = createElement("section", "qlora-form-section");
  quantSection.append(createSectionHeading(
    "Quantization settings",
    "Configuration choices only; this page does not load or quantize model weights.",
  ));
  const quantFields = createElement("div", "qlora-field-grid qlora-quant-grid");
  const quantTypeField = createSelect({
    id: "qlora-quant-type",
    label: "Quantization type",
    options: QUANT_TYPES.map((value) => ({ value, label: value.toUpperCase() })),
    value: config.quantType,
  });
  const dtypeField = createSelect({
    id: "qlora-compute-dtype",
    label: "Compute dtype",
    options: COMPUTE_DTYPES.map((value) => ({ value, label: value.toUpperCase() })),
    value: config.computeDtype,
  });
  const doubleQuantLabel = createElement("label", "qlora-checkbox-field");
  const doubleQuantInput = createElement("input");
  doubleQuantInput.id = "qlora-double-quant";
  doubleQuantInput.type = "checkbox";
  doubleQuantInput.checked = config.doubleQuant;
  doubleQuantLabel.append(doubleQuantInput, createElement("span", "", "Enable double quantization"));
  const quantHelp = createElement(
    "p",
    "qlora-inline-explanation",
    "NF4 is a 4-bit quantization format commonly used in QLoRA examples. Double quantization is an additional configuration option; neither setting runs here.",
  );
  quantFields.append(quantTypeField.wrapper, dtypeField.wrapper, doubleQuantLabel, quantHelp);
  quantSection.append(quantFields);

  const loraSection = createElement("section", "qlora-form-section");
  loraSection.append(createSectionHeading(
    "LoRA adapter settings",
    "The estimator counts selected low-rank projection matrices under a square-layer assumption.",
  ));
  const loraFields = createElement("div", "qlora-field-grid qlora-lora-grid");
  const rankField = createNumberInput({
    id: "qlora-rank",
    label: "LoRA rank (r)",
    value: config.loraRank,
    min: 1,
    step: 1,
    helpText: "Rank controls the size of the low-rank adapter matrices.",
  });
  const alphaField = createNumberInput({
    id: "qlora-alpha",
    label: "LoRA alpha",
    value: config.loraAlpha,
    min: 0.000001,
    step: "any",
    helpText: "Alpha/r is the adapter scaling factor in this configuration.",
  });
  const dropoutField = createNumberInput({
    id: "qlora-dropout",
    label: "LoRA dropout",
    value: config.loraDropout,
    min: 0,
    step: 0.01,
    helpText: "A configured dropout probability in the range [0, 1); no training is run.",
  });
  loraFields.append(rankField.wrapper, alphaField.wrapper, dropoutField.wrapper);
  const targetGroup = createElement("fieldset", "qlora-target-group");
  const targetLegend = createElement("legend", "", "Target modules");
  const targetHelp = createElement(
    "p",
    "qlora-field-help",
    "Select which projection modules to include in the estimate.",
  );
  const targetOptions = createElement("div", "qlora-target-options");
  const targetInputs = [];
  for (const moduleName of TARGET_MODULE_OPTIONS) {
    const label = createElement("label", "qlora-target-option");
    const input = createElement("input");
    input.type = "checkbox";
    input.value = moduleName;
    input.checked = config.targetModules.includes(moduleName);
    input.dataset.targetModule = moduleName;
    label.append(input, createElement("span", "", moduleName));
    targetOptions.append(label);
    targetInputs.push(input);
  }
  targetGroup.append(targetLegend, targetHelp, targetOptions);
  loraSection.append(loraFields, targetGroup);

  const trainingSection = createElement("section", "qlora-form-section");
  trainingSection.append(createSectionHeading(
    "Training configuration",
    "These are editable plan values only and do not initiate SFT or any other training.",
  ));
  const trainingFields = createElement("div", "qlora-field-grid qlora-training-grid");
  const learningRateField = createNumberInput({
    id: "qlora-learning-rate",
    label: "Learning rate",
    value: config.learningRate,
    min: 0.000000001,
    step: "any",
  });
  const epochsField = createNumberInput({
    id: "qlora-epochs",
    label: "Epochs",
    value: config.epochs,
    min: 1,
    step: 1,
  });
  const microBatchField = createNumberInput({
    id: "qlora-micro-batch-size",
    label: "Micro-batch size",
    value: config.microBatchSize,
    min: 1,
    step: 1,
  });
  const accumulationField = createNumberInput({
    id: "qlora-gradient-accumulation",
    label: "Gradient accumulation",
    value: config.gradientAccumulation,
    min: 1,
    step: 1,
  });
  const seqLengthField = createNumberInput({
    id: "qlora-max-seq-length",
    label: "Maximum sequence length",
    value: config.maxSeqLength,
    min: 64,
    step: 1,
  });
  trainingFields.append(
    learningRateField.wrapper,
    epochsField.wrapper,
    microBatchField.wrapper,
    accumulationField.wrapper,
    seqLengthField.wrapper,
  );
  trainingSection.append(trainingFields);

  const validationSection = createElement("div", "qlora-validation");
  validationSection.setAttribute("role", "status");
  validationSection.setAttribute("aria-live", "polite");
  const validationTitle = createElement("strong", "", "Configuration validation");
  const validationList = createElement("ul", "qlora-validation-list");
  validationSection.append(validationTitle, validationList);

  const estimateSection = createElement("section", "qlora-estimate-section");
  estimateSection.append(createSectionHeading(
    "Educational parameter estimate",
    "This simplified estimate is not a full model memory estimate or training result.",
  ));
  const estimateGrid = createElement("div", "qlora-estimate-grid");
  const estimateDefinitions = [
    ["paramsPerLayerPerModule", "Adapter params / layer / module"],
    ["totalAdapterParams", "Estimated adapter parameters"],
    ["trainablePercent", "Estimated trainable parameter share"],
    ["loraScaling", "LoRA scaling (alpha / r)"],
    ["effectiveBatchSize", "Effective batch size"],
  ];
  const estimateValues = new Map();
  for (const [key, label] of estimateDefinitions) {
    const card = createElement("article", "qlora-estimate-card");
    card.append(createElement("span", "qlora-estimate-label", label));
    const value = createElement("strong", "qlora-estimate-value", "—");
    value.dataset.estimateValue = key;
    estimateValues.set(key, value);
    card.append(value);
    estimateGrid.append(card);
  }
  const assumptions = createElement("ul", "qlora-assumptions");
  estimateSection.append(estimateGrid, assumptions);

  const actions = createElement("div", "qlora-actions");
  const downloadButton = createElement("button", "qlora-button qlora-button-primary", "Download Config JSON");
  downloadButton.type = "button";
  const sendButton = createElement("button", "qlora-button", "Send Parameters to Memory Auditor");
  sendButton.type = "button";
  const resetButton = createElement("button", "qlora-button", "Reset Defaults");
  resetButton.type = "button";
  actions.append(downloadButton, sendButton, resetButton);

  const downloadStatus = createElement("p", "qlora-download-status");
  downloadStatus.setAttribute("role", "status");
  downloadStatus.setAttribute("aria-live", "polite");
  const education = createElement("aside", "qlora-education");
  education.append(createElement("h3", "", "How to read these settings"));
  const explanations = [
    ["Rank (r)", "Sets the inner dimension of the two low-rank matrices. Increasing rank increases the estimated adapter parameter count."],
    ["Alpha", "The configuration uses alpha/r as a scaling factor; it is not a quality or performance score."],
    ["Dropout", "A configured probability for regularization in a future training implementation; no dropout is applied in this browser."],
    ["NF4 and double quantization", "Educational configuration labels for quantization settings. Selecting them here does not transform weights."],
    ["Target modules", "The selected projection names determine which square hidden-to-hidden adapters are counted."],
  ];
  const explanationList = createElement("dl", "qlora-explanation-list");
  for (const [termText, descriptionText] of explanations) {
    explanationList.append(
      createElement("dt", "", termText),
      createElement("dd", "", descriptionText),
    );
  }
  education.append(explanationList);

  form.append(modelSection, quantSection, loraSection, trainingSection);
  container.append(notice, intro, form, validationSection, estimateSection, actions, downloadStatus, education);

  const controls = {
    baseModelId: baseModelInput,
    paramsBillions: paramsField.input,
    hiddenSize: hiddenField.input,
    numLayers: layersField.input,
    quantType: quantTypeField.input,
    doubleQuant: doubleQuantInput,
    computeDtype: dtypeField.input,
    loraRank: rankField.input,
    loraAlpha: alphaField.input,
    loraDropout: dropoutField.input,
    learningRate: learningRateField.input,
    epochs: epochsField.input,
    microBatchSize: microBatchField.input,
    gradientAccumulation: accumulationField.input,
    maxSeqLength: seqLengthField.input,
  };

  function readConfiguration() {
    return {
      baseModelId: controls.baseModelId.value,
      paramsBillions: Number(controls.paramsBillions.value),
      hiddenSize: Number(controls.hiddenSize.value),
      numLayers: Number(controls.numLayers.value),
      quantType: controls.quantType.value,
      doubleQuant: controls.doubleQuant.checked,
      computeDtype: controls.computeDtype.value,
      loraRank: Number(controls.loraRank.value),
      loraAlpha: Number(controls.loraAlpha.value),
      loraDropout: Number(controls.loraDropout.value),
      targetModules: targetInputs.filter((input) => input.checked).map((input) => input.value),
      learningRate: Number(controls.learningRate.value),
      epochs: Number(controls.epochs.value),
      microBatchSize: Number(controls.microBatchSize.value),
      gradientAccumulation: Number(controls.gradientAccumulation.value),
      maxSeqLength: Number(controls.maxSeqLength.value),
    };
  }

  function updateEstimate(config, valid) {
    estimateGrid.classList.toggle("is-unavailable", !valid);
    if (!valid) {
      for (const value of estimateValues.values()) {
        value.textContent = "—";
      }
      assumptions.replaceChildren();
      assumptions.append(createElement(
        "li",
        "",
        "Complete a valid configuration to show an estimate.",
      ));
      return null;
    }

    const estimate = calculateLoraParameterEstimate(config);
    estimateValues.get("paramsPerLayerPerModule").textContent =
      formatInteger(estimate.paramsPerLayerPerModule);
    estimateValues.get("totalAdapterParams").textContent =
      formatInteger(estimate.totalAdapterParams);
    estimateValues.get("trainablePercent").textContent =
      formatPercent(estimate.trainablePercent);
    estimateValues.get("loraScaling").textContent = estimate.loraScaling.toFixed(4);
    estimateValues.get("effectiveBatchSize").textContent =
      formatInteger(estimate.effectiveBatchSize);
    assumptions.replaceChildren();
    for (const assumption of estimate.assumptions) {
      assumptions.append(createElement("li", "", assumption));
    }
    return estimate;
  }

  function refreshValidation() {
    const configNow = readConfiguration();
    const validation = validateQloraConfig(configNow);
    validationList.replaceChildren();
    validationSection.classList.toggle("has-errors", !validation.valid);
    if (validation.valid) {
      validationList.append(createElement("li", "", "All configuration fields are valid."));
    } else {
      for (const error of validation.errors) {
        validationList.append(createElement("li", "", error));
      }
    }
    downloadButton.disabled = !validation.valid;
    sendButton.disabled = !validation.valid;
    const estimate = updateEstimate(configNow, validation.valid);
    const safeConfiguration = { ...configNow };
    delete safeConfiguration.baseModelId;
    bridge?.setState("qloraSummary", {
      valid: validation.valid,
      configuration: safeConfiguration,
      estimate,
      errors: [...validation.errors],
    });
    return { config: configNow, validation };
  }

  function updatePresetFromModelShape() {
    const match = MODEL_PRESETS.find((preset) =>
      preset.id !== "custom"
      && preset.paramsBillions === Number(controls.paramsBillions.value)
      && preset.hiddenSize === Number(controls.hiddenSize.value)
      && preset.numLayers === Number(controls.numLayers.value));
    presetField.input.value = match?.id ?? "custom";
  }

  presetField.input.addEventListener("change", () => {
    const preset = MODEL_PRESETS.find((item) => item.id === presetField.input.value);
    if (!preset || preset.id === "custom") {
      return;
    }
    controls.paramsBillions.value = String(preset.paramsBillions);
    controls.hiddenSize.value = String(preset.hiddenSize);
    controls.numLayers.value = String(preset.numLayers);
    refreshValidation();
  });

  for (const [key, input] of Object.entries(controls)) {
    input.addEventListener("input", () => {
      if (["paramsBillions", "hiddenSize", "numLayers"].includes(key)) {
        updatePresetFromModelShape();
      }
      refreshValidation();
    });
    input.addEventListener("change", () => {
      if (["paramsBillions", "hiddenSize", "numLayers"].includes(key)) {
        updatePresetFromModelShape();
      }
      refreshValidation();
    });
  }
  for (const input of targetInputs) {
    input.addEventListener("change", refreshValidation);
  }

  downloadButton.addEventListener("click", () => {
    const { config: currentConfig, validation } = refreshValidation();
    if (!validation.valid) {
      return;
    }
    try {
      const estimate = calculateLoraParameterEstimate(currentConfig);
      const exportData = buildQloraConfigExport(currentConfig, estimate);
      const blob = new Blob([JSON.stringify(exportData, null, 2)], {
        type: "application/json;charset=utf-8",
      });
      const url = URL.createObjectURL(blob);
      const link = createElement("a");
      link.href = url;
      link.download = "qlora-configuration-estimate.json";
      document.body.append(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 0);
      downloadStatus.textContent = "Configuration and estimate JSON downloaded. No training was run.";
    } catch (error) {
      downloadStatus.textContent = `Could not download the configuration JSON: ${error.message}`;
    }
  });

  sendButton.addEventListener("click", () => {
    const { config: currentConfig, validation } = refreshValidation();
    if (!validation.valid) {
      return;
    }
    if (!bridge) {
      downloadStatus.textContent = "The Memory Auditor is unavailable in this workbench.";
      return;
    }

    const estimate = calculateLoraParameterEstimate(currentConfig);
    bridge.setState("memoryPrefill", {
      paramsBillions: currentConfig.paramsBillions,
      hiddenSize: currentConfig.hiddenSize,
      numLayers: currentConfig.numLayers,
      adapterParams: estimate.totalAdapterParams,
      quantMetadataBitsPerParam:
        currentConfig.quantType === "nf4" && currentConfig.doubleQuant ? 0.127 : 0,
    });
    const navigated = bridge.navigateTo("tab-memory", { focus: true });
    downloadStatus.textContent = navigated
      ? "Model and adapter parameters sent to the Memory Auditor. All results remain planning estimates."
      : "Parameters were prepared, but the Memory Auditor view could not be opened.";
  });

  resetButton.addEventListener("click", () => {
    const defaults = defaultConfig();
    presetField.input.value = defaults.preset;
    for (const [key, input] of Object.entries(controls)) {
      if (input.type === "checkbox") {
        input.checked = defaults[key];
      } else if (key in defaults) {
        input.value = String(defaults[key]);
      }
    }
    for (const input of targetInputs) {
      input.checked = defaults.targetModules.includes(input.value);
    }
    downloadStatus.textContent = "";
    refreshValidation();
  });

  refreshValidation();
}
