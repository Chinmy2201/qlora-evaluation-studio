import assert from "node:assert/strict";
import test from "node:test";
import {
  buildQloraConfigExport,
  calculateLoraParameterEstimate,
  MODEL_PRESETS,
  validateQloraConfig,
} from "../static/js/qlora.js";

function validConfig(overrides = {}) {
  return {
    baseModelId: "example/base-model-7b",
    paramsBillions: 7,
    hiddenSize: 4096,
    numLayers: 32,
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
    ...overrides,
  };
}

test("model presets provide educational sizes and a custom option", () => {
  assert.deepEqual(
    MODEL_PRESETS.filter((preset) => preset.id !== "custom").map((preset) => preset.paramsBillions),
    [1.1, 7, 8, 13],
  );
  assert.ok(MODEL_PRESETS.every((preset) =>
    preset.id === "custom"
      || (preset.hiddenSize >= 64 && Number.isInteger(preset.numLayers))));
  assert.ok(MODEL_PRESETS.some((preset) => preset.id === "custom"));
});

test("parameter estimator applies square projection formula and reports assumptions", () => {
  const estimate = calculateLoraParameterEstimate(validConfig());

  assert.equal(estimate.paramsPerLayerPerModule, 2 * 16 * 4096);
  assert.equal(estimate.totalAdapterParams, 16_777_216);
  assert.equal(estimate.trainablePercent, (16_777_216 / (7 * 1e9)) * 100);
  assert.equal(estimate.loraScaling, 2);
  assert.equal(estimate.effectiveBatchSize, 4);
  assert.match(estimate.assumptions[0], /in_features = out_features = hidden_size/);
  assert.match(estimate.assumptions[1], /biases and non-selected modules are excluded/i);
});

test("validation rejects invalid fields and accepts documented omitted defaults", () => {
  const invalid = validateQloraConfig(validConfig({
    baseModelId: " ",
    loraRank: 0,
    targetModules: [],
    loraDropout: 1,
    learningRate: -0.001,
  }));

  assert.equal(invalid.valid, false);
  assert.ok(invalid.errors.some((error) => /base model identifier/i.test(error)));
  assert.ok(invalid.errors.some((error) => /rank/i.test(error)));
  assert.ok(invalid.errors.some((error) => /target module/i.test(error)));
  assert.ok(invalid.errors.some((error) => /dropout/i.test(error)));
  assert.ok(invalid.errors.some((error) => /learning rate/i.test(error)));

  const { quantType, doubleQuant, computeDtype, ...withoutOptionalDefaults } = validConfig();
  assert.deepEqual(validateQloraConfig(withoutOptionalDefaults), { valid: true, errors: [] });
  assert.equal(validateQloraConfig(validConfig({ quantType: null })).valid, false);
  assert.equal(validateQloraConfig(validConfig({ doubleQuant: "true" })).valid, false);
  assert.equal(validateQloraConfig(validConfig({ computeDtype: "fp32" })).valid, false);
  assert.equal(validateQloraConfig(validConfig({ hiddenSize: 63 })).valid, false);
  assert.equal(validateQloraConfig(validConfig({ numLayers: 1.5 })).valid, false);
  assert.equal(validateQloraConfig(validConfig({ targetModules: ["unknown_proj"] })).valid, false);
  assert.equal(validateQloraConfig(null).valid, false);
});

test("configuration export is JSON-serializable and explicitly honest about scope", () => {
  const config = validConfig();
  const estimate = calculateLoraParameterEstimate(config);
  const exported = buildQloraConfigExport(config, estimate);
  const parsed = JSON.parse(JSON.stringify(exported));

  assert.equal(parsed.metadata.mode, "configuration_and_estimate_only");
  assert.equal(parsed.metadata.simulated_training, false);
  assert.match(parsed.metadata.scope, /configuration builder and educational parameter estimator only/i);
  assert.match(parsed.metadata.limitations.join(" "), /does not download pretrained weights/i);
  assert.match(parsed.metadata.limitations.join(" "), /does not.*run SFT.*create LoRA weights.*generate model responses/i);
  assert.equal(parsed.training.status, "Future GPU-Backend Functionality");
  assert.equal(parsed.model.baseModelId, config.baseModelId);
  assert.equal(parsed.quantization.quantType, "nf4");
  assert.deepEqual(parsed.lora.targetModules, config.targetModules);
  assert.equal(parsed.parameterEstimate.totalAdapterParams, 16_777_216);
  assert.throws(() => buildQloraConfigExport(validConfig({ loraRank: 0 }), estimate), RangeError);
});
