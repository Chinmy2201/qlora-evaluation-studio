import assert from "node:assert/strict";
import test from "node:test";
import {
  BYTES_PER_GIB,
  BYTES_PER_MIB,
  calculateMemoryEstimate,
  validateMemoryInputs,
} from "../static/js/memory.js";

function validInputs(overrides = {}) {
  return {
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
    ...overrides,
  };
}

test("binary unit constants and NF4 base-weight arithmetic use MiB/GiB conversions", () => {
  const estimate = calculateMemoryEstimate(validInputs());

  assert.equal(BYTES_PER_MIB, 1024 ** 2);
  assert.equal(BYTES_PER_GIB, 1024 ** 3);
  assert.equal(estimate.components.baseWeights.bytes, 4_000_000_000);
  assert.equal(estimate.components.baseWeights.mib, 4_000_000_000 / 1024 ** 2);
  assert.equal(estimate.components.baseWeights.gib, 4_000_000_000 / 1024 ** 3);
  assert.ok(Math.abs(estimate.components.baseWeights.gib - 3.725290298461914) < 1e-12);
  assert.notEqual(estimate.components.baseWeights.gib, 4);
});

test("estimate returns all component, total, and VRAM-balance units", () => {
  const estimate = calculateMemoryEstimate(validInputs());

  assert.equal(estimate.scope, "Planning Estimate Only");
  assert.deepEqual(Object.keys(estimate.components), [
    "baseWeights",
    "quantMetadata",
    "adapterWeights",
    "adapterGradients",
    "optimizerStates",
    "activationsAndTemp",
    "safetyReserve",
  ]);
  assert.equal(estimate.components.quantMetadata.bytes, 127_000_000);
  assert.equal(estimate.components.adapterWeights.bytes, 33_554_432);
  assert.equal(estimate.components.adapterGradients.bytes, 33_554_432);
  assert.equal(estimate.components.optimizerStates.bytes, 134_217_728);
  assert.equal(estimate.components.activationsAndTemp.bytes, BYTES_PER_GIB);
  assert.equal(estimate.components.safetyReserve.bytes, 1.5 * BYTES_PER_GIB);

  const expectedTotal = 7_012_681_152;
  assert.equal(estimate.totals.totalPlanningRequirement.bytes, expectedTotal);
  assert.equal(estimate.totals.totalPlanningRequirement.mib, expectedTotal / BYTES_PER_MIB);
  assert.equal(estimate.totals.totalPlanningRequirement.gib, expectedTotal / BYTES_PER_GIB);
  assert.equal(estimate.totals.vramBalanceGiB, 24 - expectedTotal / BYTES_PER_GIB);
  assert.equal(estimate.totals.vramBalance.gib, estimate.totals.vramBalanceGiB);
  assert.equal(estimate.status, "LIKELY_FITS");
  assert.equal(estimate.formulas.length, 9);
  assert.ok(estimate.assumptions.length > 0);
  assert.match(estimate.warnings.join(" "), /Planning Estimate Only.*not measured VRAM.*not a guarantee/i);
  assert.match(estimate.warnings.join(" "), /CUDA allocator fragmentation, kernels, KV cache, and framework overhead/);
});

test("status distinguishes estimated shortfall, tight fit, and remaining VRAM", () => {
  const shortfall = calculateMemoryEstimate(validInputs({ availableVramGiB: 5 }));
  assert.ok(shortfall.totals.vramBalanceGiB < 0);
  assert.equal(shortfall.status, "ESTIMATED_SHORTFALL");

  const totalGiB = calculateMemoryEstimate(validInputs()).totals.totalPlanningRequirement.gib;
  const tightFit = calculateMemoryEstimate(validInputs({ availableVramGiB: totalGiB + 0.5 }));
  assert.equal(tightFit.totals.vramBalanceGiB, 0.5);
  assert.equal(tightFit.status, "TIGHT_FIT");

  const remaining = calculateMemoryEstimate(validInputs({ availableVramGiB: totalGiB + 1 }));
  assert.equal(remaining.totals.vramBalanceGiB, 1);
  assert.equal(remaining.status, "LIKELY_FITS");
});

test("none optimizer and excluded gradients contribute zero bytes", () => {
  const estimate = calculateMemoryEstimate(validInputs({
    optimizerAssumption: "none",
    includeGradients: false,
  }));

  assert.equal(estimate.components.optimizerStates.bytes, 0);
  assert.equal(estimate.components.adapterGradients.bytes, 0);
});

test("validation rejects negative, zero, NaN, and invalid categorical inputs", () => {
  const invalid = validateMemoryInputs(validInputs({
    paramsBillions: 0,
    weightFormat: "unknown",
    quantMetadataBitsPerParam: -0.1,
    adapterParams: -1,
    adapterDtype: "fp8",
    optimizerAssumption: "unknown",
    includeGradients: "yes",
    gradientDtype: "fp8",
    microBatchSize: 0,
    seqLength: -1,
    hiddenSize: 32,
    numLayers: 0,
    activationBytesPerElement: Number.NaN,
    availableVramGiB: 0,
    safetyReserveGiB: -1,
  }));

  assert.equal(invalid.valid, false);
  assert.ok(invalid.errors.length >= 15);
  assert.equal(validateMemoryInputs(null).valid, false);
  assert.throws(() => calculateMemoryEstimate(validInputs({ paramsBillions: Number.NaN })), RangeError);
});

test("activation bytes default to 2 when omitted", () => {
  const inputs = validInputs();
  delete inputs.activationBytesPerElement;
  assert.equal(validateMemoryInputs(inputs).valid, true);
  assert.equal(
    calculateMemoryEstimate(inputs).components.activationsAndTemp.bytes,
    BYTES_PER_GIB,
  );
});
