import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";
import {
  buildDeterministicSplitPreview,
  clearAllExperiments,
  deleteExperimentRecord,
  exportExperimentsJson,
  loadSavedExperiments,
  saveExperimentRecord,
  STORAGE_KEY,
  validateBenchmarkDataset,
} from "../static/js/experiments.js";

const rootDirectory = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

function example(overrides = {}) {
  return {
    id: "row-1",
    prompt: "Summarize the notice.",
    reference: "The office opens at nine.",
    modelAOutput: "The office opens at nine.",
    modelBOutput: "The office opens at 9.",
    ...overrides,
  };
}

function makeStorage(initialValue = null) {
  const values = new Map();
  if (initialValue !== null) {
    values.set(STORAGE_KEY, initialValue);
  }
  return {
    values,
    getItem(key) {
      return values.has(key) ? values.get(key) : null;
    },
    setItem(key, value) {
      values.set(key, String(value));
    },
  };
}

test("validates arrays and examples objects without modifying valid rows", () => {
  const row = example();
  const result = validateBenchmarkDataset({ examples: [row] });

  assert.equal(result.valid, true);
  assert.equal(result.totalRows, 1);
  assert.equal(result.validCount, 1);
  assert.equal(result.excludedCount, 0);
  assert.equal(result.duplicateCount, 0);
  assert.deepEqual(result.validRows, [row]);
  assert.equal(result.validRows[0], row);
  assert.deepEqual(result.excludedRows, []);
  assert.deepEqual(validateBenchmarkDataset([row]).validRows, [row]);
});

test("sample benchmark suite validates and produces a deterministic five-row split", async () => {
  const text = await readFile(path.join(rootDirectory, "data", "benchmark_suite.json"), "utf8");
  const report = validateBenchmarkDataset(text);
  const split = buildDeterministicSplitPreview(report.validRows, 0.2);

  assert.equal(report.valid, true, report.parseError ?? undefined);
  assert.equal(report.totalRows, 5);
  assert.equal(report.validCount, 5);
  assert.equal(report.excludedCount, 0);
  assert.equal(split.trainCount, 4);
  assert.equal(split.evalCount, 1);
});

test("returns a structured error for malformed JSON", () => {
  const result = validateBenchmarkDataset("{ malformed");

  assert.equal(result.valid, false);
  assert.match(result.parseError, /^Malformed JSON:/);
  assert.equal(result.totalRows, 0);
  assert.deepEqual(result.validRows, []);
  assert.deepEqual(result.excludedRows, []);
  assert.deepEqual(result.duplicateGroups, []);
});

test("reports every missing, empty, and wrong-type required field by row", () => {
  const result = validateBenchmarkDataset([
    { reference: "expected", modelAOutput: "A", modelBOutput: "B" },
    example({ prompt: "  ", reference: 9, modelAOutput: null }),
  ]);

  assert.equal(result.totalRows, 2);
  assert.equal(result.validCount, 0);
  assert.equal(result.excludedCount, 2);
  assert.ok(result.excludedRows[0].reasons.includes('Missing required field "prompt".'));
  assert.ok(result.excludedRows[1].reasons.includes('Field "prompt" must not be empty.'));
  assert.ok(result.excludedRows[1].reasons.includes('Field "reference" must be a string (received number).'));
  assert.ok(result.excludedRows[1].reasons.includes('Field "modelAOutput" must be a string (received null).'));
});

test("reports duplicate IDs and normalized prompt/reference rows instead of silently dropping them", () => {
  const rows = [
    example({ id: "Case-A", prompt: "What is NEW?", reference: "Good." }),
    example({ id: " case-a ", prompt: "A different prompt", reference: "Different reference" }),
    example({ id: "row-3", prompt: " what is new! ", reference: "good" }),
    example({ id: "row-4", modelAOutput: 17 }),
  ];
  const result = validateBenchmarkDataset(rows);

  assert.equal(result.totalRows, 4);
  assert.equal(result.validCount, 1);
  assert.equal(result.excludedCount, 3);
  assert.equal(result.duplicateCount, 2);
  assert.deepEqual(result.validRows, [rows[0]]);
  assert.deepEqual(result.excludedRows.map((row) => row.index), [1, 2, 3]);
  assert.ok(result.excludedRows[0].reasons.some((reason) => /duplicate id/i.test(reason)));
  assert.ok(result.excludedRows[1].reasons.some((reason) => /matching normalized prompt and reference/i.test(reason)));
  assert.ok(result.excludedRows[2].reasons.some((reason) => /modelAOutput.*received number/i.test(reason)));
  assert.deepEqual(
    result.duplicateGroups.map((group) => group.type).sort(),
    ["duplicate_id", "duplicate_prompt_reference"],
  );
  assert.equal(result.totalRows, result.validCount + result.excludedCount);
});

test("deterministic split preview repeats identically and reports its counts", () => {
  const rows = Array.from({ length: 10 }, (_, index) => example({
    id: `row-${index + 1}`,
    prompt: `Prompt ${index + 1}`,
    reference: `Reference ${index + 1}`,
  }));
  const first = buildDeterministicSplitPreview(rows, 0.2);
  const second = buildDeterministicSplitPreview(rows, 0.2);

  assert.deepEqual(first, second);
  assert.equal(first.totalCount, 10);
  assert.equal(first.trainCount, 8);
  assert.equal(first.evalCount, 2);
  assert.equal(first.trainPreview.length + first.evalPreview.length, rows.length);
  assert.throws(() => buildDeterministicSplitPreview(rows, 1.2), RangeError);
});

test("local storage supports save, load, export, delete, and clear operations", () => {
  const storage = makeStorage();
  const firstSaved = saveExperimentRecord({
    name: "Baseline",
    notes: "Initial configuration",
    snapshot: { qlora: { loraRank: 16 }, memory: { availableVramGiB: 24 } },
  }, storage);
  assert.equal(firstSaved.ok, true);
  assert.match(firstSaved.records[0].id, /^experiment-/);
  assert.match(firstSaved.records[0].savedAt, /^\d{4}-\d{2}-\d{2}T/);

  const secondSaved = saveExperimentRecord({ title: "Variant", notes: "" }, storage);
  assert.equal(secondSaved.ok, true);
  assert.deepEqual(loadSavedExperiments(storage).records.map((record) => record.name), [
    "Variant",
    "Baseline",
  ]);
  assert.deepEqual(JSON.parse(exportExperimentsJson(firstSaved.records)), firstSaved.records);

  const deleted = deleteExperimentRecord(firstSaved.records[0].id, storage);
  assert.equal(deleted.ok, true);
  assert.deepEqual(deleted.records.map((record) => record.name), ["Variant"]);

  const cleared = clearAllExperiments(storage);
  assert.equal(cleared.ok, true);
  assert.deepEqual(loadSavedExperiments(storage).records, []);
});

test("corrupt stored JSON is reported and is not overwritten during save", () => {
  const storage = makeStorage("{ malformed");
  const loaded = loadSavedExperiments(storage);
  assert.equal(loaded.ok, false);
  assert.match(loaded.error, /invalid JSON/i);
  assert.deepEqual(loaded.records, []);

  const saved = saveExperimentRecord({ name: "Do not overwrite" }, storage);
  assert.equal(saved.ok, false);
  assert.equal(storage.getItem(STORAGE_KEY), "{ malformed");
});

test("save reports quota and other storage errors without claiming success", () => {
  const quotaStorage = {
    getItem() {
      return null;
    },
    setItem() {
      const error = new Error("Quota reached");
      error.name = "QuotaExceededError";
      throw error;
    },
  };
  const quotaResult = saveExperimentRecord({ name: "Over quota" }, quotaStorage);
  assert.equal(quotaResult.ok, false);
  assert.match(quotaResult.error, /quota exceeded/i);

  const throwingStorage = {
    getItem() {
      return null;
    },
    setItem() {
      throw new Error("Storage blocked");
    },
  };
  const storageError = saveExperimentRecord({ name: "Blocked" }, throwingStorage);
  assert.equal(storageError.ok, false);
  assert.match(storageError.error, /Storage blocked/);

  const readError = loadSavedExperiments({
    getItem() {
      throw new Error("Read blocked");
    },
  });
  assert.equal(readError.ok, false);
  assert.match(readError.error, /Read blocked/);
});

test("history rejects credential-like content and handles unavailable localStorage", () => {
  const storage = makeStorage();
  const rejected = saveExperimentRecord({
    name: "Credential test",
    notes: "api_key=example-secret",
  }, storage);
  assert.equal(rejected.ok, false);
  assert.match(rejected.error, /cannot store/i);
  assert.equal(storage.getItem(STORAGE_KEY), null);

  const unsafeSnapshot = saveExperimentRecord({
    name: "Credential field",
    snapshot: { config: { password: "not-to-store" } },
  }, storage);
  assert.equal(unsafeSnapshot.ok, false);

  const unavailable = loadSavedExperiments(undefined);
  assert.equal(unavailable.ok, false);
  assert.match(unavailable.error, /localStorage is unavailable/i);
});
