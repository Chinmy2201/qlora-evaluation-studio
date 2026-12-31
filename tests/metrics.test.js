import assert from "node:assert/strict";
import test from "node:test";
import {
  computeExactMatch,
  computeRouge1,
  computeRougeL,
  computeTokenMetrics,
  evaluateModelPair,
  evaluatePrediction,
  METRICS_DOCUMENTATION,
  normalizeText,
  tokenize,
} from "../static/js/metrics.js";

test("normalizes punctuation, case, Unicode compatibility forms, and whitespace", () => {
  assert.equal(normalizeText("  ＨＥＬＬＯ,\tWORLD!  "), "hello world");
  assert.equal(normalizeText("café—東京"), "café 東京");
  assert.deepEqual(tokenize(" ... \n\t "), []);
  assert.deepEqual(tokenize("One,  TWO!"), ["one", "two"]);
  assert.equal(normalizeText(null), "");
  assert.equal(normalizeText(undefined), "");
  assert.equal(normalizeText(42), "42");
});

test("documents lexical-only metrics and their limitations", () => {
  assert.match(METRICS_DOCUMENTATION.metrics.tokenF1, /multiset/i);
  assert.match(METRICS_DOCUMENTATION.metrics.rouge1, /unigram/i);
  assert.match(METRICS_DOCUMENTATION.metrics.rougeL, /longest common subsequence/i);
  assert.match(METRICS_DOCUMENTATION.limitations.join(" "), /lexical overlap metrics only/i);
  assert.match(METRICS_DOCUMENTATION.limitations.join(" "), /not semantic similarity measures/i);
  assert.match(METRICS_DOCUMENTATION.limitations.join(" "), /do not detect hallucinations/i);
});

test("identical content matches after casing and punctuation normalization", () => {
  const prediction = "The QUICK, brown fox!";
  const reference = "the quick brown fox";

  assert.equal(computeExactMatch(prediction, reference), 1);
  assert.equal(computeTokenMetrics(prediction, reference).f1, 1);
  assert.equal(computeRouge1(prediction, reference).f1, 1);
  assert.equal(computeRougeL(prediction, reference).f1, 1);
});

test("token and ROUGE-1 overlap cap repeated terms by multiset counts", () => {
  const metrics = computeTokenMetrics("the the the", "the cat");
  assert.equal(metrics.overlapCount, 1);
  assert.equal(metrics.predLength, 3);
  assert.equal(metrics.refLength, 2);
  assert.equal(metrics.precision, 1 / 3);
  assert.equal(metrics.recall, 1 / 2);
  assert.equal(metrics.f1, 0.4);
  assert.deepEqual(computeRouge1("the the the", "the cat"), {
    precision: 1 / 3,
    recall: 1 / 2,
    f1: 0.4,
  });
});

test("ROUGE-1 ignores word order while ROUGE-L follows the longest common subsequence", () => {
  const rouge1 = computeRouge1("cat sat mat", "mat sat cat");
  const rougeL = computeRougeL("cat sat mat", "mat sat cat");

  assert.equal(rouge1.f1, 1);
  assert.equal(rougeL.lcsLength, 1);
  assert.equal(rougeL.precision, 1 / 3);
  assert.equal(rougeL.recall, 1 / 3);
  assert.equal(rougeL.f1, 1 / 3);
});

test("exact match deliberately scores two empty normalized strings as zero", () => {
  assert.equal(computeExactMatch("", ""), 0);
  assert.equal(computeExactMatch(null, undefined), 0);
  assert.equal(computeExactMatch("...", " "), 0);
  assert.equal(computeExactMatch("same", "same"), 1);
});

test("token metrics return zeros and preserve lengths when either side is empty", () => {
  assert.deepEqual(computeTokenMetrics("", "reference"), {
    precision: 0,
    recall: 0,
    f1: 0,
    overlapCount: 0,
    predLength: 0,
    refLength: 1,
  });
  assert.deepEqual(computeTokenMetrics("prediction", ""), {
    precision: 0,
    recall: 0,
    f1: 0,
    overlapCount: 0,
    predLength: 1,
    refLength: 0,
  });
  assert.deepEqual(computeTokenMetrics(null, undefined), {
    precision: 0,
    recall: 0,
    f1: 0,
    overlapCount: 0,
    predLength: 0,
    refLength: 0,
  });
  assert.deepEqual(computeRouge1("", "reference"), { precision: 0, recall: 0, f1: 0 });
  assert.deepEqual(computeRougeL("prediction", ""), {
    precision: 0,
    recall: 0,
    f1: 0,
    lcsLength: 0,
  });
});

test("evaluatePrediction flags missing prediction and reference independently", () => {
  const missingPrediction = evaluatePrediction(null, "a reference");
  assert.equal(missingPrediction.missingPrediction, true);
  assert.equal(missingPrediction.missingReference, false);
  assert.equal(missingPrediction.exactMatch, 0);
  assert.equal(missingPrediction.tokenF1, 0);
  assert.equal(missingPrediction.rouge1F1, 0);
  assert.equal(missingPrediction.rougeLF1, 0);

  const missingReference = evaluatePrediction("an output", undefined);
  assert.equal(missingReference.missingPrediction, false);
  assert.equal(missingReference.missingReference, true);
  assert.equal(missingReference.tokenF1, 0);

  const bothMissing = evaluatePrediction(undefined, null);
  assert.equal(bothMissing.missingPrediction, true);
  assert.equal(bothMissing.missingReference, true);
  assert.equal(bothMissing.exactMatch, 0);
  assert.equal(bothMissing.tokenF1, 0);
  assert.equal(bothMissing.rouge1F1, 0);
  assert.equal(bothMissing.rougeLF1, 0);
  assert.deepEqual(Object.keys(bothMissing), [
    "exactMatch",
    "tokenPrecision",
    "tokenRecall",
    "tokenF1",
    "rouge1F1",
    "rougeLF1",
    "missingPrediction",
    "missingReference",
  ]);
});

test("evaluateModelPair uses the same reference, reports per-example results, and macro-averages", () => {
  const comparison = evaluateModelPair([
    { id: "one", prompt: "Confirm", reference: "yes", modelAOutput: "yes", modelBOutput: "no" },
    { id: "two", reference: "red blue", modelAOutput: "red", modelBOutput: "red blue" },
  ]);

  assert.equal(comparison.results.length, 2);
  assert.equal(comparison.results[0].id, "one");
  assert.equal(comparison.results[0].prompt, "Confirm");
  assert.equal(comparison.results[0].reference, "yes");
  assert.equal(comparison.results[0].modelA.exactMatch, 1);
  assert.equal(comparison.results[0].modelB.exactMatch, 0);
  assert.equal(comparison.results[1].modelA.tokenF1, 2 / 3);
  assert.equal(comparison.results[1].modelB.tokenF1, 1);

  assert.equal(comparison.macroAverages.modelA.exactMatch, 0.5);
  assert.equal(comparison.macroAverages.modelB.exactMatch, 0.5);
  assert.equal(comparison.macroAverages.modelA.tokenPrecision, 1);
  assert.equal(comparison.macroAverages.modelB.tokenPrecision, 0.5);
  assert.equal(comparison.macroAverages.modelA.tokenRecall, 0.75);
  assert.equal(comparison.macroAverages.modelB.tokenRecall, 0.5);
  assert.ok(Math.abs(comparison.macroAverages.modelA.tokenF1 - 5 / 6) < 1e-12);
  assert.equal(comparison.macroAverages.modelB.tokenF1, 0.5);
  assert.equal(comparison.winners.exactMatch, "Tie");
  assert.equal(comparison.winners.tokenPrecision, "Model A");
  assert.equal(comparison.winners.tokenRecall, "Model A");
  assert.equal(comparison.winners.tokenF1, "Model A");
  assert.equal(comparison.winners.rouge1F1, "Model A");
  assert.equal(comparison.winners.rougeLF1, "Model A");
});

test("evaluateModelPair treats near-equal scores as ties and handles empty inputs", () => {
  const tie = evaluateModelPair([
    {
      reference: "reference",
      modelAOutput: "reference",
      modelBOutput: "reference",
    },
  ]);
  assert.ok(Object.values(tie.winners).every((winner) => winner === "Tie"));

  const empty = evaluateModelPair([]);
  assert.deepEqual(empty.macroAverages.modelA, {
    exactMatch: 0,
    tokenPrecision: 0,
    tokenRecall: 0,
    tokenF1: 0,
    rouge1F1: 0,
    rougeLF1: 0,
  });
  assert.ok(Object.values(empty.winners).every((winner) => winner === "Tie"));
  assert.throws(() => evaluateModelPair(null), TypeError);
});
