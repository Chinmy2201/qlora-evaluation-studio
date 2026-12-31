export const METRICS_MODULE_INFO = {
  name: "Client-Side Lexical Metrics",
  status: "ready",
  description: "Lexical overlap metrics for user-provided outputs, computed in the browser.",
};

export const METRICS_DOCUMENTATION = {
  normalization: [
    "Convert null and undefined inputs to an empty string; convert other non-string inputs to strings.",
    "Apply Unicode NFKC normalization, then lowercase the text.",
    "Replace punctuation and other non-letter/non-number characters with spaces while preserving Unicode letters, numbers, and combining marks.",
    "Collapse repeated whitespace and trim leading and trailing whitespace.",
  ],
  metrics: {
    exactMatch:
      "Returns 1 when both normalized strings are equal and non-empty; otherwise returns 0.",
    tokenF1:
      "Computes precision, recall, and F1 from multiset token overlap. Each token contributes at most the smaller of its prediction and reference counts.",
    rouge1:
      "Unigram multiset overlap F1 using the same count-capped overlap as token F1.",
    rougeL:
      "F1 based on the longest common subsequence (LCS) of the ordered token sequences, computed with dynamic programming.",
  },
  limitations: [
    "These are lexical overlap metrics only and depend on normalized token matches.",
    "They are not semantic similarity measures and do not detect hallucinations.",
    "They do not replace human review or task-specific evaluation.",
  ],
  pairEvaluation:
    "evaluateModelPair returns per-example results, macro-averages each metric over all examples (including missing outputs as zero), and a winner for each metric. An empty example list has zero averages and ties for every metric.",
};

const METRIC_KEYS = [
  "exactMatch",
  "tokenPrecision",
  "tokenRecall",
  "tokenF1",
  "rouge1F1",
  "rougeLF1",
];
const TIE_EPSILON = 1e-9;

function coerceText(text) {
  if (text === null || text === undefined) {
    return "";
  }

  return typeof text === "string" ? text : String(text);
}

export function normalizeText(text) {
  return coerceText(text)
    .normalize("NFKC")
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\p{M}\s]/gu, " ")
    .replace(/\s+/gu, " ")
    .trim();
}

export function tokenize(text) {
  const normalized = normalizeText(text);
  return normalized === "" ? [] : normalized.split(" ");
}

export function computeExactMatch(prediction, reference) {
  const normalizedPrediction = normalizeText(prediction);
  const normalizedReference = normalizeText(reference);

  return normalizedReference !== "" && normalizedPrediction === normalizedReference ? 1 : 0;
}

function countTokens(tokens) {
  const counts = new Map();
  for (const token of tokens) {
    counts.set(token, (counts.get(token) ?? 0) + 1);
  }
  return counts;
}

function computeMultisetOverlap(predTokens, refTokens) {
  const predCounts = countTokens(predTokens);
  const refCounts = countTokens(refTokens);
  let overlapCount = 0;

  for (const [token, predCount] of predCounts) {
    overlapCount += Math.min(predCount, refCounts.get(token) ?? 0);
  }

  return overlapCount;
}

function computeScores(overlapCount, predLength, refLength) {
  if (predLength === 0 || refLength === 0) {
    return { precision: 0, recall: 0, f1: 0 };
  }

  const precision = overlapCount / predLength;
  const recall = overlapCount / refLength;
  const f1 = precision + recall === 0
    ? 0
    : (2 * precision * recall) / (precision + recall);

  return { precision, recall, f1 };
}

export function computeTokenMetrics(prediction, reference) {
  const predTokens = tokenize(prediction);
  const refTokens = tokenize(reference);
  const predLength = predTokens.length;
  const refLength = refTokens.length;

  if (predLength === 0 || refLength === 0) {
    return {
      precision: 0,
      recall: 0,
      f1: 0,
      overlapCount: 0,
      predLength,
      refLength,
    };
  }

  const overlapCount = computeMultisetOverlap(predTokens, refTokens);
  return {
    ...computeScores(overlapCount, predLength, refLength),
    overlapCount,
    predLength,
    refLength,
  };
}

export function computeRouge1(prediction, reference) {
  const predTokens = tokenize(prediction);
  const refTokens = tokenize(reference);

  if (predTokens.length === 0 || refTokens.length === 0) {
    return { precision: 0, recall: 0, f1: 0 };
  }

  const overlapCount = computeMultisetOverlap(predTokens, refTokens);
  return computeScores(overlapCount, predTokens.length, refTokens.length);
}

function computeLcsLength(predTokens, refTokens) {
  let shorter = predTokens;
  let longer = refTokens;
  if (shorter.length > longer.length) {
    [shorter, longer] = [longer, shorter];
  }

  let previousRow = new Array(shorter.length + 1).fill(0);
  for (const longToken of longer) {
    const currentRow = new Array(shorter.length + 1).fill(0);
    for (let index = 1; index <= shorter.length; index += 1) {
      currentRow[index] = longToken === shorter[index - 1]
        ? previousRow[index - 1] + 1
        : Math.max(previousRow[index], currentRow[index - 1]);
    }
    previousRow = currentRow;
  }

  return previousRow[shorter.length];
}

export function computeRougeL(prediction, reference) {
  const predTokens = tokenize(prediction);
  const refTokens = tokenize(reference);
  const lcsLength = predTokens.length === 0 || refTokens.length === 0
    ? 0
    : computeLcsLength(predTokens, refTokens);
  const { precision, recall, f1 } = computeScores(
    lcsLength,
    predTokens.length,
    refTokens.length,
  );

  return { precision, recall, f1, lcsLength };
}

export function evaluatePrediction(prediction, reference) {
  const missingPrediction = tokenize(prediction).length === 0;
  const missingReference = tokenize(reference).length === 0;
  const tokenMetrics = computeTokenMetrics(prediction, reference);
  const rouge1 = computeRouge1(prediction, reference);
  const rougeL = computeRougeL(prediction, reference);

  return {
    exactMatch: computeExactMatch(prediction, reference),
    tokenPrecision: tokenMetrics.precision,
    tokenRecall: tokenMetrics.recall,
    tokenF1: tokenMetrics.f1,
    rouge1F1: rouge1.f1,
    rougeLF1: rougeL.f1,
    missingPrediction,
    missingReference,
  };
}

function averageMetrics(results) {
  if (results.length === 0) {
    return Object.fromEntries(METRIC_KEYS.map((metric) => [metric, 0]));
  }

  return Object.fromEntries(
    METRIC_KEYS.map((metric) => [
      metric,
      results.reduce((total, result) => total + result[metric], 0) / results.length,
    ]),
  );
}

function determineWinner(modelAScore, modelBScore) {
  if (Math.abs(modelAScore - modelBScore) <= TIE_EPSILON) {
    return "Tie";
  }
  return modelAScore > modelBScore ? "Model A" : "Model B";
}

export function evaluateModelPair(examples) {
  if (!Array.isArray(examples)) {
    throw new TypeError("examples must be an array");
  }

  const results = examples.map((example, index) => {
    if (example === null || typeof example !== "object" || Array.isArray(example)) {
      throw new TypeError(`examples[${index}] must be an object`);
    }

    return {
      ...(Object.hasOwn(example, "id") ? { id: example.id } : {}),
      ...(Object.hasOwn(example, "prompt") ? { prompt: example.prompt } : {}),
      reference: example.reference,
      modelA: evaluatePrediction(example.modelAOutput, example.reference),
      modelB: evaluatePrediction(example.modelBOutput, example.reference),
    };
  });

  const modelAResults = results.map((result) => result.modelA);
  const modelBResults = results.map((result) => result.modelB);
  const modelA = averageMetrics(modelAResults);
  const modelB = averageMetrics(modelBResults);

  return {
    results,
    macroAverages: { modelA, modelB },
    winners: Object.fromEntries(
      METRIC_KEYS.map((metric) => [
        metric,
        determineWinner(modelA[metric], modelB[metric]),
      ]),
    ),
  };
}
