# Evaluation Protocol

## Scope classification

- **Implemented Client-Side Features:** the lexical metrics and manual per-example review control described here run in the browser against static sample outputs or text supplied by the user.
- **Educational Estimators & Config Builders:** the QLoRA and memory modules do not participate in text evaluation.
- **Future GPU-Backend Capabilities:** embeddings, model inference, and LLM-as-judge evaluation are not implemented.

## Input normalization

`normalizeText` applies these steps in order:

1. `null` and `undefined` become the empty string; other non-string values are converted to strings.
2. Unicode NFKC normalization is applied.
3. Text is converted to lowercase.
4. Characters other than Unicode letters, numbers, combining marks, and whitespace are replaced with spaces. This removes punctuation and symbols without joining adjacent words.
5. Repeated whitespace is collapsed to one space, then leading and trailing whitespace is trimmed.

`tokenize` splits the normalized text on spaces. Empty or punctuation-only text produces no tokens.

## Metrics

Let `P` be the prediction token sequence, `R` the reference token sequence, and `overlap` the sum of `min(prediction count, reference count)` for each token.

- **Exact Match (EM):** `1` only when the normalized prediction equals the normalized reference and the normalized reference is non-empty; otherwise `0`. In particular, two empty normalized strings score `0`.
- **Token precision:** `overlap / |P|`.
- **Token recall:** `overlap / |R|`.
- **Token F1:** the harmonic mean of token precision and recall.
- **ROUGE-1 F1:** the harmonic mean of precision and recall using the same unigram multiset overlap. Repeated tokens are capped by their count in both sequences.
- **ROUGE-L F1:** computes the longest common subsequence (LCS) of the ordered token sequences using dynamic programming. Precision is `LCS / |P|`, recall is `LCS / |R|`, and F1 is their harmonic mean.

If either side has no tokens, precision, recall, and F1 are zero for token and ROUGE metrics. `evaluatePrediction` marks a prediction or reference as missing when its token sequence is empty.

`evaluateModelPair` applies both outputs to the same reference, reports per-example scores, and computes macro-averages by averaging each metric over examples. Missing outputs contribute zero scores. Pair-level and per-example winner comparisons treat scores within `1e-9` as a **Tie**; otherwise the higher score wins. With no examples, averages are zero and winner comparisons are ties.

## Human review and interpretation

Each benchmark example has an optional **Manual Review (Human Check)** selector: Not Reviewed, Grounded, or Needs Review / Unsupported Claim. This is an explicitly human-entered label; the application does not infer it.

These metrics measure normalized lexical overlap only. They are **not semantic similarity**, do not establish correctness, and are **not hallucination detection**. A high overlap can still be wrong, while a correct paraphrase can receive a low overlap score. Use domain-specific checks and human review where appropriate. The sample outputs are synthetic and are not outputs from live model inference.

