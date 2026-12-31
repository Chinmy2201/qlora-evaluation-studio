import assert from "node:assert/strict";
import { access, readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import path from "node:path";
import test from "node:test";

const rootDirectory = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const rootFile = (relativePath) => path.join(rootDirectory, relativePath);

test("root index.html exists and references the local app assets", async () => {
  const html = await readFile(rootFile("index.html"), "utf8");

  await access(rootFile("index.html"));
  assert.match(html, /href=["']\.\/static\/css\/app\.css["']/);
  assert.match(html, /src=["']\.\/static\/js\/app\.js["']/);
  assert.doesNotMatch(html, /<(?:script|link)\b[^>]*https:\/\//i);
  assert.doesNotMatch(html, /\/api\//i);
});

test("all JavaScript modules and the application stylesheet exist", async () => {
  const assets = [
    "static/js/app.js",
    "static/js/metrics.js",
    "static/js/benchmark.js",
    "static/js/qlora.js",
    "static/js/memory.js",
    "static/js/experiments.js",
    "static/css/app.css",
  ];

  await Promise.all(assets.map((asset) => access(rootFile(asset))));
});
