#!/usr/bin/env node
/**
 * Keep the site's measured cards and the rendered benchmark docs in sync with
 * benchmarks/results.json.
 *
 * The benchmark owns the numbers; the static site cannot import them at build
 * time, so this check fails when a refreshed result was not carried into the
 * page (or when the old illustrative claims come back).
 *
 * Run with: node tools/check-bench.mjs
 */
import fs from "node:fs";
import path from "node:path";

const ROOT = path.resolve(import.meta.dirname, "..");
const resultsPath = path.join(ROOT, "benchmarks/results.json");
const index = fs.readFileSync(path.join(ROOT, "apps/site/public/index.html"), "utf8");
const docsPath = path.join(ROOT, "apps/site/public/docs/pytorch.html");
const failures = [];

if (!fs.existsSync(resultsPath)) {
  console.error("check-bench: benchmarks/results.json is missing; run `bun run bench -- --out benchmarks/results.json`");
  process.exit(1);
}

const results = JSON.parse(fs.readFileSync(resultsPath, "utf8"));
const sparse = results.sparseUpdate ?? {};
const dense = results.denseTraffic ?? {};
const throughput = results.throughput ?? {};
const model = results.model ?? {};

if (results.schema !== 1 || results.benchmark !== "alphaai-sparse-throughput-v1") {
  failures.push("benchmarks/results.json is not an alphaai-sparse-throughput-v1 report");
}
if (results.checks?.passed !== true) {
  failures.push(`the committed benchmark did not pass its own checks: ${(results.checks?.failures ?? []).join("; ")}`);
}
for (const [name, value] of [
  ["sparse bytes", sparse.bytes],
  ["sparse coordinates", sparse.coordinates],
  ["parameters", model.parameters],
  ["compression ratio", results.compressionRatio],
  ["tokens/s", throughput.tokensPerSecond],
]) {
  if (!(typeof value === "number" && Number.isFinite(value) && value > 0)) {
    failures.push(`invalid ${name}: ${value}`);
  }
}
if (sparse.decoded !== true) failures.push("the committed sparse frame did not decode");

// The committed report must prove its own wire format and arithmetic.
if (sparse.bytes !== 5 * sparse.coordinates + 8 * sparse.tensors) {
  failures.push("committed sparse bytes do not match 5 bytes/coordinate + 8 bytes/tensor");
}
if (dense.bytesPerStep !== model.parameters * 4) {
  failures.push("committed dense bytes/step is not parameters x 4");
}
if (dense.bytesPerRound !== dense.bytesPerStep * dense.ringFactor * dense.innerSteps) {
  failures.push("committed dense bytes/round is not bytes/step x ring x steps");
}
if (Math.abs(results.compressionRatio - dense.bytesPerRound / sparse.bytes) > 0.11) {
  failures.push("committed compression ratio does not match dense bytes / sparse bytes");
}
if (Math.abs(sparse.coordinates - model.parameters * results.settings.topK) > model.tensors + 1) {
  failures.push("committed coordinate count is not consistent with top-k");
}
if (sparse.tensors !== model.tensors) {
  failures.push("committed sparse tensor count does not match the model");
}
if (dense.innerSteps !== results.settings.innerSteps) {
  failures.push("committed dense inner steps do not match the settings");
}

const num = (value) => value.toLocaleString("en-US");
const bytes = num(sparse.bytes);
const megabytes = (sparse.bytes / 1_000_000).toFixed(2);
const ratio = num(Math.round(results.compressionRatio));
const tokens = num(Math.round(throughput.tokensPerSecond / 100) * 100);
const parameters = num(model.parameters);
const gigabytes = Number(dense.gigabytesPerRound).toFixed(2);

const required = [
  ["the measured sparse card", `>${megabytes} <span>MB per round</span>`],
  ["the measured ratio card", `>${ratio}<span>×</span>`],
  ["the measured throughput card", `≈ ${tokens} <span>tokens/s</span>`],
  ["the measured parameter count", `${parameters} trainable parameters`],
  ["the measured byte count", `${bytes} bytes`],
  ["the calculated dense round", `≈ ${gigabytes} <span>GB per round</span>`],
];
for (const [label, needle] of required) {
  if (!index.includes(needle)) failures.push(`index.html no longer shows ${label} (${JSON.stringify(needle)})`);
}

// The upload sentence is derived from the same frame size as the card.
for (const [label, seconds] of [
  ["2 Mbit/s", Number(results.uploadSeconds?.["2Mbit"]).toFixed(2)],
  ["10 Mbit/s", Number(results.uploadSeconds?.["10Mbit"]).toFixed(2)],
]) {
  const needle = `≈${seconds} s`;
  if (!index.includes(needle)) failures.push(`index.html no longer shows the ${label} upload time (${JSON.stringify(needle)})`);
}

// The old illustrative claims must not quietly return.
for (const stale of [">105 <span>MB per round</span>", ">≈ 21,000<span>×</span>"]) {
  if (index.includes(stale)) failures.push(`index.html still has the old illustrative claim ${JSON.stringify(stale)}`);
}

if (fs.existsSync(docsPath)) {
  const docs = fs.readFileSync(docsPath, "utf8");
  for (const [label, needle] of [
    ["the measured parameter count", `${parameters}`],
    ["the measured byte count", `${bytes} bytes`],
    ["the measured ratio", `${ratio}×`],
    ["the measured throughput", `${num(Math.round(throughput.tokensPerSecond))} tokens/s`],
  ]) {
    if (!docs.includes(needle)) failures.push(`rendered docs/pytorch.html no longer shows ${label} (${JSON.stringify(needle)})`);
  }
} else {
  failures.push("apps/site/public/docs/pytorch.html is missing; run `bun run docs:build`");
}

const benchmarkReadme = fs.readFileSync(path.join(ROOT, "benchmarks/README.md"), "utf8");
for (const [label, needle] of [
  ["the measured parameter count", `${parameters}`],
  ["the measured byte count", `${bytes} bytes`],
  ["the measured ratio", `${ratio}×`],
  ["the measured throughput", `${num(Math.round(throughput.tokensPerSecond))} tokens/s`],
]) {
  if (!benchmarkReadme.includes(needle)) failures.push(`benchmarks/README.md no longer shows ${label} (${JSON.stringify(needle)})`);
}

if (failures.length > 0) {
  console.error(`check-bench: ${failures.length} problem(s)`);
  for (const failure of failures) console.error(`  - ${failure}`);
  process.exit(1);
}

console.log(
  `check-bench: ok (${bytes} bytes, ${ratio}×, ${tokens} tokens/s, ${parameters} parameters)`,
);
