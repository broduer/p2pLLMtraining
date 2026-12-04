#!/usr/bin/env node
/**
 * Site checks that a buildless static page needs and a browser test would miss.
 *
 *   1. Every compact/wide protocol pair still describes the same protocol.
 *   2. No compact line exceeds the width that fits the 320 px panel (34 chars).
 *   3. The files the page and the Worker need are present.
 *
 * The Handshake and Sparse-update renderings deliberately use different
 * notations (field lines and prose vs JSON and check numbers), so they are
 * compared by the facts they must both state, not by raw text. Keys uses the
 * same notation in both renderings and is compared exactly after comments and
 * whitespace are normalised.
 *
 * Run with: node tools/check-site.mjs
 */
import fs from "node:fs";
import path from "node:path";

const ROOT = path.resolve(import.meta.dirname, "..");
const PUBLIC = path.join(ROOT, "apps/site/public");
const failures = [];

const read = (relative) => fs.readFileSync(path.join(ROOT, relative), "utf8");

const ENTITIES = new Map([
  ["&amp;", "&"],
  ["&lt;", "<"],
  ["&gt;", ">"],
  ["&#39;", "'"],
  ["&quot;", '"'],
  ["&nbsp;", " "],
]);

const decode = (text) =>
  text.replace(/&(?:amp|lt|gt|#39|quot|nbsp);/g, (entity) => ENTITIES.get(entity) ?? entity);

/** Visible text of a <pre> body, with markup removed and entities decoded. */
const textOf = (html) => decode(html.replace(/<[^>]*>/g, "")).replace(/\r\n/g, "\n");

const withoutComments = (text) =>
  text
    .split("\n")
    .filter((line) => !line.trimStart().startsWith("//"))
    .join(" ");

const normalise = (text) => withoutComments(text).replace(/\s+/g, " ").trim();

const blockOf = (panelHtml, variant) => {
  const match = panelHtml.match(new RegExp(`<pre class="${variant}">([\\s\\S]*?)</pre>`));
  return match ? textOf(match[1]) : null;
};

const hasWord = (text, word) => new RegExp(`(^|[^\\w])${word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}([^\\w]|$)`).test(text);

/** Facts every rendering of a panel must state, so one cannot quietly lose them. */
const REQUIRED = {
  "panel-handshake": [
    "alphaai/1",
    "hello_ack",
    "eph",
    "stat",
    "ed",
    "nonce",
    "purpose",
    "join",
    "DH",
    "X25519",
    "key",
    "HKDF-SHA256",
    "sha256",
    "alphaai session v1",
    "alphaai c2s v1",
    "alphaai s2c v1",
    "key_c2s",
    "key_s2c",
    "transcriptSig",
    "Ed25519",
    "nodeId",
    "ts",
    "b64",
    "T",
  ],
  "panel-keys": [
    "frame",
    "u32BE(len)",
    "utf8 JSON",
    "u32BE(headerLen)",
    // Full lines, not just tokens: a swap of nonce[12] and tag[16] between the
    // payload and ciphertext positions passed the token-only check.
    "payload := u8(0x02) ‖ nonce[12] ‖ ciphertext ‖ tag[16]",
    "nonce := u32BE(seq) ‖ salt[8]",
    "AAD := u32BE(seq) ‖ u8(kind)",
  ],
  "panel-update": [
    "sparse-int8-topk-v1",
    "u32 count",
    "u32[count]",
    "i8[count]",
    "f32 scale",
    "§4",
    "SECURITY.md",
    "baseVersion",
    "numel",
    "tensor layout",
    "indices",
    "increasing",
    "range",
    "unique",
    "maxAbs(local Δ)",
    "cosine(Δ, median Δ)",
    "0.2",
    "z(norm)",
    "strike",
    "ban",
  ],
};

const html = read("apps/site/public/index.html");
const panels = new Map();
for (const match of html.matchAll(/<div class="tabpanel" id="(panel-[a-z]+)"[^>]*>([\s\S]*?)<\/div>/g)) {
  panels.set(match[1], match[2]);
}

const expectedPairs = ["panel-handshake", "panel-keys", "panel-update"];
const compactLineLimit = 34;
let compactBlocks = 0;
let comparedPairs = 0;

for (const [id, panelHtml] of panels) {
  const compact = blockOf(panelHtml, "proto-compact");
  const wide = blockOf(panelHtml, "proto-wide");

  if (id === "panel-trust") {
    if (compact) failures.push(`${id}: Trust must not have a compact variant`);
    if (!/<pre[\s>]/.test(panelHtml)) failures.push(`${id}: Trust has no example block`);
    continue;
  }

  if (expectedPairs.includes(id) && (!compact || !wide)) {
    failures.push(`${id}: expected both a compact and a wide rendering (compact=${Boolean(compact)}, wide=${Boolean(wide)})`);
    continue;
  }

  if (compact && wide) comparedPairs += 1;

  if (compact) {
    compactBlocks += 1;
    const lines = compact.split("\n");
    for (const [index, line] of lines.entries()) {
      if (line.trim() === "" || line.trimStart().startsWith("//")) continue;
      if (line.length > compactLineLimit) {
        failures.push(
          `${id}: compact line ${index + 1} is ${line.length} chars (max ${compactLineLimit}): ${JSON.stringify(line)}`,
        );
      }
    }
  }

  if (!compact || !wide) continue;

  // Keys is the same notation in both renderings, so it can be compared exactly.
  if (id === "panel-keys") {
    const a = normalise(compact);
    const b = normalise(wide);
    if (a !== b) {
      failures.push(`${id}: compact and wide text differ after normalisation\n    compact: ${a}\n    wide:    ${b}`);
    }
  }

  // The wide block aligns its operators with runs of spaces, so compare facts
  // against text whose whitespace is already collapsed.
  const compactFlat = compact.replace(/\s+/g, " ");
  const wideFlat = wide.replace(/\s+/g, " ");

  for (const fact of REQUIRED[id] ?? []) {
    const inCompact = hasWord(compactFlat, fact) || compactFlat.includes(fact);
    const inWide = hasWord(wideFlat, fact) || wideFlat.includes(fact);
    if (!inCompact) failures.push(`${id}: compact rendering lost "${fact}"`);
    if (!inWide) failures.push(`${id}: wide rendering lost "${fact}"`);
  }
}

for (const id of expectedPairs) {
  if (!panels.has(id)) failures.push(`${id}: panel missing from index.html`);
}

// The Keys page must agree with the normative doc, not only with its own other
// rendering: the AAD line was once wrong in both copies at once.
const protocolDoc = read("docs/PROTOCOL.md").replace(/\s+/g, " ");
for (const spec of [
  "payload := 0x02 ‖ nonce[12] ‖ ciphertext ‖ tag[16]",
  "nonce := u32BE(seq) ‖ salt[8]",
  "AAD := u32BE(seq) ‖ u8(kind)",
]) {
  if (!protocolDoc.includes(spec)) {
    failures.push(`docs/PROTOCOL.md no longer contains ${JSON.stringify(spec)}; update the site pair and this check together`);
  }
}

for (const asset of ["apps/site/public/index.html", "apps/site/public/styles.css", "apps/site/public/main.js", "apps/site/worker/index.js"]) {
  if (!fs.existsSync(path.join(ROOT, asset))) failures.push(`missing asset: ${asset}`);
}

if (failures.length > 0) {
  console.error(`check-site: ${failures.length} problem(s)`);
  for (const failure of failures) console.error(`  - ${failure}`);
  process.exit(1);
}

console.log(
  `check-site: ok (${panels.size} panels, ${comparedPairs} compact/wide pairs, ${compactBlocks} compact blocks ≤ ${compactLineLimit} chars)`,
);
