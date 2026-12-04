#!/usr/bin/env node
/**
 * Build the static documentation pages for apps/site.
 *
 *   node tools/build-docs.mjs
 *
 * Reads docs/*.md, renders them with marked (GFM tables and fences), adds
 * stable heading ids, rewrites links between markdown files to their HTML
 * slugs, and writes apps/site/public/docs/<slug>.html plus an index.
 *
 * The output is committed, so the deployed site stays a static asset bundle
 * with no build step at deploy time. Re-run this after editing docs/.
 */

import { readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { marked } from "marked";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const outDir = join(root, "apps", "site", "public", "docs");

const DOCS = [
  {
    file: "PROTOCOL.md",
    slug: "protocol",
    title: "Wire protocol v1",
    description:
      "Framing, handshake, AEAD frames, keys, invites and round messages — the frozen v1 contract between any two nodes.",
  },
  {
    file: "SECURITY.md",
    slug: "security",
    title: "Security model",
    description:
      "The threat model: what is defended, by which mechanism, and the limits this project states honestly.",
  },
  {
    file: "ARCHITECTURE.md",
    slug: "architecture",
    title: "Architecture",
    description:
      "The control plane and the compute plane, module by module, and exactly where run state lives on disk.",
  },
  {
    file: "OPERATIONS.md",
    slug: "operations",
    title: "Operations",
    description:
      "Install, own a run, invite peers, tune bandwidth and battery policy, checkpoint, resume and troubleshoot.",
  },
  {
    file: "PYTORCH.md",
    slug: "pytorch",
    title: "PyTorch worker",
    description:
      "The compute plane: decoder-only transformer, LoRA, sparse int8 updates, the stdio bridge and real training.",
  },
  {
    file: "ROADMAP.md",
    slug: "roadmap",
    title: "Roadmap",
    description:
      "What v0.1.0 implements and verifies, and what is explicitly not built yet — kept falsifiable.",
  },
];

const slugs = new Map(
  DOCS.map((doc) => [doc.file.replace(/\.md$/i, "").toLowerCase(), doc.slug]),
);

/** Rewrite links between markdown files to the generated HTML pages. */
const unresolved = new Set();
function rewriteLinks(html) {
  return html.replace(/href="([^"]+)"/g, (match, href) => {
    if (/^(?:[a-z]+:|\/|#)/i.test(href)) return match;
    const [path, hash = ""] = href.split("#");
    const base = path.replace(/^\.\//, "").replace(/^.*\//, "").replace(/\.md$/i, "").toLowerCase();
    const slug = slugs.get(base);
    if (!slug) {
      if (/\.md$/i.test(path)) unresolved.add(href);
      return match;
    }
    return `href="${slug}.html${hash ? `#${hash}` : ""}"`;
  });
}

/** Wrap tables so a wide one scrolls inside its own box, never the page. */
function wrapTables(html) {
  return html
    .replace(
      /<table>/g,
      '<div class="table-scroll" tabindex="0" role="region" aria-label="Table, scrollable"><table>',
    )
    .replace(/<\/table>/g, "</table></div>");
}

const decode = (text) =>
  text
    .replace(/<[^>]+>/g, "")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&nbsp;/g, " ");

const slugify = (text) =>
  decode(text)
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "") || "section";

/** marked does not emit heading ids; add stable, unique ones. */
function addHeadingIds(html) {
  const seen = new Map();
  return html.replace(/<h([2-6])>([\s\S]*?)<\/h\1>/g, (match, level, inner) => {
    const base = slugify(inner);
    const count = seen.get(base) ?? 0;
    seen.set(base, count + 1);
    const id = count === 0 ? base : `${base}-${count + 1}`;
    return `<h${level} id="${id}">${inner}</h${level}>`;
  });
}

const escapeHtml = (text) =>
  String(text)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");

function page({ title, description, heading, extraClass = "", body }) {
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>${escapeHtml(title)} — P2P-AAI (AlphaAI)</title>
<meta name="description" content="${escapeHtml(description)}" />
<meta name="theme-color" content="#08090b" />
<meta name="color-scheme" content="dark" />
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' fill='%2308090b'/%3E%3Cpath d='M4 9h24M4 16h24M4 23h24M9 4v24M16 4v24M23 4v24' stroke='%23d8ff5f' stroke-width='1.4' opacity='.85'/%3E%3C/svg%3E" />
<link rel="stylesheet" href="../styles.css" />
<link rel="stylesheet" href="../docs.css" />
</head>
<body class="doc-page">
<a class="skip" href="#main">Skip to content</a>

<header class="doc-head">
  <div class="doc-head-inner">
    <a class="doc-brand" href="../" aria-label="AlphaAI home">AlphaAI</a>
    <nav class="doc-nav" aria-label="Documentation">
      <a href="../">Home</a>
      <a href="./">Docs</a>
      <a href="../downloads.html">Downloads</a>
    </nav>
  </div>
</header>

<main id="main" class="doc ${extraClass}">
${heading ? heading : ""}${body}
</main>

<footer class="doc-foot">
  <div class="doc-foot-inner">
    <p>P2P-AAI (AlphaAI) · MIT · rendered from <code>docs/</code></p>
    <nav aria-label="Footer">
      <a href="./">All docs</a>
      <a href="../">Home</a>
      <a href="../downloads.html">Downloads</a>
    </nav>
  </div>
</footer>
</body>
</html>
`;
}

mkdirSync(outDir, { recursive: true });

const written = [];
for (const doc of DOCS) {
  const source = readFileSync(join(root, "docs", doc.file), "utf8");
  let html = marked.parse(source, { gfm: true, breaks: false });
  html = rewriteLinks(html);
  html = wrapTables(html);
  html = addHeadingIds(html);

  const file = join(outDir, `${doc.slug}.html`);
  writeFileSync(
    file,
    page({
      title: doc.title,
      description: doc.description,
      body: html,
    }),
    "utf8",
  );
  written.push(`${doc.slug}.html`);
}

const indexItems = DOCS.map(
  (doc) => `      <li>
        <a href="${doc.slug}.html">
          <strong>${escapeHtml(doc.title)}</strong>
          <span>${escapeHtml(doc.description)}</span>
        </a>
      </li>`,
).join("\n");

const indexBody = `  <p class="doc-kicker">Documentation</p>
  <h1>The contract, the threats, the machine room</h1>
  <p class="doc-lede">These pages are rendered from the Markdown in <code>docs/</code> at the root of
  the repository, so the site and the source cannot disagree. Everything under v0.1.0 is
  implemented and covered by a test or a verification command; everything next is labelled.</p>
  <ul class="doc-list">
${indexItems}
  </ul>
  <p class="doc-note">Prefer plain text? Every page exists as Markdown in
  <code>docs/</code>; these pages are shipped as static HTML, so the deployed site needs no
  build step.</p>`;

writeFileSync(
  join(outDir, "index.html"),
  page({
    title: "Documentation",
    description:
      "P2P-AAI (AlphaAI) documentation: wire protocol, security model, architecture, operations, PyTorch worker and roadmap.",
    extraClass: "doc-index",
    body: indexBody,
  }),
  "utf8",
);
written.push("index.html");

console.log(`build-docs: wrote ${written.length} files to apps/site/public/docs`);
console.log(`  ${written.join(", ")}`);
console.log(`  marked ${JSON.parse(readFileSync(join(root, "node_modules", "marked", "package.json"), "utf8")).version}`);
if (unresolved.size > 0) {
  console.warn(`build-docs: could not rewrite ${unresolved.size} markdown link(s):`);
  for (const link of unresolved) console.warn(`  ${link}`);
  process.exitCode = 1;
} else {
  console.log("build-docs: every relative markdown link was rewritten");
}
