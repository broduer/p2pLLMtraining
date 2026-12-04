#!/usr/bin/env node
/**
 * One origin for every absolute URL the site publishes about itself.
 *
 * `apps/site/site.config.json` owns the origin. This tool stamps it into the
 * canonical, Open Graph and Twitter tags and into sitemap.xml, then checks that
 * the committed files still agree with it. CI runs `--check`, so committed
 * files cannot drift from the configured origin; the environment preflights add
 * a target check for preview and production.
 *
 * Paths are stamped in their final form: the deployed host serves extensionless
 * URLs and 307-redirects `*.html`, so a canonical must not point at a redirect.
 *
 *   node tools/site-origin.mjs                 # apply the configured origin
 *   node tools/site-origin.mjs --check         # fail if anything is stale
 *   node tools/site-origin.mjs --set https://example.com
 *
 * `--set` validates everything, plans every rewrite in memory, verifies the
 * planned files, and only then writes. A failed move cannot leave a half-stamped
 * site behind: the config is written last and any write error restores backups.
 */
import fs from "node:fs";
import path from "node:path";

// SITE_ROOT is a test hook; production always uses the repository next to this tool.
const ROOT = path.resolve(process.env.SITE_ROOT ?? path.join(import.meta.dirname, ".."));
const PUBLIC = path.join(ROOT, "apps/site/public");
const CONFIG = path.join(ROOT, "apps/site/site.config.json");
let failures = [];

const PAGES = [
  {
    file: "index.html",
    canonical: "/",
    ogUrl: "/",
    ogImage: "/og.jpg",
    twitterImage: "/og.jpg",
  },
  { file: "downloads.html", canonical: "/downloads" },
  { file: "privacy.html", canonical: "/privacy" },
];

const REQUIRED_SITEMAP_PATHS = ["/", "/downloads", "/privacy", "/docs/"];

const TAG_PREFIX = {
  canonical: '<link rel="canonical" href="',
  "og:url": '<meta property="og:url" content="',
  "og:image": '<meta property="og:image" content="',
  "twitter:image": '<meta name="twitter:image" content="',
};

function invalid(message) {
  console.error(`site-origin: ${message}`);
  process.exit(2);
}

/** `*.html` is a redirect on the deployed host; canonical signals use the final path. */
function canonicalPath(pathname) {
  if (pathname.endsWith("/index.html")) return pathname.slice(0, -"index.html".length);
  if (pathname.endsWith(".html")) return pathname.slice(0, -5);
  return pathname;
}

/** The file that serves a final URL on a plain static server. */
function fileForPath(pathname) {
  if (pathname === "/") return "index.html";
  if (pathname.endsWith("/")) return `${pathname.slice(1)}index.html`;
  return pathname.includes(".") ? pathname.slice(1) : `${pathname.slice(1)}.html`;
}

function normaliseOrigin(raw) {
  let url;
  try {
    url = new URL(String(raw));
  } catch {
    invalid(`not a URL: ${JSON.stringify(raw)}`);
  }
  if (url.protocol !== "https:") invalid("the site origin must use https");
  if (url.username || url.password || url.port) invalid("the site origin must not carry credentials or a port");
  if (url.pathname !== "/" || url.search || url.hash) invalid("the site origin must not have a path, query or fragment");
  return url.origin;
}

const USAGE = "usage: site-origin.mjs [--check] [--target preview|production] [--expect ORIGIN] | --set ORIGIN | --set-target preview|production";

function parseArguments(args) {
  if (args.length === 0) return {};
  if (args[0] === "--set" || args[0] === "--set-target") {
    if (args.length !== 2 || !args[1]) invalid(USAGE);
    return args[0] === "--set" ? { setValue: args[1] } : { setTarget: args[1] };
  }

  const parsed = { checkOnly: true, target: null, expect: null };
  let sawCheck = false;
  for (let i = 0; i < args.length; i += 1) {
    if (args[i] === "--check") {
      if (sawCheck) invalid("--check appears twice");
      sawCheck = true;
    } else if (args[i] === "--target") {
      if (parsed.target !== null) invalid("--target appears twice");
      const value = args[i + 1];
      if (!value) invalid("--target needs preview or production");
      parsed.target = value;
      i += 1;
    } else if (args[i] === "--expect") {
      if (parsed.expect !== null) invalid("--expect appears twice");
      const value = args[i + 1];
      if (!value) invalid("--expect needs an origin, for example https://p2paai.dev");
      parsed.expect = value;
      i += 1;
    } else {
      invalid(`unknown argument ${JSON.stringify(args[i])}; ${USAGE}`);
    }
  }
  if (parsed.target !== null && parsed.expect !== null) invalid("choose --target or --expect, not both");
  if (!sawCheck && parsed.target === null && parsed.expect === null) invalid(USAGE);
  return parsed;
}

function readConfig() {
  let parsed;
  try {
    parsed = JSON.parse(fs.readFileSync(CONFIG, "utf8"));
  } catch (error) {
    invalid(`cannot read ${path.relative(ROOT, CONFIG)}: ${error.message}`);
  }
  if (typeof parsed.origin !== "string") invalid("site.config.json needs a string `origin`");
  const origin = normaliseOrigin(parsed.origin);
  if (parsed.origin !== origin) {
    invalid(`site.config.json origin should be normalised to ${JSON.stringify(origin)}`);
  }
  if (!parsed.targets || typeof parsed.targets !== "object" || Array.isArray(parsed.targets)) {
    invalid("site.config.json needs a `targets` object");
  }
  const targets = {};
  for (const [name, value] of Object.entries(parsed.targets)) {
    if (typeof value !== "string") invalid(`site.config.json target ${name} must be a string`);
    const target = normaliseOrigin(value);
    if (value !== target) invalid(`site.config.json target ${name} should be normalised to ${JSON.stringify(target)}`);
    targets[name] = target;
  }
  if (Object.keys(targets).length === 0) invalid("site.config.json needs at least one target");
  return { origin, targets };
}

function writeConfig(origin, targets) {
  fs.writeFileSync(CONFIG, `${JSON.stringify({ origin, targets }, null, 2)}\n`);
}

function expectedTags(page, origin) {
  const tags = [
    { label: "canonical", value: `${origin}${page.canonical}` },
  ];
  if (page.ogUrl) tags.push({ label: "og:url", value: `${origin}${page.ogUrl}` });
  if (page.ogImage) tags.push({ label: "og:image", value: `${origin}${page.ogImage}` });
  if (page.twitterImage) tags.push({ label: "twitter:image", value: `${origin}${page.twitterImage}` });
  return tags.map((tag) => ({
    ...tag,
    pattern: new RegExp(`<${tag.label === "canonical" ? "link" : "meta"} (?:rel|property|name)="${tag.label}" (?:href|content)="([^"]*)"`),
    prefix: TAG_PREFIX[tag.label],
  }));
}

function stampHtml(html, page, origin) {
  let out = html;
  for (const tag of expectedTags(page, origin)) {
    out = out.replace(tag.pattern, `${tag.prefix}${tag.value}"`);
  }
  return out;
}

function stampSitemap(xml, origin) {
  return xml.replace(/<loc>([^<]*)<\/loc>/g, (match, value) => {
    try {
      const url = new URL(value);
      return `<loc>${origin}${canonicalPath(url.pathname)}</loc>`;
    } catch {
      failures.push(`sitemap contains an invalid URL: ${JSON.stringify(value)}`);
      return match;
    }
  });
}

function checkPage(page, origin, html = null) {
  const file = path.join(PUBLIC, page.file);
  if (!html && !fs.existsSync(file)) {
    failures.push(`missing ${page.file}`);
    return;
  }
  const source = html ?? fs.readFileSync(file, "utf8");
  for (const tag of expectedTags(page, origin)) {
    const matches = [...source.matchAll(new RegExp(tag.pattern.source, "g"))];
    if (matches.length === 0) failures.push(`${page.file}: missing ${tag.label}`);
    else if (matches.length > 1) failures.push(`${page.file}: ${tag.label} appears ${matches.length} times`);
    else if (matches[0][1] !== tag.value) {
      failures.push(
        `${page.file}: ${tag.label} is ${JSON.stringify(matches[0][1])}, expected ${JSON.stringify(tag.value)}`,
      );
    }
  }
  if (page.ogImage && !fs.existsSync(path.join(PUBLIC, page.ogImage.slice(1)))) {
    failures.push(`${page.file}: ${page.ogImage} does not exist`);
  }
}

function checkSitemap(origin, xml = null) {
  const file = path.join(PUBLIC, "sitemap.xml");
  if (!xml && !fs.existsSync(file)) {
    failures.push("missing sitemap.xml");
    return;
  }
  const source = xml ?? fs.readFileSync(file, "utf8");
  const locs = [...source.matchAll(/<loc>([^<]*)<\/loc>/g)].map((match) => match[1]);
  if (locs.length === 0) failures.push("sitemap.xml has no <loc> entries");

  const seen = new Set();
  for (const loc of locs) {
    let url;
    try {
      url = new URL(loc);
    } catch {
      failures.push(`sitemap.xml has an invalid URL: ${JSON.stringify(loc)}`);
      continue;
    }
    if (url.origin !== origin) {
      failures.push(`sitemap.xml uses ${url.origin}, expected ${origin}`);
    }
    if (url.search || url.hash) {
      failures.push(`sitemap.xml lists ${url.pathname} with a query or fragment`);
    }
    const finalPath = canonicalPath(url.pathname);
    if (finalPath !== url.pathname) {
      failures.push(`sitemap.xml lists ${url.pathname}, which redirects; use ${finalPath}`);
    }
    if (seen.has(finalPath)) failures.push(`sitemap.xml lists ${finalPath} twice`);
    seen.add(finalPath);

    const relative = fileForPath(finalPath);
    if (!fs.existsSync(path.join(PUBLIC, relative))) {
      failures.push(`sitemap.xml lists ${finalPath}, but ${relative} does not exist`);
    }
  }
  for (const required of REQUIRED_SITEMAP_PATHS) {
    if (!seen.has(required)) failures.push(`sitemap.xml is missing ${required}`);
  }
}

function plan(origin) {
  const outputs = [];
  for (const page of PAGES) {
    const file = path.join(PUBLIC, page.file);
    if (!fs.existsSync(file)) {
      failures.push(`missing ${page.file}`);
      continue;
    }
    const before = fs.readFileSync(file, "utf8");
    const after = stampHtml(before, page, origin);
    if (after !== before) outputs.push({ file, after });
  }
  const sitemapFile = path.join(PUBLIC, "sitemap.xml");
  if (fs.existsSync(sitemapFile)) {
    const before = fs.readFileSync(sitemapFile, "utf8");
    const after = stampSitemap(before, origin);
    if (after !== before) outputs.push({ file: sitemapFile, after });
  } else {
    failures.push("missing sitemap.xml");
  }
  return outputs;
}

function htmlFiles(directory, found = []) {
  for (const entry of fs.readdirSync(directory, { withFileTypes: true })) {
    const file = path.join(directory, entry.name);
    if (entry.isDirectory()) htmlFiles(file, found);
    else if (entry.name.endsWith(".html")) found.push(file);
  }
  return found;
}

/** Catch a hardcoded canonical/OG origin on a page not listed in PAGES. */
function checkForeignMetadata(origin, planned) {
  const patterns = [
    { label: "canonical", pattern: /<link rel="canonical" href="([^"]*)"/g },
    { label: "og:url", pattern: /<meta property="og:url" content="([^"]*)"/g },
    { label: "og:image", pattern: /<meta property="og:image" content="([^"]*)"/g },
    { label: "twitter:image", pattern: /<meta name="twitter:image" content="([^"]*)"/g },
  ];
  for (const file of htmlFiles(PUBLIC)) {
    const html = planned.get(file) ?? fs.readFileSync(file, "utf8");
    const relative = path.relative(PUBLIC, file);
    for (const { label, pattern } of patterns) {
      for (const match of html.matchAll(pattern)) {
        try {
          const url = new URL(match[1]);
          if (url.origin !== origin) {
            failures.push(`${relative}: ${label} uses ${url.origin}, expected ${origin}`);
          }
        } catch {
          failures.push(`${relative}: ${label} is not an absolute URL: ${JSON.stringify(match[1])}`);
        }
      }
    }
  }
}

function verify(origin, planned = new Map()) {
  failures = [];
  for (const page of PAGES) checkPage(page, origin, planned.get(path.join(PUBLIC, page.file)) ?? null);
  checkSitemap(origin, planned.get(path.join(PUBLIC, "sitemap.xml")) ?? null);
  checkForeignMetadata(origin, planned);
  return failures;
}

function report(origin, problems) {
  console.error(`site-origin: ${problems.length} problem(s) for ${origin}`);
  for (const problem of problems) console.error(`  - ${problem}`);
  console.error("  run `node tools/site-origin.mjs` to restamp the configured origin");
  return 1;
}

function main(argv) {
  const { checkOnly, expect, setValue, setTarget, target } = parseArguments(argv.slice(2));
  const config = readConfig();
  let origin;
  if (setTarget) {
    if (!config.targets[setTarget]) invalid(`unknown target ${JSON.stringify(setTarget)}`);
    origin = config.targets[setTarget];
  } else {
    origin = setValue ? normaliseOrigin(setValue) : config.origin;
  }

  let expected = null;
  if (target) {
    if (!config.targets[target]) invalid(`unknown target ${JSON.stringify(target)}`);
    expected = config.targets[target];
  } else if (expect) {
    expected = normaliseOrigin(expect);
  }
  if (expected && origin !== expected) {
    console.error(`site-origin: configured origin is ${origin}, but this target expects ${expected}`);
    console.error(
      target
        ? `  stamp the target first: node tools/site-origin.mjs --set-target ${target}`
        : `  stamp the target first: node tools/site-origin.mjs --set ${expected}`,
    );
    return 1;
  }

  if (checkOnly) {
    const problems = verify(origin);
    if (problems.length > 0) return report(origin, problems);
    console.log(`site-origin: ok (${origin})${target ? ` for target ${target}` : expect ? ` for ${expect}` : ""}`);
    return 0;
  }

  const outputs = plan(origin);
  const planned = new Map(outputs.map((output) => [output.file, output.after]));
  const problems = verify(origin, planned);
  if (problems.length > 0 || failures.length > 0) {
    return report(origin, [...new Set([...problems, ...failures])]);
  }

  const backupFiles = outputs.map((output) => output.file);
  if (setValue || setTarget) backupFiles.push(CONFIG);
  const backups = new Map(backupFiles.map((file) => [file, fs.readFileSync(file)]));

  try {
    for (const output of outputs) fs.writeFileSync(output.file, output.after);
    if (setValue || setTarget) writeConfig(origin, config.targets);
  } catch (error) {
    for (const [file, contents] of backups) fs.writeFileSync(file, contents);
    console.error(`site-origin: write failed and was rolled back: ${error.message}`);
    return 1;
  }

  console.log(
    `site-origin: ${outputs.length === 0 ? "already current" : `updated ${outputs.length} file(s)`} (${origin})`,
  );
  return 0;
}

process.exitCode = main(process.argv);
