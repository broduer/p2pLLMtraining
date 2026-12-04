import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";

const TOOL = path.join(import.meta.dirname, "site-origin.mjs");
const SITE = path.join(import.meta.dirname, "..", "apps", "site");
const SOURCE_CONFIG = JSON.parse(fs.readFileSync(path.join(SITE, "site.config.json"), "utf8"));
const CONFIGURED = SOURCE_CONFIG.origin;
const PREVIEW_TARGET = SOURCE_CONFIG.targets.preview;
const PRODUCTION_TARGET = SOURCE_CONFIG.targets.production;

function fixture(t) {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "site-origin-"));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  fs.mkdirSync(path.join(root, "apps", "site"), { recursive: true });
  fs.cpSync(path.join(SITE, "public"), path.join(root, "apps", "site", "public"), { recursive: true });
  fs.copyFileSync(path.join(SITE, "site.config.json"), path.join(root, "apps", "site", "site.config.json"));
  return root;
}

function run(root, ...args) {
  return spawnSync(process.execPath, [TOOL, ...args], {
    encoding: "utf8",
    env: { ...process.env, SITE_ROOT: root },
  });
}

function read(root, relative) {
  return fs.readFileSync(path.join(root, "apps", "site", relative), "utf8");
}

test("site origin: move, verify, reject stale config, and refuse a duplicate tag without writing", (t) => {
  const root = fixture(t);
  const configFile = path.join(root, "apps", "site", "site.config.json");

  let result = run(root, "--set", "https://example.org");
  assert.equal(result.status, 0, result.stderr);
  assert.match(read(root, "public/index.html"), /<link rel="canonical" href="https:\/\/example\.org\/"/);
  assert.match(read(root, "public/downloads.html"), /href="https:\/\/example\.org\/downloads"/);
  assert.match(read(root, "public/sitemap.xml"), /<loc>https:\/\/example\.org\/downloads<\/loc>/);
  assert.doesNotMatch(read(root, "public/sitemap.xml"), /\.html<\/loc>/);
  assert.equal(run(root, "--check").status, 0);
  assert.equal(run(root, "--check", "--expect", "https://example.org").status, 0);
  assert.equal(run(root, "--check", "--target", "preview").status, 1);
  result = run(root, "--check", "--expect", "https://other.example");
  assert.equal(result.status, 1);
  assert.match(result.stderr, /configured origin is https:\/\/example\.org, but this target expects/);

  const extraFile = path.join(root, "apps", "site", "public", "extra.html");
  fs.writeFileSync(extraFile, '<link rel="canonical" href="https://wrong.example/extra" />\n');
  result = run(root, "--check");
  assert.equal(result.status, 1);
  assert.match(result.stderr, /extra\.html: canonical uses https:\/\/wrong\.example, expected https:\/\/example\.org/);
  fs.rmSync(extraFile);

  const sitemapFile = path.join(root, "apps", "site", "public", "sitemap.xml");
  const sitemap = read(root, "public/sitemap.xml");
  fs.writeFileSync(sitemapFile, sitemap.replace("https://example.org/downloads<", "https://example.org/downloads.html<"));
  result = run(root, "--check");
  assert.equal(result.status, 1);
  assert.match(result.stderr, /which redirects/);
  fs.writeFileSync(sitemapFile, sitemap);

  const downloadsFile = path.join(root, "apps", "site", "public", "downloads.html");
  fs.renameSync(downloadsFile, `${downloadsFile}.off`);
  result = run(root, "--check");
  assert.equal(result.status, 1);
  assert.match(result.stderr, /missing downloads.html/);
  fs.renameSync(`${downloadsFile}.off`, downloadsFile);

  for (const args of [["--chek"], ["--check", "stray"], ["--check", "--check"], ["--set", "https://example.org", "extra"]]) {
    assert.equal(run(root, ...args).status, 2, args.join(" "));
  }
  assert.equal(run(root, "--check", "--expect", "http://example.org").status, 2);
  assert.equal(run(root, "--check", "--target", "staging").status, 2);
  assert.equal(run(root, "--set-target", "staging").status, 2);

  const targets = JSON.parse(fs.readFileSync(configFile, "utf8")).targets;
  fs.writeFileSync(configFile, `${JSON.stringify({ origin: "https://wrong.example", targets }, null, 2)}\n`);
  result = run(root, "--check");
  assert.equal(result.status, 1);
  assert.match(result.stderr, /expected "https:\/\/wrong\.example\//);

  assert.equal(run(root, "--set", "https://example.org").status, 0);
  const originalDownloads = read(root, "public/downloads.html");
  const duplicated = originalDownloads.replace(
    "</head>",
    '<link rel="canonical" href="https://duplicate.example/downloads" />\n</head>',
  );
  fs.writeFileSync(downloadsFile, duplicated);
  const configBefore = fs.readFileSync(configFile, "utf8");

  result = run(root, "--set", "https://other.example");
  assert.equal(result.status, 1);
  assert.match(result.stderr, /canonical appears 2 times/);
  assert.equal(fs.readFileSync(configFile, "utf8"), configBefore);
  assert.equal(fs.readFileSync(downloadsFile, "utf8"), duplicated);

  result = run(root, "--set", "http://example.org");
  assert.equal(result.status, 2);
  assert.match(result.stderr, /must use https/);
  assert.equal(fs.readFileSync(configFile, "utf8"), configBefore);
  assert.equal(run(root, "--check").status, 1);

  fs.writeFileSync(downloadsFile, originalDownloads);
  assert.equal(run(root, "--set-target", "production").status, 0);
  assert.equal(run(root, "--check", "--target", "production").status, 0);
  assert.ok(read(root, "public/downloads.html").includes(`${PRODUCTION_TARGET}/downloads`));
  assert.equal(run(root, "--set-target", "preview").status, 0);
  assert.equal(run(root, "--check", "--target", "preview").status, 0);
  assert.equal(JSON.parse(fs.readFileSync(configFile, "utf8")).origin, PREVIEW_TARGET);
  assert.equal(run(root, "--check").status, 0);
});
