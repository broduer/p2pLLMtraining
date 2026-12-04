# P2P-AAI (AlphaAI) site

The marketing site for P2P-AAI, branded AlphaAI. Static, hand-written, no build step, no framework, no npm dependencies,
no external images or fonts, no runtime network requests.

```
public/index.html     the page
public/styles.css     styles
public/main.js        nav, copy buttons, tabs, reveal (progressive enhancement only)
worker/index.js       Worker: serves env.ASSETS.fetch(request), styled 404 for unknown paths
```

## Why a Worker at all

Freebuff Sites deploys Worker code plus static assets. The Worker is the shortest correct one: it
hands every request to the assets binding, so the site is edge-served and can be published without a
server. There is no analytics, no cookie, no backend and no secret.

## Live preview

**https://weft-peer-to-peer-llm-training-un34fe-preview.freebuff.site**

The host and the Freebuff Sites project keep the names they were first created with — neither a
deployment slug nor a project name can be renamed from here — and they serve this site. The
project is now P2P-AAI (AlphaAI); the page content, title and 404 carry the new name.

It is a Freebuff Sites *preview*, deployed with `sites_deploy` and its publication state checked with
`sites_inspect` (`published: true`). Redeploying after an edit needs a new `requestId`.

## Deploy

From the repository root:

```bash
# shell/agent only: create the Sites project once, then deploy this directory
# with manifestPath pointing at a manifest like:
#   {"entrypoint":"worker/index.js","compatibilityDate":"2026-01-01",
#    "modules":[{"name":"worker/index.js","type":"esm","path":"./worker/index.js"}],
#    "assetsDirectory":"./public"}
```

## Local preview

Any static server works. For example:

```bash
python -m http.server 4173 --directory apps/site/public
```

## Hosting analytics

The Freebuff Sites preview is served by Cloudflare, which injects its own Web Analytics beacon into
pages it serves. That is the host's request counting, not the node's: `alphaai` itself has no telemetry,
and the page's footer says so rather than claiming the deployment sends nothing.

## Content rules used on this page

Every product claim maps to a module in this repository (`packages/core`, `packages/pytorch`,
`apps/desktop`) and to `docs/PROTOCOL.md` / `docs/SECURITY.md`. Numbers about bandwidth are
labelled illustrative arithmetic and show their assumptions. The dashboard is a static mock marked
illustrative. There are no invented customers, benchmarks, logos or metrics, and download buttons
link to honest install notes rather than fake binaries — v0.1.0 is early access and installers are
built from `apps/desktop`.
