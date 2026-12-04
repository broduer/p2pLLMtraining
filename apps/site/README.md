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

## Live sites

| Environment | URL | Publication |
| --- | --- | --- |
| production | **https://p2p-aai.freebuff.site** | published, deployed 2026-12-04 |
| preview | **https://weft-peer-to-peer-llm-training-un34fe-preview.freebuff.site** | published |

The hosts and the Freebuff Sites project keep the names they were first created with — neither a
deployment slug nor a project name can be renamed from here — and they serve this site. The
project is now P2P-AAI (AlphaAI); the page content, title and 404 carry the new name.

Both are Freebuff Sites deployments (`sites_deploy`); publication is checked with `sites_inspect`,
and redeploying after an edit needs a new `requestId`.

## Site origin

`site.config.json.origin` is the one origin used by the canonical link, `og:url`, `og:image`,
`twitter:image` and every `<loc>` in `sitemap.xml`. `site.config.json.targets` names the preview and
production deploy destinations, so the target-gate commands do not carry a second copy of either
host. Move the site with:

```bash
bun run site:origin --set-target production           # stamp a configured target
bun run site:origin --set https://your-domain.example   # stamp a brand-new origin
bun run site:origin --check                            # verify canonical/OG/sitemap agree
```

Editing the config by hand is fine, but then run `bun run site:origin` and commit the rewritten
pages/sitemap. To change a deploy destination, edit `targets` and stamp it with
`bun run site:origin --set-target <name>`. CI proves the committed files agree with the configured origin; it cannot know which
environment you deploy, so a production deploy must additionally check the target origin. The tool
requires a normalised `https` origin with no path, query, port or trailing slash. Paths are stamped
in their final form (`/downloads`, `/docs/protocol`, not redirecting `.html`), and a move is planned
and verified in memory before any file is written.

## Deploy

`site.config.json.targets` maps the deploy destinations. Run the target-aware preflight for the
environment before deploying; `sites_deploy` does not run repository scripts, so a manual deploy
must run it in the same step.

```bash
bun run site:preflight              # files must be stamped for targets.preview
bun run site:preflight:production   # files must be stamped for targets.production
```

The committed pages are stamped for preview. To deploy production, stamp its target and restore
preview before committing:

```bash
bun run site:origin --set-target production
bun run site:preflight:production
# deploy production here
bun run site:origin --set-target preview
bun run site:preflight
```

The deploy manifest is `apps/site/site.manifest.json`. Production is
`site.config.json.targets.production`, the URL in Live sites above. Both preflights compare the
current `origin` to their target before checking files, so preview metadata cannot pass the
production gate. A direct `sites_deploy` can still bypass the preflight; run it first in the same
step as the deploy.

A first deploy to a never-deployed production environment may auto-publish it. If publication is
not approved, check `sites_inspect` immediately and unpublish; do not assume a deploy leaves
production offline.

## Local preview

The deployed host serves clean URLs: `/downloads`, `/privacy`, `/docs/protocol`. A plain file server
serves the `.html` files but not those clean paths, so use the published preview for a faithful
check. For a quick look at the markup, `python -m http.server 4173 --directory apps/site/public`
serves `/` and `/downloads.html`; `/downloads` will 404 there even though it is the canonical URL.

## Hosting analytics

Both Freebuff Sites environments are served by Cloudflare, which may inject its own Web Analytics
beacon into pages it serves to browsers; a plain `curl` fetch does not receive it. That is the
host's request counting, not the node's: `alphaai` itself has no telemetry, and the page's footer
says so rather than claiming the deployment sends nothing.

## Content rules used on this page

Every product claim maps to a module in this repository (`packages/core`, `packages/pytorch`,
`apps/desktop`) and to `docs/PROTOCOL.md` / `docs/SECURITY.md`. Bandwidth and throughput figures on
the home page come from `benchmarks/results.json`, produced by
`python -m alphaai_pytorch.benchmark`; the sparse size is measured and the dense side states its
arithmetic. The dashboard is a static mock marked illustrative. There are no invented customers,
logos or metrics, and download buttons link to honest install notes rather than fake binaries —
v0.1.0 is early access and installers are built from `apps/desktop`.
