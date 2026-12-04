# Contributing to P2P-AAI (AlphaAI)

Thanks for taking the time. This project is small enough that a careful patch is worth more than a large
one, and it makes claims in public, so the checks below are not optional.

## Setup

```bash
git clone https://github.com/broduer/p2pLLMtraining.git
cd p2pLLMtraining
bun install
node packages/core/src/cli.ts doctor
```

Node ≥ 22.18 is required (native TypeScript type stripping). The PyTorch worker is optional:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r packages/pytorch/requirements.txt
```

## What must pass before a pull request

```bash
bun run typecheck     # strict TypeScript over the control plane
bun run test          # unit, integration, desktop preferences
bun run test:resume   # crash and resume
bun run check:site    # protocol examples, compact width, required assets
```

If your change touches Python or the wire format, also run `bun run test:pytest`, `bun run test:bridge`
and `bun run crosscheck` (Python and TypeScript must produce the same canonical hash). If it touches the
site, run `bun run docs:build` when `docs/*.md` changed, run `bun run check:origin` if you touched
metadata, and look at the page at 320 px and 1440 px.

CI runs the same commands on Linux, plus the Python suites on a CPU torch wheel. macOS and Windows
packaging lives in `.github/workflows/desktop.yml`.

## Rules that keep the claims honest

- **Do not soften a limitation to make a page or a README sound better.** The docs list what is not
  built; keep that list current when you build something.
- **Protocol changes need a version decision.** `alphaai/1` is frozen. A wire change is a new version,
  not an edit to the existing handshake.
- **The two renderings of each protocol example must agree.** `check-site` enforces the facts and the
  34-character no-wrap limit; if you edit an example, edit both copies in `apps/site/public/index.html`.
- **No secrets in the repository.** Keys, tokens, certificates and `.env` files stay out; there is no
  build step that needs one.

## Style

- TypeScript: strict, no runtime dependencies in `packages/core`, Node built-ins only. Prefer explicit
  types at module boundaries and plain functions over classes where either would do.
- Python: stdlib plus torch/numpy; no new dependency without a reason in the pull request.
- Site: hand-written HTML/CSS/JS, no framework, no webfonts. Progressive enhancement: the page must
  work without `main.js`.
- Commits: one logical change per commit, subject in the imperative mood. Explain *why* in the body.

## Pull requests

- Say what changed, why, and what you ran. If something could not be run on your machine, say so
  instead of implying it passed.
- Keep unrelated reformatting out of a functional change.
- For a security issue, do not open a pull request or a public issue: follow [SECURITY](.github/SECURITY.md).
- Be decent in review. Technical disagreement is fine; contempt is not.

## License

By contributing you agree that your contribution is licensed under the MIT license in [LICENSE](LICENSE).
