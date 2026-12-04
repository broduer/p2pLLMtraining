# P2P-AAI (AlphaAI)

**Weave idle machines into one training run.**

P2P-AAI (AlphaAI) is a peer-to-peer system for training and fine-tuning language models across Windows, macOS and
Linux machines. Peers keep the model local, train on their own data shard, and exchange far fewer bytes
than data-parallel training would: it implements **DiLoCo** — many local optimizer steps per round, one
compressed pseudogradient exchange — behind a handshake that authenticates every peer without a
certificate authority, and behind admission and audit rules that make a volunteer swarm hard to poison.

```bash
bun run alphaai id                 # this machine's node id (64 hex)
bun run alphaai run create --data corpus.txt \
  --worker "python -m alphaai_pytorch.cli --model llm-124m" \
  --inner-steps 40 --top-k 0.02 --timeout 90000
bun run alphaai run join <runId> --host <coordinator> --port 7755 \
  --invite <token> --data corpus.txt
bun run alphaai node start         # dashboard on 127.0.0.1, token printed
```

## Names

- **P2P-AAI** is the project; **AlphaAI** is the product and desktop name.
- The workspaces are `@p2p-aai/*`, the CLI is `alphaai`, environment variables are `ALPHAAI_*`,
  and a node's home is `~/.alphaai`.

## What it does

- **DiLoCo training**: `H` inner AdamW/SGD steps per peer, one outer Nesterov-momentum step for the
  swarm. Communication per round is orders of magnitude below per-step all-reduce.
- **Sparse, quantized updates**: top-k coordinate selection, int8 values, and **error feedback** so
  dropped coordinates are delayed, not lost — with the same big-endian format in TypeScript and Python,
  proven by `bun run crosscheck`.
- **Parameter consensus**: every round ends with a canonical int8 hash of the model; peers verify they
  hold the coordinator's weights after applying the broadcast step and `resync` instead of diverging.
- **Real models either way**: a small reference LM in TypeScript (the executable spec, and what the
  three-peer integration test drives) plus a PyTorch decoder-only transformer worker (RMSNorm, RoPE,
  SwiGLU, tied embeddings, LoRA) for real work.
- **No CA, no accounts**: Ed25519 identities, ephemeral X25519 handshake with HKDF session keys,
  AES-256-GCM frames with sequence windows, Ed25519 transcript signatures, per-run pinning.
- **Adversarial peers**: invite tokens bound to one node, model/dataset pinning, cosine-outlier
  rejection, norm z-clamping, reputation with strikes and bans, deterministic spot-check replays.
- **Elastic membership**: join between rounds, stale peers skipped with weights renormalised, quorum
  before every outer step, reconnect with backoff (and permanent refusals not retried).
- **Checkpoints**: content-addressed, sharded, signed, replicated across peers; `run resume`
  restores the coordinator from state + parameters + momentum.
- **A dashboard, not a log file**: loopback HTTP API with a bearer token, live SSE telemetry, round
  history, peer table and contribution ledger.
- **Platforms**: Electron shell + `electron-builder` targets for Windows (NSIS), macOS (DMG/ZIP) and
  Linux (AppImage/deb); the CLI itself is plain Node and runs on all three.

## Repository

```
packages/core      control plane: crypto, protocol, coordinator, peer, checkpoints, dashboard, CLI, tests
packages/pytorch   compute plane: PyTorch transformer worker over a local stdio bridge
apps/desktop       Electron shell and installers for Windows, macOS and Linux
apps/site          the marketing site (static assets + Worker, deployed to Freebuff Sites)
docs/              PROTOCOL, ARCHITECTURE, SECURITY, OPERATIONS, PYTORCH, ROADMAP
PLAN.md            the build plan and feature matrix
```

## Requirements

Node ≥ 22.18 (native TypeScript type stripping) or Bun. The core has no runtime dependencies and
nothing compiles at install time. The PyTorch worker is optional and additive:

```bash
bun install                                    # dev tooling only (typescript, @types/node)
python -m venv .venv && . .venv/bin/activate
pip install -r packages/pytorch/requirements.txt
```

Own a run on one machine, invite peers from the other two — the full walkthrough, including
bandwidth and battery knobs and resume, is in [`docs/OPERATIONS.md`](docs/OPERATIONS.md). Real model
training on a GPU box is in [`docs/PYTORCH.md`](docs/PYTORCH.md).

## Verify

```bash
bun run typecheck          # strict TypeScript over the control plane
bun run test:all           # protocol, crypto, algorithm, aggregation, checkpoints, 3-peer run, resume, PyTorch peer
bun run test:resume        # crash/resume: restored round+version, momentum bytes, peer hash agreement
bun run test:pytest        # the PyTorch package's own pytest suite
bun run test:bridge        # stdio bridge end-to-end against the real Python worker
bun run test:python        # Python selftest: tiny model, loss falls, sparse round-trip
bun run crosscheck         # Python and TypeScript produce the same canonical parameter hash
bun run bench -- --check   # measured sparse-update size and CPU training throughput
bun run desktop:self-test  # headless Electron shell: live daemon, token dashboard, clean stop
bun run alphaai doctor        # devices, memory, policy, paths on this machine
```

The integration test starts three peers over loopback and asserts that one run advances and every
round ends with a single parameter hash across the swarm. The desktop self-test starts the real
daemon, checks the dashboard answers 401 without the token and 200 with it, renders the page in a
hidden window, stops the node through `/api/stop`, and asserts no child process is left behind.
The Windows distribution is proven from the installer, not the checkout:

```powershell
cd apps/desktop
powershell -NoProfile -ExecutionPolicy Bypass -File test/install-smoke.ps1 `
  -Installer "release/P2P-AAI Setup 0.1.0.exe"
```

It silent-installs into a throwaway prefix, runs the installed self-test without system Node,
trains two peers through the installed `resources/core`, and resumes from the installed copy.

Resume is covered by `packages/core/test/resume.test.ts` in that same run: a coordinator and its
peer train a real-size model across two committed versions — a 256-row embedding wider than 65k,
so its parameters exceed the 64 MiB `params.bin` gate — and a fresh daemon resumes it from the
signed checkpoint. The test asserts `params.bin` genuinely never appears, that stopping neither
advances the run nor changes the checkpoint, that the momentum bytes restored are byte-identical,
and that a crash after checkpoint vN with state vN-1 resumes at vN-1 (and a v0 crash resumes at
v0), while a crash with no checkpoint at the state's version is refused.

## Desktop and site

- Installers are built with `cd apps/desktop && bun run dist:win | dist:mac | dist:linux`; CI runs the
  same matrix (`.github/workflows/desktop.yml`), so the macOS/Linux artefacts (`P2P-AAI-*.dmg`,
  `P2P-AAI-*.AppImage`) are built by their own runners, not here. Builds are unsigned until the
  publisher adds signing certificates and notarisation.
- The site lives in `apps/site` (static assets + a Worker that serves them) and is published on
  Freebuff Sites at <https://p2p-aai.freebuff.site>, with
  <https://weft-peer-to-peer-llm-training-un34fe-preview.freebuff.site> as its preview. The hosts
  and the Freebuff Sites project keep the names they were created with (none of them can be renamed
  from here); the page content is the P2P-AAI (AlphaAI) site in `apps/site`. Canonical, OG and
  sitemap URLs come from `apps/site/site.config.json`; move them with
  `bun run site:origin --set-target <preview|production>` (or `--set` for a new origin) and CI
  checks they agree.

## Trust in one line

The coordinator is trusted for **correctness of aggregation**, not for **access to your weights or data**;
peers are untrusted and every update is bounded, checked and audited. Read
[`docs/SECURITY.md`](docs/SECURITY.md) for what is and is not defended, including the honest limits.

## Renamed from Weft

This project used to be called Weft. The rename is visible in these places:

- **Home and environment**: `ALPHAAI_DIR` and `~/.alphaai` are the new names. Every pre-rename
  `WEFT_*` variable (`DIR`, `PORT`, `UI_PORT`, `SEEDS`, `NAME`, `WORKER`, `LOG`, and the desktop's
  `WEFT_NODE`) is still read, with a one-time warning, when the new name is absent; an existing
  `~/.weft` is used when `~/.alphaai` does not exist. The new names win when both exist, so an
  existing identity, trust store, runs and settings survive. Move the old home over when convenient.
- **Desktop identity**: the product and `appId` changed (`Weft` → `P2P-AAI`, `app.weft.desktop` →
  `app.p2paai.desktop`). Windows therefore treats it as a different application: uninstall the old
  Weft build first. Its preferences are copied from the old userData directory on first launch;
  its install directory and shortcut are not migrated.
- **Wire protocol and checkpoints**: the protocol magic and session labels are now `alphaai/1`
  (v1 is frozen at the rename), so a pre-rename node cannot handshake with this one. Checkpoint
  manifests in the pre-rename `weft-checkpoint-v1` format are still read, never written.
- **Site host**: the Freebuff Sites production and preview hosts and the project (still named
  "Weft — peer-to-peer LLM training") keep the names they were created with, because none of them
  can be renamed from here; the site served there is this one.
- **Repository and clone directory**: a clone or remote keeps whatever name it was created with;
  nothing in the build or tests depends on the directory name.

## Status

`v0.1.0` — the control plane, the algorithm and their tests are complete; the PyTorch worker trains
real transformer checkpoints; the desktop shell packages for all three platforms; the site is live at
<https://p2p-aai.freebuff.site>. See [`docs/ROADMAP.md`](docs/ROADMAP.md) for what is explicitly **not** built
yet (WebRTC hole punching, remote checkpoint storage, hierarchical aggregation, a pinned BPE tokenizer,
worker-side audit replay, signed installers). Measured sparse-update and throughput results live in
[`benchmarks/`](benchmarks/README.md) and are rerun by CI.

## License

MIT.
