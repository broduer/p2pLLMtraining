# @p2p-aai/core

The control plane of **P2P-AAI (AlphaAI)**: DiLoCo rounds, the `alphaai` CLI, the
handshake and AEAD framing, invite admission, robust aggregation, reputation,
sharded checkpoints and the loopback dashboard.

This package is the compiled JavaScript build of `packages/core`. The repository is
<https://github.com/broduer/p2pLLMtraining>.

> **Status:** prepared for publication, not on npm yet. The `npx` commands below work once
> the first release is published; until then run the CLI from a clone with
> `node packages/core/src/cli.ts …`.

## Requirements

Node ≥ 22.18 (or Bun). No native modules and no compile step at install time.

## CLI

```bash
npx @p2p-aai/core --help
npx @p2p-aai/core id            # this machine's node id (64 hex)
npx @p2p-aai/core doctor        # devices, memory, policy, paths
npx @p2p-aai/core node start    # dashboard on 127.0.0.1, token printed
```

A run is owned by one coordinator and joined by peers:

```bash
npx @p2p-aai/core run create --data corpus.txt --inner-steps 40 --top-k 0.02
npx @p2p-aai/core run invite <runId> --node <peer node id>
npx @p2p-aai/core run join <runId> --host <coordinator> --port 7755 \
  --invite <token> --data corpus.txt
```

See [`docs/OPERATIONS.md`](https://github.com/broduer/p2pLLMtraining/blob/main/docs/OPERATIONS.md)
for the full operator walkthrough and
[`docs/PROTOCOL.md`](https://github.com/broduer/p2pLLMtraining/blob/main/docs/PROTOCOL.md)
for the wire protocol.

## Library

```js
import { Daemon } from "@p2p-aai/core";
```

The published build ships JavaScript only; TypeScript declarations are not emitted
yet, so type-aware editors see `any` for this package. Types and sources live in
`packages/core/src` in the repository.

## Build (from the repository)

```bash
cd packages/core
npm run build        # tsc -p tsconfig.build.json → dist/
npm pack --dry-run   # dist/, README.md and LICENSE only
```

Source imports carry `.ts` extensions and are rewritten to `.js` at build time
(`rewriteRelativeImportExtensions`), which is why the published entry points are
compiled JavaScript rather than TypeScript.

## License

MIT.
