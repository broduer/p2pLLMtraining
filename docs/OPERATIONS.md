# Operations

## 1. Install from source

```bash
git clone https://github.com/broduer/p2pLLMtraining.git && cd p2pLLMtraining
bun install                       # typescript + @types/node, dev only
node packages/core/src/cli.ts doctor
```

Requirements: Node ≥ 22.18 (native TypeScript type stripping), or Bun. There are no native
modules, so nothing compiles at install time. The PyTorch worker is optional (see `docs/PYTORCH.md`).

The clone directory and the remote keep whatever name they were created with; the project is now
P2P-AAI (AlphaAI). See README → *Renamed from Weft* for the pre-rename environment variables,
home and wire names that still work (or deliberately do not).

Set `ALPHAAI_DIR` to keep identity, runs and checkpoints somewhere else (default `~/.alphaai`).

## 2. Own a run (the coordinator)

On the machine that will coordinate:

```bash
node packages/core/src/cli.ts run create --data corpus.txt \
  --inner-steps 40 --top-k 0.02 --batch-size 8 \
  --timeout 90000 --checkpoint-every 10 --eval-every 5
```

Stdout gives the port and a dashboard URL with a one-time token:

```
alphaai run listening on 127.0.0.1:7755
alphaai ui listening on http://127.0.0.1:7756/?token=…
```

The coordinator must be reachable by its peers: forward the port, or run it on a machine with a
public address. The dashboard is loopback only and needs the token.

## 3. Invite peers

An invite is bound to one node identity, so the peer prints its id first:

```bash
# on the peer
node packages/core/src/cli.ts id
# 5cba…e2   (64 hex characters)
```

```bash
# on the coordinator
node packages/core/src/cli.ts run invite <runId> --node <peer node id>
# or from the dashboard's "Invite a node" form
```

Send the token over a channel you trust. It expires (7 days by default) and is useless for any other
node id. Prefer invites over an open run: an open run still requires an invite secret unless you add
proof-of-work admission explicitly.

## 4. Join as a peer

```bash
node packages/core/src/cli.ts run join <runId> \
  --host <coordinator host> --port 7755 \
  --invite <token> \
  --data corpus.txt                          # the same corpus, byte-identical
```

The peer reads only its own byte range. Check the corpus hash first if you want certainty:

```bash
node -e "const {createHash}=require('node:crypto');const fs=require('node:fs');console.log(createHash('sha256').update(fs.readFileSync('corpus.txt')).digest('hex'))"
```

A peer that points at a different corpus is refused with `dataset_mismatch` instead of training on
the wrong data.

## 5. What the operator sees

The dashboard shows the round, version, loss, evaluation loss, the peer table (shard, samples,
reputation), the last rounds with accepted and rejected updates, and the contribution ledger. The
same data is in `GET /api/status`:

```bash
curl -s -H "authorization: Bearer $TOKEN" http://127.0.0.1:7756/api/status | head -40
```

Logs are JSON lines on stderr and in `~/.alphaai/runs/<runId>/run.log`.

## 6. Policy knobs

| knob | effect |
|---|---|
| `--bandwidth 8Mbit` | token-bucket cap shared by the node's connections |
| `--max-memory 4GB` | refuse to train when free memory is below the floor |
| `--no-battery-pause` | keep training on battery (default: pause) |
| `--no-restart` | do not restart a crashed Python worker |
| `--worker "python -m alphaai_pytorch.cli …"` | train with PyTorch instead of the reference model |
| `--port 0 --ui-port 0` | any free port (useful on a laptop or in a test) |
| `node.pauseOnBattery`, `node.onlyIdle` | config-file equivalents |

Config lives in `~/.alphaai/config.json`; the file is merged over defaults and the environment
(`ALPHAAI_PORT`, `ALPHAAI_UI_PORT`, `ALPHAAI_SEEDS`, `ALPHAAI_NAME`, `ALPHAAI_WORKER`, `ALPHAAI_LOG`, `ALPHAAI_DIR`).
The pre-rename names are also read, with a one-time warning, whenever the new name is unset:
`WEFT_DIR`, `WEFT_PORT`, `WEFT_UI_PORT`, `WEFT_SEEDS`, `WEFT_NAME`, `WEFT_WORKER`, `WEFT_LOG`, and
the desktop's `WEFT_NODE`. An existing `~/.weft` is used when `~/.alphaai` does not exist.

## 7. Checkpoints and resume

Every `checkpointEvery` rounds the coordinator writes a signed, sharded checkpoint to
`~/.alphaai/runs/<runId>/checkpoints/<version>/`. Peers offer to host a random subset of the shards and
serve them on request, so a coordinator that lost a shard can still recover it.

```bash
alphaai checkpoint list <runId>
alphaai run status <runId>       # round, version, peers, from the store
alphaai run resume <runId>       # restart the coordinator from its parameters + momentum
```

Resume reloads the fp32 parameters and the outer momentum and prints the round and version it
restored, so the next round continues from the same point instead of restarting the schedule.
A resume refuses a torn checkpoint: a run whose saved parameters do not match the hash in
its saved state, or a run past its first round whose momentum file went missing, fails
loudly instead of continuing on a half-restored model. A run stopped before its first
round has no momentum yet and resumes at version 0. A model too large for `params.bin`
resumes from the signed checkpoint that matches its state's version, and refuses a crash
that fell between two checkpoints rather than resuming older weights.

`run.reference.hidden` and `run.reference.embed` size that reference model (defaults 32 and 8;
CLI flags `--reference-hidden` and `--reference-embed`). A model above `PARAMS_FILE_LIMIT`
(64 MiB) never writes `params.bin`; it checkpoints every committed version regardless of
`checkpointEvery`, and a joining peer receives its snapshot in 8 MiB chunks under the same
64 MiB frame ceiling. Stopping aborts an open round instead of advancing it, so the checkpoint
a clean stop saves is the last committed version. Resume loads the checkpoint at the version
`state.json` names, not the newest checkpoint, and recovers the matching previous momentum
generation when the payload landed but the state commit did not; it never pairs old state with
newer momentum.

`packages/core/test/resume.test.ts` (`bun run test:resume`, part of
`test:all`) covers this end to end with a real-size model (a 256-row embedding above 65k
wide, so its parameters exceed the 64 MiB gate without slow attention) across two committed
versions: no `params.bin` on disk, a clean stop that does not advance the version, restored
round and version, unchanged momentum bytes, checkpoint/state hash agreement, a crash after
checkpoint/momentum vN with state vN-1 that resumes at vN-1, a crash at v0, the
between-checkpoints refusal, and a truncated momentum file that must be rejected. After
a crash the peers notice the dropped connection and reconnect with backoff, then resync against the
restored version. After a clean stop they received `bye` and exited, so rejoin them with fresh
invites for the same run id; the coordinator takes them back with their history and the version
keeps counting up.

## 8. Stopping

`Ctrl+C` (or `SIGTERM`) stops a node: the coordinator writes its state, parameters and momentum,
tells the peers `bye`, and the dashboard closes; each peer keeps its local copy and exits. A peer
that dies without a `bye` is marked stale, the round still closes on the deadline or when the
remaining peers report, and a later rejoin is admitted again with its history intact.

## 9. Troubleshooting

| symptom | likely cause |
|---|---|
| `bad_invite` | token expired, wrong run, or minted for a different node id |
| `dataset_mismatch` | different corpus file (compare the SHA-256) |
| `spec_mismatch` | different model preset (the run pins one spec) |
| `unknown_peer` | key changed for a known node id, or the node is banned |
| rounds stall | every peer is paused (battery, memory floor) or the coordinator is alone |
| a peer is banned | three rejected updates or a failed spot-check |
| dashboard refuses | wrong or missing token; it is loopback-only |
