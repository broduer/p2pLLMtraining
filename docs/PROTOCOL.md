# P2P-AAI (AlphaAI) wire protocol v1 (frozen at the rename)

This is the contract between any two P2P-AAI (AlphaAI) nodes. The magic, session labels and
checkpoint format changed in the Weft → P2P-AAI rename (`weft/1` → `alphaai/1`), so a pre-rename
node cannot handshake with this one; the version is frozen from here on. The TypeScript implementation in
`packages/core/src` is normative; the Python worker never speaks this protocol (it uses the
local stdio bridge, see `docs/PYTORCH.md`).

## 1. Transport

* Stream: TCP, default listen port `7755` (`node.listenPort`). The dashboard listens on
  `7756` on loopback and is **not** part of this protocol.
* No TLS. Authentication and encryption are provided by the handshake (§2). Run AlphaAI inside a
  tunnel only for traffic hiding, never as a substitute for authentication.
* Frame ceiling `MAX_FRAME = 64 MiB`, and a much smaller `HANDSHAKE_MAX` for the first two
  messages. The `params.bin` gate is `PARAMS_FILE_LIMIT = 64 MiB`; a larger model uses
  chunked snapshots (`SNAPSHOT_CHUNK = 8 MiB`, `MAX_SNAPSHOT_BYTES = 2 GiB`) and checkpoints.
* Every integer in every binary format is **big-endian**.

## 2. Handshake (plaintext, then keyed)

Binary fields are base64 of 32 raw bytes. `eph` is an ephemeral X25519 key, `stat` the static
X25519 key, `ed` the Ed25519 signing key, `nonce` at least 16 random bytes.

1. Client → server (unsealed, kind 0):

```json
{"t":"hello","v":"alphaai/1","eph":E_c,"stat":S_c,"ed":ed_c,"nonce":N_c,"purpose":"join|peers|relay"}
```

2. Server → client (unsealed, kind 0):

```json
{"t":"hello_ack","v":"alphaai/1","eph":E_s,"stat":S_s,"ed":ed_s,"nonce":N_s,"purpose":"join|peers|relay"}
```

3. Both derive:

```
T       = "alphaai/1" ‖ E_c ‖ E_s ‖ S_c ‖ S_s ‖ ed_c ‖ ed_s ‖ N_c ‖ N_s       (raw bytes)
shared  = X25519(eph_private_own, eph_public_peer)
salt    = SHA-256(T)
session = HKDF-SHA256(ikm = shared, salt, info = "alphaai session v1", L = 32)
c2s     = HKDF-SHA256(ikm = session, salt, info = "alphaai c2s v1", L = 32)
s2c     = HKDF-SHA256(ikm = session, salt, info = "alphaai s2c v1", L = 32)
peerNodeId = hex(SHA-256(ed_peer))
```

The client seals with `c2s` and opens with `s2c`; the server is the mirror image. Separate
directional keys are what make reflection impossible — no direction byte is needed in the AAD.

4. Client → server (sealed):

```json
{"t":"auth","transcriptSig":"<b64 Ed25519(ed_c_priv, T)>","nodeId":"<client node id>","ts":1700000000000}
```

5. Server → client (sealed):

```json
{"t":"auth_ok","transcriptSig":"<b64 Ed25519(ed_s_priv, T)>","nodeId":"<server node id>","ts":1700000000000}
```

The client verifies the server's signature against the expected `ed_s` — the pinned key for that
node id, or the first key seen (trust on first use) — and refuses `unknown_peer` if a pinned key
changed or the node is banned. The server performs the mirror check on the client. A refused
handshake receives a sealed `{"t":"error","code":...,"message":...}` (or an unsealed
`bad_handshake` frame before keys exist) and the socket is closed.

Handshake frames are always **unsealed** and always kind 0. A handshake payload starting with
`0x02`, or a handshake in kind 1, is refused with `bad_handshake`.

## 3. Framing and sealing

```
frame  := u32BE(len) ‖ u8(kind) ‖ payload          (1 ≤ len ≤ MAX_FRAME)
kind 0 := UTF-8 JSON (handshake, or a sealed payload starting 0x02)
kind 1 := u32BE(headerLen) ‖ UTF-8 JSON header ‖ raw blob
```

Sealed payload:

```
payload := 0x02 ‖ nonce[12] ‖ ciphertext ‖ tag[16]         (at least 30 bytes)
nonce   := u32BE(seq) ‖ salt[8]                              (one random salt per direction)
AAD     := u32BE(seq) ‖ u8(kind)                             (5 bytes)
```

`seq` starts at 0 and increases by exactly one for every sealed frame in a direction. A receiver
rejects any frame whose `seq` is not strictly greater than the last accepted one (`replay`), any
frame whose GCM tag does not verify (`bad_frame`), and any frame shorter than the minimum. A
malformed length prefix, an unknown `kind`, or a blob body whose declared header length is
inconsistent is also `bad_frame`. In kind 1 the header is the message; the raw blob is the payload
named by the header.

## 4. Trust store and pinning

`~/.alphaai/trust.json` maps `nodeId → {ed, x, firstSeen, lastSeen, runs, banned, strikes}`.

* First contact with an unknown `nodeId` records the key (trust on first use). A later connection
  that presents a different key for the same `nodeId` is refused (`unknown_peer`).
* A run manifest pins `nodeId → ed` for its peer set. While pinned, an unknown or changed key is
  refused even on first contact.

## 5. Messages

Every message is a JSON object with a `t` field. `header` fields listed as *blob* arrive as
`sendBlob`/`onBlob` (kind 1) instead of plain JSON.

### 5.1 Peer → coordinator

| `t` | fields |
|---|---|
| `join` | `runId`, `invite`, `peerName`, `specHash` (empty from a joining peer: the run pins its `spec` in `join_ok`; a non-empty hash must match the run's), `datasetHashes:string[]`, `caps:{cpu:number, gpu?:string, ramMB:number}`, `nonce` (b64 of 16 random bytes) |
| `heartbeat` | `round`, `progress`, `loader:"worker"|"reference"` |
| `peers_request` | — |
| `params_request` | — |
| `resync` | `reason` |
| `update` (blob) | `round`, `baseVersion`, `peerIndex`, `numel`, `k`, `format:"sparse-int8-topk-v1"`, `stats:{loss, tokens, samples, steps, timeMs, checksum}` |
| `eval_report` | `loss`, `samples` |
| `spotcheck_result` | `challenge`, `report:{checksum, norm, gradient?}`, `norm` |
| `shard_get` | `hash` |
| `bye` | `reason` |
| `error` | `code`, `message`, `fatal` |

### 5.2 Coordinator → peer

| `t` | fields |
|---|---|
| `join_ok` (+ snapshot blob) | `runId`, `peerIndex`, `config`, `round`, `paramsVersion`, `paramsHash`, `peers:[{nodeId, index, name, reputation}]`, `shard:{start,end}`, `corpusBytes`, `spec` |
| `join_err` | `code`, `message` |
| `params_snapshot` (blob) | `format:"fp32"`, `version`, `numel`, `tensors:[{name, shape, offset, bytes}]`, `paramsHash` |
| `params_snapshot_start` | `format:"fp32"`, `version`, `numel`, `tensors:[{name, shape, offset, bytes}]`, `bytes`, `chunkBytes`, `paramsHash` |
| `params_snapshot_chunk` (blob) | `index`, `offset`, `bytes` |
| `round_start` | `round`, `baseVersion`, `paramsHash`, `deadlineMs`, `seed`, `config` |

A snapshot larger than `MAX_FRAME` is sent as one `params_snapshot_start` followed by
`params_snapshot_chunk` blobs of at most 8 MiB each. The peer checks every index, offset and
length against the declared `bytes`, fills one buffer, and adopts it only after it hashes to
`paramsHash` — a chunked snapshot is byte-for-byte the same fp32 snapshot, so a model larger
than one frame joins without raising the frame ceiling.

A joining peer adopts the run's `spec` from `join_ok`. A reference peer rebuilds its model from
that spec before it decodes the snapshot (any context length the run pinned works, not just the
placeholder's); a PyTorch worker already built the run's model and pins the spec for its snapshot
and update decoding.
| `round_result` (blob, absent when no update was accepted) | `round`, `version`, `paramsHash`, `accepted:[peerIndex]`, `rejected:[{index, reason}]`, `stats:{medianLoss, updates, broadcast}`, `format`, `numel`, `k` |
| `heartbeat_ok` | `round`, `state` |
| `peers_list` | `peers:[{nodeId, index, name, reputation}]` |
| `eval_request` | `version`, `seed`, `round`, `maxSamples` |
| `spotcheck_request` | `challenge` |
| `checkpoint_announce` | `runId`, `version`, `manifest`, `shards:[{hash, size}]` |
| `shard_data` (blob) | `hash`, `version` |
| `bye` | `reason` |
| `error` | `code`, `message`, `fatal` |

An unsolicited kind 1 blob, or a header whose `t` does not match the expected blob type, is
dropped (or answered with a non-fatal `error`).

The assigned `shard` in `join_ok` is the peer's byte range `[start, end)` of the corpus for this
round. Shards are recomputed when the active peer set changes, and the coordinator sends the peer a
new `round_start` whose `config` carries the range for the reference trainer.

## 6. Sparse pseudogradient format (`sparse-int8-topk-v1`)

All big-endian:

```
per tensor, in canonical spec order:
    u32BE(count)                 0 ≤ count ≤ tensor size
    u32BE  indices[count]        strictly increasing, < tensor size
    i8     values[count]         int8, dequantized as value * scale
    f32BE  scale                 Math.fround(max(1e-12, maxAbs(kept) / 127))
```

* `numel` in the header is the model's total element count; a receiver checks coverage.
* Ties at the top-k threshold are taken in canonical index order until `k` is reached; an
  all-zero tensor sends one zero-valued index or none.
* A receiver rejects `count > size`, out-of-range or non-increasing indices, non-finite or negative
  scale, and trailing bytes.
* Error feedback: the sender keeps `residual = delta − decoded(delta)` and adds it to the next
  round's pseudogradient before sparsifying, so dropped coordinates are delayed, not lost.

## 7. Canonical parameter hash

```
paramsHash = hex(SHA-256(
  SHA-256(utf8(String(params.length))) ‖
  for each tensor in canonical order:
      SHA-256(utf8(`${name}|${shape.join("x")}|${data.length}`)) ‖
      int8 bytes of q, where scale = max(1e-12, maxAbs/127), q[i] = clamp(round(data[i]/scale), ±127)
))
```

Two nodes agree on parameters iff this hash matches. Snapshots sent to a joining peer use the
lossless fp32 form, in one frame or in chunks; checkpoints use the canonical int8 form.

## 8. Round lifecycle

1. The coordinator opens round `r` with `θ_r`, `paramsHash_r`, a seed and a deadline, and sends
   `round_start` to every active peer.
2. Each peer runs `innerSteps` local optimizer steps from `θ_r` on its own shard and sends
   `update` with the pseudogradient **`Δ = θ_start − θ_local`** (the coordinator *subtracts* it),
   top-k sparsified, int8 quantized, with error feedback.
3. At the deadline (or when every active peer has submitted — the quorum decides whether the round
   may step, never whether it closes early), the coordinator:
   * rejects updates with a wrong `round`/`baseVersion` (`round_closed`), wrong `numel`/layout,
     non-finite or oversized data (`quota`/`bad_frame`) and counts a strike;
   * computes a robust mean (sample-weighted, cosine-outlier rejected, norm z-clamped);
   * applies the Nesterov outer step `v = μv + g`, `θ ← θ − η(g + μv)`;
   * recomputes `paramsHash`, and broadcasts `round_result` with the outer step
     `U = θ_{r+1} − θ_r` as a sparse delta;
   * updates reputation, the contribution ledger and the checkpoint schedule.
4. A peer with no worker applies `θ_r + U` and checks the resulting `paramsHash`; a mismatch is a
   `resync` request. A peer **with** a worker hands `U` to the worker (`apply_delta`), which applies
   it to its round-start weights, and the peer compares the worker's `paramsHash` instead.
5. If no update is accepted, the coordinator still broadcasts a `round_result` with `accepted: []`
   and no blob, and the version does not change.

## 9. Reconnection

Peers reconnect with exponential backoff (1 s doubling, capped at 60 s) and re-run the handshake. A
peer that missed round boundaries asks for `params_snapshot` (or asks the worker for a snapshot) and
resyncs; a chunked snapshot restarts from the beginning, so a partial transfer is never adopted.
A **permanent** refusal (`join_err`, a pinned key mismatch, a ban) is not retried: the peer
reports it and stops attempting, instead of hammering the coordinator with a token that cannot work.
A peer may lag at most `staleness` rounds before it must retrain from the current parameters.

## 10. Error codes

| code | meaning |
|---|---|
| `bad_handshake` | version, frame kind, key or transcript signature failure |
| `bad_invite` | the run id does not match, or the invite token is malformed, expired or wrong |
| `unknown_peer` | banned for this run, or the pinned identity key changed |
| `spec_mismatch` | the model description does not match the run's spec |
| `dataset_mismatch` | the corpus is not the one this run pins |
| `replay` | a sealed frame's sequence number did not advance |
| `bad_frame` | framing, length, JSON, blob or authentication failure |
| `round_closed` | an update or spot-check answer arrived after its round closed |
| `quota` | the update exceeded `maxUpdateBytes` |
| `internal` | an unexpected handler failure (the connection may stay open) |

## 11. Deliberately not in v1

WebRTC/hole punching, remote checkpoint storage, hierarchical aggregation, a trained BPE tokenizer
in the manifest, and spot-check replay for PyTorch workers. Each is listed in `docs/ROADMAP.md`.
