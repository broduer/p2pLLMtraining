# Security model

Threats are listed with the mechanism that answers them and where it lives.
`docs/PROTOCOL.md` is normative for the wire format.

## 1. Who is trusted

| party | trusted for | not trusted for |
|---|---|---|
| coordinator (run owner) | correct aggregation, honest round schedule, admission decisions | reading a peer's data shard or its raw gradients; its weights are public to the run |
| peers | executing the protocol correctly | anything — updates are bounded, scored and spot-checked |
| seed/relay nodes | relaying frames, echoing peer lists | content: frames are end-to-end encrypted and authenticated |

A coordinator can still push a wrong *global model*: the aggregation is deterministic and every peer can
recompute it from its own inputs plus the broadcast delta, so misbehaviour is detectable after one round
by peers. It cannot read data a peer never sends.

## 2. Handshake and link security

* **Forward secrecy** — ephemeral X25519 per connection; long-term static keys are only used for the
  trust store, never to derive session keys, so a stolen static key cannot decrypt past sessions.
* **Endpoint authentication** — Ed25519 signature over the full handshake transcript `T` (both ephemeral
  keys, both static keys, both signing keys, both nonces, version string). A MITM that swaps any byte
  yields a different `T` and a failing signature.
* **Key separation** — HKDF with distinct `info` strings (`session`, `c2s`, `s2c`), so the seal and open
  keys differ and an encrypted frame cannot be reflected back to its sender.
* **Replay and reorder** — 32-bit sequence in every nonce and in the AAD; receivers reject any frame
  whose sequence does not advance. Handshake nonces are 128-bit random and bound into `T`, so a
  recorded handshake cannot be replayed against a fresh one.
* **Downgrade** — the version string is inside `T` and the signature; there is exactly one version.
* **Truncation / smuggling** — explicit `u32BE` lengths with a 64 MiB ceiling and a strict decoder; a
  single connection carries one stream, so length confusion has no second interpretation.
* **Resource exhaustion** — connection caps per node and per remote address, per-frame ceilings, and
  a handshake timeout; handshakes are cheap but bounded.

There is no TLS and no CA in this design. That is deliberate: certificate distribution would become the
weakest link for volunteer peers. If you want tunnel-level hiding, run AlphaAI over WireGuard or a tunnel;
do not treat that as authentication.

## 3. Admission and identity

* `nodeId = hex(SHA-256(ed25519 public key))`. Peers are admitted by an **invite token**:
  `runId + "." + expiresAt.toString(36) + "." + base64url(HMAC-SHA-256(runSecret, runId + "|" + nodeId + "|" + expiresAt))`, where `runSecret` is a 32-byte run secret that only the coordinator keeps. The token is **bound to one node id**, so a leaked token is useless to anyone else, and it expires (7 days by default).
* Tokens expire, and joins after expiry are refused with `bad_invite`.
* The run manifest pins `nodeId → ed25519` for the whole peer set and the model spec hash, plus the
  dataset hashes. A pinned key that changes mid-run is refused; a spec or dataset hash mismatch is
  refused before a single sample is trained.
* **Trust on first use** for unpinned runs. A second different key for the same `nodeId` is refused
  outright.
* Optional admission cost: `run.verification.powBits` (default 0 = off) requires a nonce whose
  `SHA-256(nodeId + "|" + runId + "|" + nonce)` has at least `bits` leading zero bits. Cheap Sybil
  resistance for open runs that hand out invites widely.

## 4. Poisoned or Sybil updates

The coordinator accepts an update only if all of these hold; otherwise it is rejected with a reason in
`round_result.rejected`, counted as a strike, and the round proceeds without it:

1. `round` and `baseVersion` match the open round, and the peer is a member in `active` state.
2. The header's `numel` and `tensors` match the model spec exactly; indices are strictly increasing,
   in range and unique per tensor.
3. All dequantized values are finite and `|value| ≤ 4 × (maxAbs of the local delta + ε)` — a bound that
   rejects a peer returning a huge step while allowing legitimately large early-round steps.
4. Payload size is within `maxUpdateBytes`, and the sparse fraction within `max(k, 0.5)` of `numel`.
5. Cosine agreement with the robust median pseudogradient is ≥ `cosineThreshold` (default 0.2), and the
   norm is within `normZClamp` (default 6) robust z-scores of the median norm.
6. The peer's reputation is above the ban threshold and it has no active strikes (3 strikes → ban for the
   run; bans persist in `reputation.json`).

That is defence in depth: shape checks reject malformed and obviously hostile updates cheaply, the bound
rejects huge steps, cosine/norm statistics reject coordinated poisoning, reputation and bans make repeated
offence costly, and spot-checks catch a peer that lies about the *loss* it reports. None of these rely on
knowing the peer. Note the honest limitation: a *coordinated majority* of peers can still bias the robust
mean; with `quorumPct` at 0.5 the swarm commits when half the active peers agree, so run admission and
invite distribution are part of the trust model, not an afterthought.

## 5. Spot-check recomputation (verification.spotCheckPct)

With probability `spotCheckPct` per peer per round the coordinator asks that peer to reproduce the
round it just reported. The challenge is deterministic (`runSeed`, round, peer index), and the peer
replays its exact inner loop from the recorded round-start parameters, optimizer snapshot and error
feedback residual. It answers with the checksum of the sparse update that replay produces, and the
coordinator compares that to the checksum the peer sent with its update.

This catches the realistic failures: a peer that crashed or skipped the round cannot answer at all, a
peer whose update and replay disagree is inconsistent with its own work, and a peer that fabricates a
pseudogradient without running the loop cannot produce a matching replay cheaply. It does **not** prove
the work was honest against a determined liar who trains correctly and then sends a poisoned update —
that is what the cosine, norm and consensus checks are for. Be honest about the limit: verification
raises the cost of lying; it does not make lying impossible.

## 6. Checkpoint integrity

Checkpoint shards are content-addressed (`sha256`), manifests are signed by the coordinator's Ed25519 key
and pinned into the run, and each manifest lists the holders of every shard. Resume verifies every shard
against its hash before loading, and peers serve shards by hash only — so a peer cannot substitute a
differently-trained model as a checkpoint.

## 7. Denial of service

Per-node connection limit, per-remote-address limit, handshake deadline, frame ceiling, bandwidth token
bucket, and a per-peer round timeout. Peers are free to leave and reconnect; the swarm never blocks a
round on a single peer.

## 8. What is deliberately out of scope

* Hiding which model or dataset a run trains — run manifests are visible to members, by design.
* Protecting a peer's *local* data from the machine it runs on. AlphaAI never exfiltrates it, but the
  operator of that machine sees what its own disk sees.
* Byzantine fault tolerance for the coordinator itself. If the run owner is dishonest and holds a majority
  of peers, it can steer the run — see §4. Run manifests, deterministic aggregation and checkpoint
  hashes make that *detectable*; they do not make it *impossible*.
