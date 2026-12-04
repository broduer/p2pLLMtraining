# Security policy

This file is about **reporting a vulnerability**. The protocol's threat model — what is defended, by
which mechanism, and what is explicitly not — lives in [docs/SECURITY.md](../docs/SECURITY.md).

## Supported versions

`0.1.x` is the current line and receives fixes. There are no older supported branches yet; pre-rename
Weft builds cannot handshake with `alphaai/1` and are not supported.

## Reporting a vulnerability

Use GitHub's private vulnerability reporting:
<https://github.com/broduer/p2pLLMtraining/security/advisories/new>

Please do **not** open a public issue, pull request or discussion for a suspected vulnerability, and do
not include private keys, invite tokens, run secrets or corpus data in a report. A short proof of
concept and the affected version are enough to start.

## What to expect

- An acknowledgement within a few days.
- A triage decision with reasoning: accepted, needs more information, or out of scope with a pointer to
  the threat model.
- Credit in the advisory if you want it.

## In scope

- The handshake, framing, AEAD use, replay windows and key derivation (`packages/core/src/crypto.ts`,
  `protocol.ts`).
- Admission, invite handling and per-run pinning.
- Update validation, robust aggregation, reputation and spot-checks.
- Checkpoint signing, sharding and resume.
- The loopback dashboard's bearer token and origin checks.
- The desktop shell's process handling and the site's Worker headers.

## Out of scope, by design

- A coordinated majority biasing the robust mean, or a dishonest run owner who holds that majority.
  This is stated in `docs/SECURITY.md` and in the site's trust section; it is a known limit, not a bug.
- Denial of service by a peer that simply refuses to work; the protocol bounds work and bans repeat
  offenders, but a volunteer network cannot make a hostile volunteer useful.
- Anything that requires the operator's machine to already be compromised.

Reports that a documentation claim overstates the implementation are welcome as ordinary issues — the
project treats those as correctness bugs.
