## What changed

<!-- One paragraph. What is different after this patch, and why. -->

## How it was checked

<!-- The exact commands you ran, and what they printed. If something could not run here, say so. -->

- [ ] `bun run typecheck`
- [ ] `bun run test` (and `bun run test:resume` if state, checkpoints or resume changed)
- [ ] `bun run check:site` (if the site or index.html changed)
- [ ] Python suites (`test:pytest`, `test:bridge`, `crosscheck`) if the worker or wire format changed
- [ ] `bun run docs:build` if `docs/*.md` changed

## Claims and limits

- [ ] No documentation claim was strengthened without a test or measurement behind it.
- [ ] If this adds a capability, `docs/ROADMAP.md` still lists what remains unbuilt.
- [ ] If this changes the wire format, the version decision is stated (v1 is frozen).
- [ ] Both renderings of each protocol example were updated, if one changed.

## Risk

<!-- What could break for an operator, and how would they notice? -->
