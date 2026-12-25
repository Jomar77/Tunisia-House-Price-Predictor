# PLAN.md

Work for the next `/yolo` run, top to bottom. One commit per item, tests first, tick the item when its acceptance line holds. Each item is an open issue; read it before starting.

## Next

- [ ] #15 Add a model gate to CI
  - Tests first: one deliberately broken fixture artifact per gate (export parity, a non-positive price, a price that falls as area grows, a median error worse than `artifacts/metrics.json`), each failing its gate.
  - Then add the gate as a CI step that runs against the committed artifacts.
  - Acceptance: full suite passes, and each broken fixture fails CI.

- [ ] #21 Show the estimate as a range with clear out-of-range messages
  - Needs a frontend test runner first (a new dependency: ask Jom).
  - Acceptance: the result card shows the range from #45 and a plain message when the inputs are outside the training data.

## Waiting on Jom

- #2 Decide currency, model family and whether age stays.
- #11 TabPFN v2 offline test (needs PyTorch, a new dependency).
- #14 Publish the model and a model card on Hugging Face (his account).
