## Phase 1 test result:

```bash
====================================================
  GRPO simulation
  GPUs         : 4 × 64 slots
  Batches      : 50
  Batch size   : 256 rollouts/step
  Rollouts     : 12800
====================================================
────────────────────────────────────────────────────
[train_baseline]

  Sim  time  : 1.483s
  Real time  : 2472.0 min  (148317s)
  Throughput : 5.2 rollouts/min
  Optimizer  : recorded=12800/12800  all_backwarded=True
  Updates    : 50/50
────────────────────────────────────────────────────
[train_async]

  Sim  time  : 2.286s
  Real time  : 3809.2 min  (228553s)
  Throughput : 3.4 rollouts/min
  Optimizer  : recorded=12800/12800  all_backwarded=True
  Updates    : 50/50
────────────────────────────────────────────────────
  Speedup: 0.65x faster than baseline
====================================================
```