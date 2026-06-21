## Baselin & Async Test Result

```bash
====================================================
  GRPO simulation
────────────────────────────────────────────────────
  GPUs         : 4 × 64 slots
  Batches      : 50
  Batch size   : 256 rollouts/step
  Rollouts     : 12800
====================================================
────────────────────────────────────────────────────
[train_baseline]

  Sim  time  : 1.559s
  Real time  : 2598.2 min  (155889s)
  Throughput : 4.9 rollouts/min
  Optimizer  : recorded=12800/12800  all_backwarded=True
  Updates    : 50/50
────────────────────────────────────────────────────
[train_async]

  Sim  time  : 0.564s
  Real time  : 939.8 min  (56388s)
  Throughput : 13.6 rollouts/min
  Optimizer  : recorded=12800/12800  all_backwarded=True
  Updates    : 50/50
────────────────────────────────────────────────────
  Speedup: 2.76x faster than baseline
====================================================
```

