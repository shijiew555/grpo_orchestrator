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

  Sim  time  : 0.514s
  Real time  : 856.8 min  (51407s)
  Throughput : 14.9 rollouts/min
  Optimizer  : recorded=12800/12800  all_backwarded=True
  Updates    : 50/50
────────────────────────────────────────────────────
[train_async]

  Sim  time  : 0.312s
  Real time  : 520.4 min  (31221s)
  Throughput : 24.6 rollouts/min
  Optimizer  : recorded=12800/12800  all_backwarded=True
  Updates    : 50/50
────────────────────────────────────────────────────
  Speedup: 1.65x faster than baseline
====================================================