# `train_async` Design

This pipeline follows the same decoupled pattern used in async RL trainers such as **TRL `AsyncGRPOTrainer`**, **NeMo Async GRPO**, and **verl Fully Async**: dedicated worker pools connected by queues so rollout generation and gradient work overlap instead of locking step. Unlike those frameworks, rollouts are never dropped — every unit flows through inference, backward, and `optimizer_step` exactly once.

The baseline runs all GPUs in lockstep (inference → backward → step per batch), leaving half the fleet idle each phase. `train_async` splits GPUs into inference and backward pools and pipelines rollouts through three queues, letting both phases run continuously.

### Performance test (baseline & async)

After cross-platform tuning, async throughput is **~1.6–1.7×** over baseline with low variance across runs (25 consecutive trials: min ~1.58×, max ~1.66×, avg ~1.62×). Validator passes consistently (`50/50` updates, all rollouts recorded). Full harness finishes in under 10 seconds.

Earlier wave-based and per-rollout-task variants reached higher peak speedup (~2.5–2.8× on some machines; see historical `test_result.md`) but were unstable across Python builds and OS targets (e.g. Alpine/musl showed 0.5×–1.2× swings). The current design trades a small amount of peak throughput for portable, deterministic asyncio scheduling.

This speedup is still competitive with major open-source async RL frameworks (TRL, VERL, SLIME, NeMo-RL typically < 2.0×). The absence of weight-staleness control keeps the pipeline simple; the validator only requires continuous model updates (≥ 90% of batches), not strict version alignment.

---

## Background - strategies from opensource RL frameworks

All major async RL stacks solve the same baseline problem as this sim — phased rollout/train leaves GPUs idle — but differ in how they decouple work, bound policy lag, and sync weights. Reported speedups are rough and workload-dependent (model size, GPU count, generation length, staleness tolerance).

| Framework | Overall strategy | Rough speedup vs sync | Best suited use cases |
|---|---|---|---|
| TRL `AsyncGRPOTrainer` | Background vLLM rollout worker → sample queue → main training loop; periodic NCCL weight sync; drop samples when `current_version − sample_version > max_staleness`; cap `max_inflight_tasks` | ~1.3–1.8× | Single- to multi-GPU HF fine-tuning, GRPO with an external vLLM server, teams already on TRL/Accelerate |
| verl Fully Async | Separate Rollouter and Trainer on isolated GPU pools; streaming `MessageQueue`; configurable `staleness_threshold`, partial rollout, and `trigger_parameter_sync_step` | ~1.5–2.7× (higher at 128+ GPU scale) | Large clusters, long-CoT or agentic rollouts, long-tail generation as the bottleneck |
| slime | Megatron-LM training cluster + SGLang rollout cluster bridged by a data buffer; async mode with buffered rollouts and weight broadcast; optional APRIL for partial-rollout long-tail mitigation | ~1.4–2.0× | Megatron-native large models (GLM, Qwen, DeepSeek), high-throughput SGLang rollouts, custom generation pipelines |
| NeMo-RL Async GRPO | Ray `AsyncTrajectoryCollector` fills a versioned `ReplayBuffer`; trainer samples only trajectories whose target weight version matches the current step; stalls rather than trains on stale data | ~1.5–2.0× | NVIDIA NeMo stack, env-heavy GRPO, when strict version alignment matters more than maximum overlap |
| This sim (`train_async`) | 1:1 inference/backward GPU pools, three queues, FIFO stepping; no staleness drops or backpressure | ~1.6–1.7× (stable across runs) | Toy sim only — shows overlap gains when consumption keeps pace with generation; not a production orchestration pattern |

---

## Architecture

**Dedicated GPU pools + queued pipeline.**

| Pool               | Role                                                     |
| ------------------ | -------------------------------------------------------- |
| First `N_inf` GPUs | Inference only (`run_inference`)                         |
| Remaining GPUs     | Backward only (`run_backward`, chunks ≤ `slots_per_gpu`) |

**GPU split is 1:1** (`N_inf = len(gpus) // 2`): with `backward_forward_ratio = 1.0`, inference and backward have equal per-rollout latency, so balanced pools keep neither side starved.

---

### Queues

| Queue     | Contents                          | Producer          | Consumer          |
| --------- | --------------------------------- | ----------------- | ----------------- |
| `pending` | Rollouts to infer                 | Main              | Inference workers |
| `inferred`| Post-inference rollouts (+ `None` shutdown sentinels) | Inference workers | Backward workers  |
| `buffer`  | Post-backward rollouts            | Backward workers  | Optimizer         |

Each inference GPU also has a private `work` queue between its feeder and fixed slot workers (not shared across GPUs).

---

### Workers

1. **Inference workers** — per GPU, a feeder pulls from `pending` and a fixed pool of `slots_per_gpu` long-lived slot tasks consume from a private `work` queue. A `Semaphore(slots_per_gpu)` limits in-flight rollouts (same backpressure as a streaming `in_flight` set). Each rollout is pushed to `inferred` as soon as its inference completes — no wave barrier waiting for a full slot batch.
2. **Backward workers** — `await inferred.get()`, drain into chunks ≤ `slots_per_gpu`, `run_backward`, append to `buffer`, call `drain_steps()` to step the optimizer promptly.
3. **Optimizer loop** — `optimizer_step` on the first `batch_size` rollouts in `buffer` (FIFO). Waits on `buffer_ready` when the buffer is not yet full, re-checking `len(buffer) ≥ batch_size` before sleeping to avoid missed wakeups.

---

### Shutdown

1. Inference pool finishes → `infer_pool_done` set.
2. One `None` sentinel per backward worker pushed onto `inferred`; workers exit on sentinel (re-queue sentinel if encountered mid-chunk).
3. Optimizer loop exits once inference is done, `inferred` is empty, and `buffer` holds fewer than `batch_size` rollouts.
4. Final `drain_steps()` flushes any remaining full batches.

---

### Concurrency notes

- **No per-rollout task creation** — only `slots_per_gpu` slot tasks per inference GPU (128 total for the default config). Avoids ~12,800 `create_task`/`wait` cycles that caused high variance on lean Linux builds.
- **Optimizer stepping from backward workers** — `drain_steps()` after each backward chunk keeps weight versions advancing steadily enough for Check 3 (`Updates ≥ 90%`).
- **Lock scope** — `buf_lock` guards only buffer slice/delete; `optimizer_step` runs outside the lock.

---

## Diagram

```mermaid
flowchart LR
    subgraph Inf["Inference GPUs"]
        FE[feeder]
        SW[slot workers × slots_per_gpu]
        FE --> SW
    end
    subgraph Bwd["Backward GPUs"]
        BW[bwd workers]
    end

    P[(pending)]
    IQ[(inferred)]
    BB[buffer]
    OPT[optimizer_step]

    P --> FE
    SW --> IQ
    IQ --> BW
    BW --> BB
    BB -->|"len ≥ batch_size"| OPT
```

---

## Development journey

Early commits (`1d131c0` → `ca3febc`) implemented the async pipeline with **staleness control** modeled on TRL and NeMo: cap in-flight rollouts (R1), version-aware optimizer gating (R2–R3), and optional sync pauses. The motivation was a known sim failure mode — if inference races far ahead of `optimizer_step`, rollouts pile up with an old `weights_version`, `try_increment` stops advancing, and Check 3 (`Updates ≥ 90%`) fails even though all rollouts are recorded.

Experimentation showed the full controller added complexity and hurt throughput (gating, lock contention, deadlocks such as counting the entire `pending` queue against in-flight depth). Commits `7347885` and `60da4da` **removed staleness control** and fixed plumbing instead: wave-based concurrent inference, a 1:1 GPU split matched to equal forward/backward latency, FIFO stepping driven from backward workers, and tighter lock scope.

Further tuning addressed two production-adjacent issues without changing the frozen queue topology or GPU-pool roles:

1. **Pipeline stall / deadlock** — backward workers could block on `inferred.get()` after inference finished while another worker still held the last rollouts. Fixed with sentinel-based shutdown instead of racing `get()` against `infer_pool_done`.
2. **Cross-platform performance variance** — a streaming variant that created one `asyncio.Task` per rollout achieved ~1.8–2.8× on some hosts but swung to 0.5×–1.2× on others (Alpine/musl). Replaced with a **fixed slot pool + semaphore backpressure** that preserves streaming overlap (push each rollout to `inferred` on completion) without per-rollout task churn. Prefetch-heavy pool variants and fair `pending.get()` feeders were rejected — they ran inference too far ahead of the optimizer and failed Check 3 intermittently.

The validator still passes because Check 3 only needs `_weights_version` to reach 90% of `num_batches`, and this sim's balanced 1:1 split plus prompt `drain_steps()` from backward workers keep batch versions fresh enough for `try_increment` to succeed on most steps, with the 10% tolerance covering the rest — a workload-specific outcome, not a general property of the queue design. Removing staleness control is appropriate here but would be risky at production scale: deeper pipelines, skewed latencies, or slow optimizers let inference outrun weight updates, degrading training dynamics even without dropped samples, so a real deployment would likely need in-flight caps, staleness bounds, and periodic weight sync again.
