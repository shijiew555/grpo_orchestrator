# `train_async` Design

## Paradigm Research

### What `train_baseline` follows: **Synchronous phased batching**

All GPUs run the same phase together, one batch at a time:

```
for each batch:
  ALL GPUs → inference
  ALL GPUs → backward
  optimizer_step
```

Colocated lockstep (default verl PPO). GPUs idle during the opposite phase; no overlap across batches.

### Candidate async paradigms (open-source RL)

| Framework | Pattern | Staleness control |
|---|---|---|
| **TRL `AsyncGRPOTrainer`** | Rollout worker → queue → trainer; separate GPU pools; periodic weight sync | `max_staleness` (version steps); drop samples where `current_version - sample_version > max_staleness`; cap `max_inflight_tasks = max_staleness × batch_size` |
| **NeMo Async GRPO** | `AsyncTrajectoryCollector` + `ReplayBuffer`; background generation | `max_trajectory_age_steps`; age filter discards trajectories too old for target training step |
| **verl Fully Async** | `Rollouter` → `MessageQueue` → `Trainer` → `ParameterSynchronizer` | `staleness_threshold` (max fraction of stale samples); caps rollout volume between weight syncs |
| **AReaL / StreamRL** | Fully decoupled rollout + train pools | Filter by staleness bound η; staleness-aware PPO clipping |

Common thread: **split roles onto different GPUs**, **queue pipeline**, and **bound policy lag** so updates stay continuous and samples stay usable.

---

## Validator Staleness Logic (this sim)

Check 3 is **not** per-rollout staleness. It measures **global optimizer progress**:

```python
final_version = await optimizer.model_state.get_weights_version()
min_expected = num_batches - 0.1 * num_batches   # 90% of batches
pass iff final_version >= min_expected           # e.g. 45 / 50
```

### How `_weights_version` increments

Each `optimizer_step` calls:

```python
max_version = max(r.weights_version for r in batch)
await model_state.try_increment(max_version)
# increments only if max_version >= current _weights_version
```

Rollouts are tagged in `GPU.run_inference` **after** inference completes:

```python
weights_version = await model_state.get_weights_version()
rollout.mark_inferenced(weights_version)
```

### Hidden failure mode in naive async

`optimizer_step` **always records** rollouts even when `try_increment` returns `False`.

If inference runs far ahead, many rollouts carry `weights_version=0`. After `current=1`, a batch of only v0 rollouts has `max=0 < 1` → **no increment**, but rollouts are still consumed. Repeat across many batches → `final_version << num_batches` → validator fails.

| Scenario | `optimizer_step` calls | Successful increments | Validator |
|---|---|---|---|
| Baseline | 50 | ~50 | Pass |
| Naive async (unbounded pipeline) | 50 | ~1–5 | Fail |
| Async + staleness control | 50 | ≥ 45 | Pass |

**Design goal:** keep `successful_increments / num_batches ≥ 0.9`, not merely call `optimizer_step` often.

### Mapping framework staleness → this sim

| Framework metric | This sim equivalent |
|---|---|
| `sample.model_version` | `rollout.weights_version` |
| `current - sample_version` | `current_weights_version - rollout.weights_version` |
| Drop stale sample | **Not allowed** — all rollouts must be recorded; use **backpressure** instead |
| `max_inflight_tasks` | Cap `pending + inferred + buffer` depth |
| Weight sync | Successful `optimizer_step` / `try_increment` |

---

## Problem with Baseline

All GPUs share the same phase per batch → idle during opposite phase. Throughput limited by batch wall time.

---

## Proposed Architecture

**Dedicated GPU pools + queued pipeline + staleness controller.**

| Pool | Role |
|---|---|
| First `N_inf` GPUs | Inference only (`run_inference`) |
| Remaining GPUs | Backward only (`run_backward`, chunks ≤ `slots_per_gpu`) |

Default: `N_inf = max(1, len(gpus) // 2)`.

### Queues

| Queue | Contents | Producer | Consumer |
|---|---|---|---|
| `pending` | Rollouts to infer | Main | Inference workers (gated) |
| `inferred` | Post-inference rollouts | Inference workers | Backward workers |
| `batch_buffer` | Post-backward rollouts | Backward workers | Optimizer (gated) |

### Async tasks

1. **Inference workers** — pull from `pending` (if allowed) → `run_inference` → `inferred`
2. **Backward workers** — drain `inferred` into chunks → `run_backward` → `batch_buffer`
3. **Optimizer loop** — when buffer has a valid batch → `optimizer_step`

---

## Policy Staleness Control

Unlike TRL/NeMo, rollouts **cannot be dropped**. Control uses **backpressure + version-aware batching** to keep `try_increment` success rate ≥ 90%.

### Definitions

```
current_v     = ModelState._weights_version
rollout_v(r)  = r.weights_version  (set after inference)
staleness(r)  = current_v - rollout_v(r)
pipeline_depth = pending.qsize() + inferred.qsize() + len(batch_buffer)
```

### Parameters (derived from validator tolerance)

```python
UPDATE_SUCCESS_TARGET = 0.90          # matches validator: num_batches * 0.9
MAX_ROLLOUT_STALENESS = 1             # max version lag for a rollout still in pipeline
MAX_INFLIGHT = (MAX_ROLLOUT_STALENESS + 1) * batch_size   # TRL-style cap (= 2 × batch_size)
```

`MAX_ROLLOUT_STALENESS = 1` keeps almost every batch eligible for increment (≤ ~5 failures across 50 steps → within 10% tolerance).

### Control rules

**R1 — Inference backpressure (production cap)**

Block inference workers from pulling `pending` when:

```
pipeline_depth >= MAX_INFLIGHT
```

Prevents a flood of same-version rollouts that can never trigger increments after `current_v` advances.

**R2 — Version-aware optimizer gating (consumption freshness)**

Before `optimizer_step`, select `batch_size` rollouts from `batch_buffer` such that:

```
max(r.weights_version for r in batch) >= current_v
```

If no such batch exists, **wait** (do not step). This mirrors TRL's staleness filter, but waits instead of dropping.

**R3 — Batch selection priority**

When multiple valid batches exist, prefer rollouts with **lowest staleness first** (oldest `weights_version` that still satisfies R2) to drain backlog and avoid future failures.

**R4 — Optimizer cadence**

Step as soon as R2 is satisfiable — do not defer steps to end of run. Each successful step increments `current_v`, unlocking the next inference wave at a fresher policy (NeMo/TRL weight-sync analogue).

**R5 — Optional sync pause (safety valve)**

If `min(rollout_v(r) for r in batch_buffer) < current_v - MAX_ROLLOUT_STALENESS`, pause inference until backward drains stale backlog. Prevents validator failure when backward falls behind.

### Why this passes the validator

| Check | Mechanism |
|---|---|
| All rollouts recorded once | Every rollout still traverses full pipeline; backpressure only delays, never drops |
| All `BACKWARDED` | Unchanged |
| `final_version ≥ 0.9 × num_batches` | R1 caps version homogeneity; R2 ensures each step can increment; R4 spreads ~50 increments across the run |

---

## Validation Compliance

| Check | How design satisfies it |
|---|---|
| All rollouts recorded once | Full pipeline traversal; no drops |
| All `BACKWARDED` | Backward before `optimizer_step` |
| Batches of `batch_size` | R2 selects exactly `batch_size` rollouts |
| Continuous updates (≥ 90%) | Staleness controller keeps `try_increment` success ≥ 90% |
| GPU inference XOR backward | Dedicated pools |
| Inference before backward | Backward reads `inferred` only |

---

## Diagrams

### Synchronous (`train_baseline`)

```mermaid
flowchart LR
    subgraph Batch["One batch — all GPUs, same phase"]
        I[Inference all GPUs]
        B[Backward all GPUs]
        O[optimizer_step]
        I --> B --> O
    end
    Batch --> Next[Next batch…]
```

```mermaid
gantt
    title Baseline — phased, no overlap
    dateFormat X
    axisFormat %s
    section All GPUs
    Inf batch 1  :a1, 0, 3
    Bwd batch 1  :a2, 3, 6
    Opt step 1   :a3, 6, 7
    Inf batch 2  :a4, 7, 10
```

### Asynchronous (`train_async` + staleness control)

```mermaid
flowchart LR
    subgraph Inf["Inference GPUs"]
        IW[infer workers]
    end
    subgraph Bwd["Backward GPUs"]
        BW[bwd workers]
    end

    P[(pending)]
    SC{StalenessController}
    IQ[(inferred)]
    BB[batch_buffer]
    OPT[optimizer_step]

    P --> SC
    SC -->|"R1: depth OK"| IW
    IW --> IQ
    IQ --> BW
    BW --> BB
    BB --> SC
    SC -->|"R2: batch fresh"| OPT
    OPT -->|"R4: current_v++"| SC

    style SC fill:#fff3cd
    style OPT fill:#e8fce8
```

```mermaid
gantt
    title Async — overlapped pools + gated steps
    dateFormat X
    axisFormat %s
    section Inf GPUs
    Stream inference     :b1, 0, 12
    section Bwd GPUs
    Stream backward      :b2, 1, 12
    section Optimizer
    Steps when R2 met    :b3, 2, 12
```

### Staleness control flow

```mermaid
flowchart TD
    A[Backward adds to batch_buffer] --> B{∃ batch_size rollouts with<br/>max weights_version ≥ current_v?}
    B -->|No| C[Wait — do not step]
    C --> D{pipeline_depth ≥ MAX_INFLIGHT?}
    D -->|Yes| E[Pause inference — R1]
    D -->|No| F[Resume inference]
    B -->|Yes| G[optimizer_step — R2/R3]
    G --> H{try_increment succeeded?}
    H -->|Yes| I[current_v += 1]
    I --> F
    H -->|No| J[Should be rare with R1–R3]
```

---

## Implementation Sketch

```python
MAX_ROLLOUT_STALENESS = 1
MAX_INFLIGHT = (MAX_ROLLOUT_STALENESS + 1) * batch_size

async def train_async(rollouts, gpus, batch_size, slots_per_gpu, optimizer):
    model_state = optimizer.model_state
    n_inf = max(1, len(gpus) // 2)
    inf_gpus, bwd_gpus = gpus[:n_inf], gpus[n_inf:] or [gpus[-1]]

    pending, inferred = asyncio.Queue(), asyncio.Queue()
    for r in rollouts:
        await pending.put(r)

    buffer, buf_lock = [], asyncio.Lock()
    inf_gate = asyncio.Event()
    inf_gate.set()  # open by default

    def pipeline_depth():
        return pending.qsize() + inferred.qsize() + len(buffer)

    async def select_batch(current_v: int) -> list[Rollout] | None:
        eligible = [r for r in buffer if r.weights_version >= current_v]
        if len(eligible) < batch_size:
            return None
        eligible.sort(key=lambda r: r.weights_version)
        return eligible[:batch_size]

    async def maybe_step():
        async with buf_lock:
            current_v = await model_state.get_weights_version()
            batch = await select_batch(current_v)
            if batch is None:
                return
            for r in batch:
                buffer.remove(r)
            await optimizer.optimizer_step(batch)
            if pipeline_depth() < MAX_INFLIGHT:
                inf_gate.set()

    async def infer_worker(gpu):
        while True:
            await inf_gate.wait()
            if pipeline_depth() >= MAX_INFLIGHT:
                inf_gate.clear()
                await asyncio.sleep(0)
                continue
            try:
                r = pending.get_nowait()
            except asyncio.QueueEmpty:
                return
            await gpu.run_inference(r)
            await inferred.put(r)
            if pipeline_depth() >= MAX_INFLIGHT:
                inf_gate.clear()

    async def bwd_worker(gpu):
        while True:
            chunk = []
            while len(chunk) < slots_per_gpu:
                try:
                    chunk.append(inferred.get_nowait())
                except asyncio.QueueEmpty:
                    break
            if not chunk and pending.empty() and inferred.empty():
                break
            if not chunk:
                await asyncio.sleep(0)
                continue
            await gpu.run_backward(chunk)
            async with buf_lock:
                buffer.extend(chunk)
            await maybe_step()

    await asyncio.gather(
        *[infer_worker(g) for g in inf_gpus],
        *[bwd_worker(g) for g in bwd_gpus],
    )
    while len(buffer) >= batch_size:
        await maybe_step()
    assert not buffer
```

---

## Expected Outcome

- **Correctness:** all three validator checks pass.
- **Throughput:** inference and backward overlap on separate GPUs.
- **Staleness:** `final_version ≥ 0.9 × num_batches` via R1–R5, matching the validator's 10% tolerance on policy update count.
- **Tuning:** if increments still fall short, lower `MAX_INFLIGHT` or `MAX_ROLLOUT_STALENESS`; if throughput drops, raise slightly (stay within 10% failure budget).
