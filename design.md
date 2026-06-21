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
| Async + R1 backpressure | 50 | ≥ 45 | Pass |

**Design goal:** keep `successful_increments / num_batches ≥ 0.9`, not merely call `optimizer_step` often.

### Mapping framework staleness → this sim

| Framework metric | This sim equivalent |
|---|---|
| `sample.model_version` | `rollout.weights_version` |
| `current - sample_version` | `current_weights_version - rollout.weights_version` |
| Drop stale sample | **Not allowed** — all rollouts must be recorded; use **backpressure** instead |
| `max_inflight_tasks` | Cap in-flight pipeline depth (see R1) |
| Weight sync | Successful `optimizer_step` / `try_increment` |

---

## Problem with Baseline

All GPUs share the same phase per batch → idle during opposite phase. Throughput limited by batch wall time.

---

## Proposed Architecture

**Dedicated GPU pools + queued pipeline + R1 backpressure.**

| Pool | Role |
|---|---|
| First `N_inf` GPUs | Inference only (`run_inference`) |
| Remaining GPUs | Backward only (`run_backward`, chunks ≤ `slots_per_gpu`) |

Default: `N_inf = max(1, len(gpus) // 2)`.

### Queues

| Queue | Contents | Producer | Consumer |
|---|---|---|---|
| `pending` | Rollouts to infer | Main | Inference workers (R1-gated) |
| `inferred` | Post-inference rollouts | Inference workers | Backward workers |
| `batch_buffer` | Post-backward rollouts | Backward workers | Optimizer |

### Async tasks

1. **Inference workers** — pull from `pending` when in-flight depth allows → `run_inference` → `inferred`
2. **Backward workers** — drain `inferred` into chunks → `run_backward` → `batch_buffer`
3. **Optimizer loop** — when `len(batch_buffer) ≥ batch_size` → `optimizer_step` (FIFO)

---

## Policy Staleness Control (R1 only)

Unlike TRL/NeMo, rollouts **cannot be dropped**. A single backpressure rule keeps the pipeline small enough that `try_increment` usually succeeds.

### Definitions

```
in_flight = inferring + inferred.qsize() + len(batch_buffer)
```

`inferring` counts rollouts currently inside `run_inference` (pulled from `pending` but not yet on `inferred`).

**Do not** include `pending.qsize()` in in-flight depth — the pending queue holds all remaining work; counting it would block inference before any rollout starts.

### Parameter

```python
MAX_INFLIGHT = 2 * batch_size   # TRL-style cap (≈ max_staleness × batch_size with staleness=1)
```

### R1 — Inference backpressure

Block inference workers from pulling `pending` when:

```
in_flight >= MAX_INFLIGHT
```

Poll with `asyncio.sleep(0)` until depth drops. Prevents a flood of same-version rollouts that cannot trigger increments after `current_v` advances.

The optimizer steps **FIFO** from `batch_buffer` as soon as `batch_size` rollouts are ready — no version-aware gating or batch reordering.

### Why R1 alone is enough

Capping in-flight work keeps inference roughly one batch ahead of the latest optimizer step. Rollouts in the pipeline span at most ~2 batch versions, so most `optimizer_step` calls see `max(weights_version) ≥ current_v` and increment successfully.

---

## Validation Compliance

| Check | How design satisfies it |
|---|---|
| All rollouts recorded once | Full pipeline traversal; backpressure only delays, never drops |
| All `BACKWARDED` | Backward before `optimizer_step` |
| Batches of `batch_size` | Optimizer takes the first `batch_size` from buffer |
| Continuous updates (≥ 90%) | R1 keeps version spread small enough for `try_increment` |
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

### Asynchronous (`train_async` + R1)

```mermaid
flowchart LR
    subgraph Inf["Inference GPUs"]
        IW[infer workers]
    end
    subgraph Bwd["Backward GPUs"]
        BW[bwd workers]
    end

    P[(pending)]
    IQ[(inferred)]
    BB[batch_buffer]
    OPT[optimizer_step]

    P -->|"R1: in_flight OK"| IW
    IW --> IQ
    IQ --> BW
    BW --> BB
    BB -->|"len ≥ batch_size"| OPT
    OPT -->|"depth drops"| IW
```

```mermaid
gantt
    title Async — overlapped pools
    dateFormat X
    axisFormat %s
    section Inf GPUs
    Stream inference     :b1, 0, 12
    section Bwd GPUs
    Stream backward      :b2, 1, 12
    section Optimizer
    Step when buffer full :b3, 2, 12
```

---

## Implementation Sketch

```python
MAX_INFLIGHT = 2 * batch_size

async def train_async(rollouts, gpus, batch_size, slots_per_gpu, optimizer):
    n_inf = max(1, len(gpus) // 2)
    inf_gpus, bwd_gpus = gpus[:n_inf], gpus[n_inf:] or [gpus[-1]]

    pending, inferred = asyncio.Queue(), asyncio.Queue()
    for r in rollouts:
        await pending.put(r)

    buffer, buf_lock = [], asyncio.Lock()
    inferring, infer_done = 0, asyncio.Event()

    def in_flight():
        return inferring + inferred.qsize() + len(buffer)

    async def step_if_ready():
        async with buf_lock:
            if len(buffer) < batch_size:
                return False
            batch = buffer[:batch_size]
            del buffer[:batch_size]
            await optimizer.optimizer_step(batch)
            return True

    async def infer_worker(gpu):
        nonlocal inferring
        while True:
            while in_flight() >= MAX_INFLIGHT:
                await asyncio.sleep(0)
            try:
                r = pending.get_nowait()
            except asyncio.QueueEmpty:
                return
            inferring += 1
            await gpu.run_inference(r)
            await inferred.put(r)
            inferring -= 1

    async def bwd_worker(gpu):
        # drain inferred → run_backward → buffer (see grpo.py)
        ...

    async def optimizer_loop():
        while not done:
            if await step_if_ready():
                continue
            await asyncio.sleep(0)

    await asyncio.gather(infer_pool(), *[bwd_worker(g) for g in bwd_gpus], optimizer_loop())
    while len(buffer) >= batch_size:
        await step_if_ready()
```

---

## Expected Outcome

- **Correctness:** all three validator checks pass.
- **Throughput:** inference and backward overlap on separate GPUs.
- **Staleness:** R1 backpressure keeps `final_version ≥ 0.9 × num_batches`.
- **Tuning:** if increments fall short, lower `MAX_INFLIGHT`; if throughput drops, raise slightly (stay within 10% failure budget).
