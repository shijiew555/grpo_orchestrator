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

| Framework | Pattern |
|---|---|
| **TRL `AsyncGRPOTrainer`** | Rollout worker → queue → trainer; separate GPU pools; periodic weight sync |
| **NeMo Async GRPO** | `AsyncTrajectoryCollector` + `ReplayBuffer`; background generation |
| **verl Fully Async** | `Rollouter` → `MessageQueue` → `Trainer` → `ParameterSynchronizer` |
| **AReaL / StreamRL** | Fully decoupled rollout + train pools |

Common thread: **split roles onto different GPUs** and **queue pipeline** work so inference and backward can overlap.

---

## Validator Check 3 (weights version)

Check 3 measures **global optimizer progress**, not per-rollout age:

```python
final_version = await optimizer.model_state.get_weights_version()
min_expected = num_batches - 0.1 * num_batches   # 90% of batches
pass iff final_version >= min_expected           # e.g. 45 / 50
```

Each `optimizer_step` increments `_weights_version` only when `max(r.weights_version for r in batch) >= current`. Rollouts capture their version in `GPU.run_inference` after inference completes. The async pipeline does not add explicit staleness control — it relies on natural overlap between inference, backward, and optimizer steps.

---

## Problem with Baseline

All GPUs share the same phase per batch → idle during opposite phase. Throughput limited by batch wall time.

---

## Proposed Architecture

**Dedicated GPU pools + queued pipeline.**

| Pool | Role |
|---|---|
| First `N_inf` GPUs | Inference only (`run_inference`) |
| Remaining GPUs | Backward only (`run_backward`, chunks ≤ `slots_per_gpu`) |

Default: `N_inf = max(1, len(gpus) // 2)`.

### Queues

| Queue | Contents | Producer | Consumer |
|---|---|---|---|
| `pending` | Rollouts to infer | Main | Inference workers |
| `inferred` | Post-inference rollouts | Inference workers | Backward workers |
| `batch_buffer` | Post-backward rollouts | Backward workers | Optimizer |

### Async tasks

1. **Inference workers** — pull from `pending` → `run_inference` → `inferred`
2. **Backward workers** — drain `inferred` into chunks → `run_backward` → `batch_buffer`
3. **Optimizer loop** — when `len(batch_buffer) ≥ batch_size` → `optimizer_step` (FIFO)

---

## Validation Compliance

| Check | How design satisfies it |
|---|---|
| All rollouts recorded once | Full pipeline traversal; no drops |
| All `BACKWARDED` | Backward before `optimizer_step` |
| Batches of `batch_size` | Optimizer takes the first `batch_size` from buffer |
| Continuous updates (≥ 90%) | Overlapped pipeline keeps optimizer stepping throughout the run |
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

### Asynchronous (`train_async`)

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

    P --> IW
    IW --> IQ
    IQ --> BW
    BW --> BB
    BB -->|"len ≥ batch_size"| OPT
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
async def train_async(rollouts, gpus, batch_size, slots_per_gpu, optimizer):
    n_inf = max(1, len(gpus) // 2)
    inf_gpus, bwd_gpus = gpus[:n_inf], gpus[n_inf:] or [gpus[-1]]

    pending, inferred = asyncio.Queue(), asyncio.Queue()
    for r in rollouts:
        await pending.put(r)

    buffer, buf_lock = [], asyncio.Lock()
    infer_done = asyncio.Event()

    async def step_if_ready():
        async with buf_lock:
            if len(buffer) < batch_size:
                return False
            batch = buffer[:batch_size]
            del buffer[:batch_size]
            await optimizer.optimizer_step(batch)
            return True

    async def infer_worker(gpu):
        while True:
            try:
                r = pending.get_nowait()
            except asyncio.QueueEmpty:
                return
            await gpu.run_inference(r)
            await inferred.put(r)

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
