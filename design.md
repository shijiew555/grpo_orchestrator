# `train_async` Design

This pipeline follows the same decoupled pattern used in async RL trainers such as **TRL `AsyncGRPOTrainer`**, **NeMo Async GRPO**, and **verl Fully Async**: dedicated worker pools connected by queues so rollout generation and gradient work overlap instead of locking step. Unlike those frameworks, rollouts are never dropped — every unit flows through inference, backward, and `optimizer_step` exactly once.

The baseline runs all GPUs in lockstep (inference → backward → step per batch), leaving half the fleet idle each phase. `train_async` splits GPUs into inference and backward pools and pipelines rollouts through three queues, letting both phases run continuously.

### Performance test (baseline & async): `test_result.md`
The async implementation throughput speedup is roughly between 2.5x ~ 2.8x over the baseline after multiple trials. This speedup is higher than the async speedup attained by major opensource frameworks like TRL, VERL, SLIME, NeMo-RL (< 2.0x). This can be attributed to the absence of weight staleness control logic in our code, as our validator is still naive and simple to require any such guard mechanism. For future improvement inreal world RL orchestration setting, we can add more sophisticated policy stalenss control and backpressure logic.

---

## Background - strategies from opensource RL frameworks

All major async RL stacks solve the same baseline problem as this sim — phased rollout/train leaves GPUs idle — but differ in how they decouple work, bound policy lag, and sync weights. Reported speedups are rough and workload-dependent (model size, GPU count, generation length, staleness tolerance).

| Framework | Overall strategy | Rough speedup vs sync | Best suited use cases |
|---|---|---|---|
| TRL `AsyncGRPOTrainer` | Background vLLM rollout worker → sample queue → main training loop; periodic NCCL weight sync; drop samples when `current_version − sample_version > max_staleness`; cap `max_inflight_tasks` | ~1.3–1.8× | Single- to multi-GPU HF fine-tuning, GRPO with an external vLLM server, teams already on TRL/Accelerate |
| verl Fully Async | Separate Rollouter and Trainer on isolated GPU pools; streaming `MessageQueue`; configurable `staleness_threshold`, partial rollout, and `trigger_parameter_sync_step` | ~1.5–2.7× (higher at 128+ GPU scale) | Large clusters, long-CoT or agentic rollouts, long-tail generation as the bottleneck |
| slime | Megatron-LM training cluster + SGLang rollout cluster bridged by a data buffer; async mode with buffered rollouts and weight broadcast; optional APRIL for partial-rollout long-tail mitigation | ~1.4–2.0× | Megatron-native large models (GLM, Qwen, DeepSeek), high-throughput SGLang rollouts, custom generation pipelines |
| NeMo-RL Async GRPO | Ray `AsyncTrajectoryCollector` fills a versioned `ReplayBuffer`; trainer samples only trajectories whose target weight version matches the current step; stalls rather than trains on stale data | ~1.5–2.0× | NVIDIA NeMo stack, env-heavy GRPO, when strict version alignment matters more than maximum overlap |
| This sim (`train_async`) | 1:1 inference/backward GPU pools, three queues, FIFO stepping; no staleness drops or backpressure | ~2.5–2.8× (see `test_result.md`) | Toy sim only — shows overlap gains when consumption keeps pace with generation; not a production orchestration pattern |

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


| Queue          | Contents                | Producer          | Consumer          |
| -------------- | ----------------------- | ----------------- | ----------------- |
| `pending`      | Rollouts to infer       | Main              | Inference workers |
| `inferred`     | Post-inference rollouts | Inference workers | Backward workers  |
| `batch_buffer` | Post-backward rollouts  | Backward workers  | Optimizer         |


---

### Workers

1. **Inference workers** — pull waves from `pending`, run up to `slots_per_gpu` concurrent inferences, push to `inferred`
2. **Backward workers** — drain `inferred` into chunks, `run_backward`, append to `batch_buffer`, trigger optimizer when ready
3. **Optimizer loop** — `optimizer_step` on the first `batch_size` rollouts in `batch_buffer` (FIFO)

---

## Diagram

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



---

## Development journey

Early commits (`1d131c0` → `ca3febc`) implemented the async pipeline with **staleness control** modeled on TRL and NeMo: cap in-flight rollouts (R1), version-aware optimizer gating (R2–R3), and optional sync pauses. The motivation was a known sim failure mode — if inference races far ahead of `optimizer_step`, rollouts pile up with an old `weights_version`, `try_increment` stops advancing, and Check 3 (`Updates ≥ 90%`) fails even though all rollouts are recorded.

Experimentation showed the full controller added complexity and hurt throughput (gating, lock contention, deadlocks such as counting the entire `pending` queue against in-flight depth). Commits `7347885` and `60da4da` **removed staleness control** and fixed plumbing instead: wave-based concurrent inference, a 1:1 GPU split matched to equal forward/backward latency, FIFO stepping driven from backward workers, and tighter lock scope. The result is simpler code that still passes the validator and beats baseline.

The validator still passes because Check 3 only needs `_weights_version` to reach 90% of `num_batches`, and this sim’s balanced 1:1 split and steady consume rate keep batch versions fresh enough for `try_increment` to succeed most steps, with the 10% tolerance covering the rest — a workload-specific outcome, not a general property of the queue design. Removing staleness control is appropriate here but would be risky at production scale: deeper pipelines, skewed latencies, or slow optimizers let inference outrun weight updates, degrading training dynamics even without dropped samples, so a real deployment would likely need in-flight caps, staleness bounds, and periodic weight sync again.