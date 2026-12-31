# Fulcrum experiments

[Reproduction commands](../../REPRODUCE.md) · [Recorded data](results)

## Native dynamic cache

The primary prototype runs Qwen3.8-Flash-Next GSQ-RCO IQ2_XS on P5. Algorithm 1 selects a split
after gating in both arms. The ranked control keeps its initial GPU contents and transfers the last
selected misses to temporary buffers. The dynamic arm admits the first selected misses in gate order
to reusable LFU slots. This comparison measures the combined change to caching, miss selection and
DMA destinations. It cannot isolate the effect of eviction alone.

[Paired runs at 14%](results/p5/lfu-14pct/runs.json) used a single code prompt, 256 predicted tokens,
3,450 seeded slots out of 24,576 and one warm-up followed by three shuffled repetitions per arm. The
cache request was 3,300 experts. Each run used four CPU workers plus the host and the same frozen
profile. Both arms disabled CPU prefill sharing. The benchmark replayed the ranked warm-up's greedy
history and compared each independent argmax before forcing the next token.

| Median per run | Ranked | Dynamic LFU |
| --- | ---: | ---: |
| Decode tok/s | 28.28 | 42.11 |
| Wall seconds | 14.27 | 11.30 |
| Cached activations | 45,379 | 81,746 |
| Transfers | 51,576 | 25,610 |
| Expert bytes transferred | 74,099,993,600 | 36,660,121,600 |
| Argmax differences in each repetition | 0, 0, 0 | 0, 0, 0 |

On this prompt, dynamic placement increased median decode throughput by 48.9%, reduced median total
wall time by 20.8% and reduced expert transfer volume by 50.5%. The engine verified 12,288 layer
decisions per run. A matched-input test establishes agreement on the recorded history only.
Use these results as a single-machine prototype ablation. Broader performance or quality claims require
additional workloads and controls.

At 1,062 actual slots, the [64-token matched runs](results/p5/lfu-paired/runs.json) measured 22.95
versus 29.68 tok/s with zero prediction differences. The [free-running comparison](results/p5/cache-stream/runs.json)
measured 22.97 versus 29.51 tok/s with identical output token hashes across all arms and repetitions.
AVX2 non-temporal copies slowed the ranked and dynamic arms to 16.70 and 22.66 tok/s respectively.
The public release retains ordinary parallel copies and removes the slower experimental path.

The [six-prompt prototype run](results/p5/prototype/summary.json) checks unrestricted greedy decoding
with LFU, one repetition per prompt and 256 generated tokens each. The earlier three-round P5 split
study below used the ranked cache. Its distribution should be reported separately.

On [six free-running prompts](results/p5/prototype/runs.json), the prototype generated 1,536 tokens
at a pooled 41.00 tok/s (total tokens divided by total decode time). All 73,728 dispatches passed
independent replay. Of 737,280 activated experts, 517,223 were cache hits (70.15%). Of 66,131 layers
with misses, 52,923 used both devices for misses (80.03%) and 13,208 ran every miss on CPU (19.97%).
The remaining 7,597 layers had no misses. The paired speedup above covers only the code prompt.

| Prompt | Code | Math | Prose | Chinese | Facts | Summary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decode tok/s | 41.58 | 33.99 | 40.47 | 43.48 | 43.26 | 45.33 |

### Release verification

We repeated the [prototype commands](../../REPRODUCE.md#dynamic-cache-prototype) on P5 after making
LFU the default. All six free-running output sequences matched the earlier prototype. Independent replay
verified 73,728 layer decisions, including the same 517,223 hits and 134,529 transfers.

| Code prompt, 256 tokens, fixed history | Round 1 tok/s | Round 2 tok/s | Round 3 tok/s | Median tok/s |
| --- | ---: | ---: | ---: | ---: |
| Ranked | 28.12 | 28.15 | 27.03 | 28.12 |
| Dynamic LFU | 41.75 | 42.20 | 40.62 | 41.75 |

Both arms matched all 256 reference predictions in each round. The transferred byte counts matched
the earlier paired runs. These are repeated measurements of the same workload on a shared GPU.

## What the experiment checks

Each row compares the chosen transfer count with a separate implementation of Algorithm 1 and checks the
CPU jobs, GPU hits and transfer counts submitted by the backend. The GGUF trace also checks upload bytes.
These counters validate placement. They do not establish numerical equivalence to another engine or measure
GPU kernel duration. Output comparisons below use greedy decoding.

The submitted split study uses Qwen3.8-Flash-Next IQ2_XS with 24,576 experts on a 4090. Its reported
mixed share is 48–80%, with up to 4.5% of decisions sending all misses to the GPU. The hardware, executor,
cache and profiles here differ from the original KTransformers prototype. These runs cover Algorithm 1
and selected components of that study. No comparisons against ProMoE, HybriMoE or KTransformers were run.

### Hardware and calibration

| Machine | Hardware | Model and backend | Profile in µs followed by P,Q |
| --- | --- | --- | --- |
| Berlin | RTX 4000 Ada, Threadripper PRO 5965WX, 247 GiB host RAM | Qwen4-35B-A3B UD-IQ3_XXS, scheduled GGUF, 40 layers, top 8 | 66.796,15.760,115.909,1,1 |
| P5 | RTX 4090, Xeon w3-2423, 62 GiB host RAM | Qwen3.8-Flash-Next GSQ-RCO IQ2_XS, native CUDA, 48 layers, top 10 | 136.918,8.250,57.477,1,1 |

Berlin used the single-expert median from the common tensor layout with eight CPU threads. A separate
24-token UD-Q4_K_S smoke run verified 960 dispatches with profile `34.646,12.323,163.188,1,1`.
P5 used four pool workers plus the host. Its CPU estimate came from single-expert work after warm-up with
nine transfer slots. GPU time is an approximation from a single-transfer verification profile. Transfer time
is the mean expert size of about 1.443 MB divided by 25.1 GB/s. Both profiles assume unit CPU and GPU
parallel widths. These assumptions affect the distribution of decisions.

### Six prompts, three repetitions, up to 256 tokens each

Each run starts a new process. The six prompts cover code, mathematics, prose, Chinese, facts and
summarization. The table pools layer decisions with at least one miss across runs. All resident hits
execute on the GPU. Multi-token prefill is excluded. A generated stop token ends a GGUF run early.

| Machine | Budget | Actual slots | Tokens | Layers verified | Layers with misses | CPU only | Mixed | GPU only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Berlin | 1,932 MiB | 1,434 / 10,240 | 4,608 | 184,320 | 173,916 | 70.81% | 29.19% | 0% |
| Berlin | 3,688 MiB | 2,764 / 10,240 | 4,608 | 184,320 | 157,308 | 86.41% | 13.59% | 0% |
| Berlin | 7,474 MiB | 5,633 / 10,240 | 4,401 | 176,040 | 150,732 | 87.23% | 12.77% | 0% |
| P5 | 3,300 requested | 3,450 / 24,576 | 4,608 | 221,184 | 220,431 | 1.41% | 98.59% | 0% |

Berlin uses LFU with active-hit protection. [Berlin dispatches](results/berlin/three-rounds/summary.json)
show that increasing the cache cuts transfers from 63,828 to 23,928 and then 21,501. The last budget
produced 207 fewer tokens. The [initial single repetition](results/berlin/six-prompts/summary.json) is
retained for faster replay and microbenchmarking.

The [P5 sweep](results/p5/three-rounds/summary.json) uses ranked residency and 16 DMA slots for transfers. The GPU was shared with an existing workload.
Only 9,966 MiB were free before launch, so the 27% and 55% native budgets were left untested.
The [initial code run](results/p5/p5-14pct/summary.json) and [smaller smoke cases](results/p5/p5-sweep/summary.json)
are separate from the three-repetition sweep.

### Why the mixed shares differ

The fixed top-k, fixed costs and sufficient dispatch capacity in these sweeps make the optimum
depend only on the number of misses. The following lookup reproduces all 765,864 decisions across
both machines. Run [replay.py](replay.py) with `--breakdown` to inspect the frequency of each case.

| Active misses | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P5 transfers | 0 | 0 | 1 | 2 | 3 | 3 | 4 | 5 | 5 | 6 | 7 |
| Berlin transfers | 0 | 0 | 0 | 0 | 1 | 1 | 2 | 2 | 3 | — | — |

P5 had just 3,108 one-miss layers out of 220,431 layers with misses. Every other nonempty miss set
was split. On Berlin at 1,932 MiB, 123,147 of 173,916 layers with misses had at most three misses.
Those layers kept all misses on the CPU. This directly explains these percentages under the chosen
profiles. A different calibration or cache policy can change both the thresholds and the workload.

## Performance hypotheses

### Parallel host copies can reduce the time before DMA

The native code prompt used a budget of 1,024 experts, 1,062 actual slots, 64 generated tokens, one warm-up
and three randomized repetitions per arm. Each arm starts a fresh process with tracing enabled.
Wall time includes loading, prefill and shutdown. The planning timer includes host preparation.
[Per-run native results](results/p5/perf-64/runs.json) contain token ID hashes and all 3,072 checks per run.

| P5 arm | Decode tok/s | Wall s | Plan ms per round | Transfers | Matches serial |
| --- | ---: | ---: | ---: | ---: | --- |
| Serial staging | 15.20 | 8.53 | 41.470 | 16,927 | Yes |
| Parallel staging | 23.02 | 7.08 | 17.463 | 16,927 | Yes |
| Parallel with adjusted cost | 22.90 | 7.08 | 10.481 | 10,254 | Yes |
| All misses on CPU | 20.87 | 7.32 | 0.040 | 0 | Yes |

Parallel copies increased median decode throughput by 51.5% over serial staging and 10.3% over CPU-only
misses for this prompt and budget. The optimized path publishes GPU hits before staging and reuses the
expert worker pool. It is the default for native Algorithm 1 with mapped weights. The control changes
both copy concurrency and the timing of plan publication.

Adding warm-up planning time per transfer to the PCIe cost reduced transfer counts. The speed effect varied
with warm-up. A [second comparison](results/p5/perf-resident/runs.json) yielded 23.74 tok/s with adjusted
cost versus 23.03 tok/s with the frozen profile. The planning timer also includes work independent of
transfer count. The adjustment remains an experiment.

The [final binary](results/p5/final-staging/runs.json) was retested with `--staging-only` after specializing
the search. Its [first standalone run](results/p5/final-recorded/summary.json) after changing memory modes
decoded 64 tokens in 4,278.4 ms (14.96 tok/s). The next warm-up reached 22.05 tok/s. Three randomized
repetitions then gave 15.21 tok/s serial and 22.99 tok/s parallel (+51.1%). Median wall time fell from
8.49 to 7.07 seconds. All six timed runs produced identical token IDs, 16,927 transfers and 3,072
verified dispatches each. These results describe warm weights with fresh processes. They do not imply
a comparable speedup on a cold machine.

### Page locking can improve decode at the cost of startup

P5's CUDA runtime rejected read-only host registration with error 801. The native resident comparison
instead allocated a 31.88 GiB page-locked cache complement. The [first comparison](results/p5/perf-resident/summary.json)
measured 33.15 tok/s but 32.37 seconds wall time. One of three outputs diverged at token 34. The engine
dynamically assigned part of prefill to the CPU on the resident path. The other two repetitions matched.
The comparison script now disables CPU prefill sharing in every arm when testing residency.

Berlin used two separate randomized sweeps of three repetitions per arm, with
[4–16 threads](results/berlin/gguf-perf/runs.json) and [20–32 threads](results/berlin/gguf-high/runs.json).
Each generated 96 tokens on the code prompt at 1,932 MiB with the same eight-thread cost profile.
Decoded text hashes matched across all 36 runs. Decode timing covers 95 model and sampling steps after
the first generated token, excluding stdout. P99 is the median of three per-run nearest-rank percentiles.
With only 95 samples per run this is a noisy tail measure. Times below exclude tracing.

| Threads | Mapped tok/s | Pinned tok/s | Mapped wall s | Pinned wall s |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 48.83 | 50.35 | 3.92 | 4.69 |
| 8 | 55.50 | 58.36 | 3.71 | 4.44 |
| 16 | 61.84 | 64.18 | 3.53 | 4.28 |
| 20 | 63.35 | 65.10 | 3.48 | 4.27 |
| 24 | 62.56 | 64.21 | 3.52 | 4.33 |
| 32 | 60.35 | 61.44 | 3.59 | 4.36 |

20 mapped threads gave the shortest median wall time. At 20 threads pinning improved throughput by
2.8% and reduced P99 from 34.03 to 31.56 ms, while adding 0.79 seconds of wall time for this request.
Registration remains opt-in for workloads that can amortize the setup cost over multiple decodes.

### Does the calibrated split beat fixed placement?

The [free-running placement comparison](results/berlin/verified/runs.json) used 20 threads and a
1,932 MiB cache. The calibrated profile reached 61.68 tok/s. Different placements produced different
greedy continuations, changing later inputs. The [matched-input comparison](results/berlin/forced/runs.json)
feeds all arms the same 96-token reference history, recording each independent prediction. Both
comparisons enable tracing in all arms and use three randomized repetitions per arm. These timings
include trace writes. Transfer totals count only single-token dispatches and include the first prediction.

| Berlin placement | Decode tok/s | Wall s | P99 ms | Transfers | Prediction differences out of 96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Calibrated | 62.39 | 3.54 | 33.98 | 931 | 0 |
| All misses on CPU | 61.38 | 3.58 | 32.97 | 0 | 1 |
| All misses on GPU | 48.02 | 3.99 | 36.81 | 7,344 | 1 |
| Half transfer cost | 60.90 | 3.58 | 33.67 | 1,737 | 2 |
| Double transfer cost | 61.81 | 3.58 | 33.88 | 509 | 1 |

On the same inputs the calibrated run was 29.9% faster than sending all misses to the GPU. Its 1.6%
advantage over the CPU-only miss policy is small given three trials. All four alternatives predicted a
different token at position 23. The half-cost setting also differed at position 33. The same positions
differed on all repetitions. The [reference](results/berlin/forced/teacher.ids) and predicted IDs are
included for inspection. The matched histories isolate input differences but leave the effects of
different cache trajectories and numerical execution paths. There is no accuracy evaluation here.

### Unit parallel widths can avoid integer divisions

The [search benchmark](timeline_bench.cpp) replayed 61,440 Berlin rows and 12,288 P5 rows from the
initial runs. With GCC 15.2 on Berlin and GCC 13.3 on P5, both at -O3, median nanoseconds per decision
over eleven trials fell from 20.925 to 14.072 and from 53.356 to 23.697 respectively. Every choice and
both predicted times matched. These measurements include reading the in-memory cases and accumulating
a checksum. This specialization was added after the staging and thread comparisons and the three-round
sweeps. Its direct contribution to token latency is small.
