# Reproducing Fulcrum expert scheduling

Start with the recorded runs for a check that needs only Python 3.10 or newer. The [experiment report](hero/bench/RESULTS.md)
lists the machines, profiles, controls and differences from the submitted paper.

```sh
python3 -B hero/bench/replay.py --breakdown hero/bench/results/p5/three-rounds/3300.csv.gz
python3 -B hero/bench/archive.py hero/bench/results/{p5,berlin}/three-rounds
python3 -B -m unittest discover -s hero/bench -p 'test_*.py'
```

## Decision rule

[Algorithm 1](include/fulcrum/timeline.hpp) runs after gating. Let H and U count distinct active resident and
uncached experts. The profile contains CPU compute, GPU compute and host-to-device transfer time per expert
in microseconds, followed by integer parallel widths P and Q. For an expert of S bytes and A bytes of
usable space, consider every integer from zero through min(U, floor(A/S)).

```text
CPU(i) = ceil((U - i) / P) * cpu_us
GPU(i) = i * transfer_us + ceil((H + i) / Q) * gpu_us
i*     = argmin max(CPU(i), GPU(i))
```

The first minimum wins. H hits and i* transfers execute on the GPU. U minus i* execute on the CPU.
With H=1, U=2, room for both and profile `3,1,4,1,4`, the three maxima are 6, 5 and 9 µs.
One transfer minimizes predicted time. The search is linear in U. The fast path for P=Q=1 specializes
the same loop so the compiler can eliminate the two divisions. A portable test compares 5,000 randomized
cases against exhaustive CPU/GPU assignments, including non-unit widths.

[Python replay](hero/bench/replay.py) independently recomputes each optimum, both path times, the capacity
constraint, dispatch counts and uploaded bytes where present. A sweep also checks consecutive layers, tokens
and profile fields. `pred_layer_us` sums predicted maxima. Use the engine's measured timers for speed.
The split distribution excludes layers without misses. In this distribution "all_cpu" and "all_gpu" refer
only to misses. Each archived row identifies its prompt and repetition in the run column.

## Scheduled GGUF

On Linux with CUDA, supply the llama.cpp source at revision
`1579b02545274244eb159d204218d8dfab37baf0` and matching shared libraries for ggml, ggml-base, ggml-cpu and
ggml-cuda. The build checks the cache source hash, generates a cache adapter in the build directory and
links the local llama sources. It leaves the external checkout intact. A stock shared llama library alone
supports the [static path](FULCRUM.md#run-gguf-with-llamacpp). Use a fresh build directory for each mode.

```sh
src=/path/to/llama.cpp
lib=/path/to/ggml/libraries
model=/path/to/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
export LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}"
cmake -S src/backends/llama -B scheduled -DCMAKE_BUILD_TYPE=Release \
  -DFULCRUM_SCHEDULED_GGUF=ON -DFULCRUM_LLAMA_SOURCE="$src" \
  -DFULCRUM_LLAMA_LIB_DIR="$lib" -DFULCRUM_TEST_MODEL="$model" -DFULCRUM_TEST_GPU_LAYERS=20
cmake --build scheduled -j 8
ctest --test-dir scheduled --output-on-failure
scheduled/fulcrum-calibrate --model "$model" --threads 8 | tee calibration.txt
profile=$(sed -n 's/^profile=//p' calibration.txt)
scheduled/fulcrum-gguf --model "$model" --profile "$profile" --cache-mib 1932 \
  --threads 8 --max-new 12 --trace decode.csv --prompt "The capital of France is"
python3 -B hero/bench/replay.py decode.csv
```

Keep all shards together. The calibrator takes 10 warm-ups and 51 timed samples for each single-expert
operation, reports the median and compares CPU and GPU output by relative L2 error. It picks a common
tensor layout unless given `--layer N`. It assumes P=Q=1. Measure again when the hardware, quantization
or worker count changes. The fixed profiles below intentionally hold these costs constant across controls.

The scheduler hooks the post-gating cache copy before weight upload. [SlotCache](include/fulcrum/slot_cache.hpp)
groups slots by tensor layout, counts cumulative activations and protects active hits. It reuses the
least frequently used inactive slot, breaking ties by oldest use and then slot index. Only transferred
misses enter the GPU cache. The CPU and GPU paths compute complementary contributions. Prefill populates
the cache with the backend's bulk path. Scheduling starts on the last prompt position, which produces the
first output token. Each completion owns its cache and trace session. GGUF opens a trace in append mode.
Use a fresh filename for separate runs. The tested configuration has routed experts at every layer and
uses single-token decode. Other architectures need their layer coverage checked.

```sh
profile=66.796,15.76,115.909,1,1
python3 -B hero/bench/split_sweep.py --exe scheduled/fulcrum-gguf --model "$model" \
  --profile "$profile" --out gguf-sweep --budgets 1932,3688,7474 --layers 40 \
  --threads 8 --reps 3 --max-tokens 256
python3 -B hero/bench/archive.py --pack gguf-sweep gguf-archive
python3 -B hero/bench/compare_gguf.py --exe scheduled/fulcrum-gguf --model "$model" \
  --profile "$profile" --out gguf-speed --cache-mib 1932 --threads 4,8,16,20,24,32 \
  --pin --reps 3 --max-tokens 96
python3 -B hero/bench/compare_gguf.py --exe scheduled/fulcrum-gguf --model "$model" \
  --profile "$profile" --out gguf-placements --cache-mib 1932 --threads 20 \
  --placements --reps 3 --max-tokens 96
```

The pin comparison enables `GGML_CUDA_REGISTER_HOST=1 FULCRUM_PIN_EXPERTS=1` for half the runs.
It registers mapped expert pages for the model lifetime and needs enough host memory. Placement controls
use extreme costs to force all misses to one device and also test half and twice the calibrated transfer cost.
Add `--teacher` to the last command with a fresh output directory for a matched-input comparison. The
driver records the calibrated greedy IDs once, then feeds every arm the same previous IDs at each
position. Each arm still samples independently. The CLI accepts `--teacher-ids FILE` with one ID per
requested prediction and `--record-ids FILE` to save actual predictions. Teacher mode keeps decoding
through predicted stop tokens. The last teacher ID is used for comparison only. The text output is a
sequence of predictions evaluated on the reference history. Inspect `differences` for one-based positions
where the prediction differs from the reference.

## Native CUDA

Use the [native build](FULCRUM.md#build-and-run-the-gpu-engine) with the IQ2_XS native pack, matching
GGUF shards, tokenizer dependencies and ranked expert profile. The P5 run used a minimal `sweep-config.json`
with the following argument list. Replace the four paths with the corresponding local files.

```json
{
  "args": [
    "--pack", "/path/to/packs/iq2_xs",
    "--native", "/path/to/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf",
    "--ple-gguf", "/path/to/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00002-of-00002.gguf",
    "--expert-profile", "/path/to/expert-profile.bin",
    "--prefill", "256", "--max-context", "512", "--kv", "int8",
    "--mmap-experts", "--pool-workers", "4", "--check-logits"
  ]
}
```

```sh
profile=136.918,8.25,57.477,1,1
.venv/bin/python -B hero/bench/split_sweep.py --exe build/hero --config sweep-config.json \
  --cache-policy ranked --profile "$profile" --out native-sweep --budgets 3300 --reps 3 --max-tokens 256
.venv/bin/python -B hero/bench/archive.py --pack native-sweep native-archive
.venv/bin/python -B hero/bench/compare_stage.py --exe build/hero --config sweep-config.json \
  --profile "$profile" --out native-speed --budget 1024 --reps 3 --max-tokens 64
```

The first sweep explicitly selects the historical ranked control. Both native policies use the same
prompt IDs, prefill through the penultimate token, greedy decoding and a single-token window. The
benchmark drivers disable CPU prefill sharing, lookahead, I/O prefetch, drafting and adaptive swaps
for both arms. They set `FULCRUM_PROFILE` and write a separate `FULCRUM_TRACE` for every invocation.

The ranked control uses separate DMA staging slots. LFU also caps transfers by the number of inactive
slots of the correct size. `FULCRUM_SLOTS` further limits transfers per layer. Zero puts every miss
on the CPU. The requested expert count is a memory budget. Check the runtime's actual slot count
because tensor sizes differ. The sweep defaults to nominal counts 3441, 6636 and 13517. Select budgets
that fit the device after other allocations. The six prompts are defined in [ab_driver.py](hero/bench/ab_driver.py).

`FULCRUM_STAGE=parallel` uses existing CPU workers to copy mapped projections into pinned buffers while
the GPU processes hits. `FULCRUM_STAGE=serial` controls for this optimization. With `--resident`, the
comparison additionally requests a page-locked cache complement and disables CPU prefill sharing across
all arms to isolate decode. Allow about 32 GiB of additional host memory for the tested model and budget.
Use `--staging-only` to omit cost adjustment and the CPU-only miss control.

## Dynamic cache prototype

Use the native configuration above. The first command runs the six prompts with the dynamic cache.
The second compares ranked and dynamic caches on the code prompt, matching the input history across arms.

```sh
profile=136.918,8.25,57.477,1,1
.venv/bin/python -B hero/bench/split_sweep.py --config sweep-config.json --exe build/hero \
  --profile "$profile" --budgets 3300 --max-tokens 256 --reps 1 --out prototype
.venv/bin/python -B hero/bench/compare_stage.py --config sweep-config.json --exe build/hero \
  --cache-comparison --teacher --profile "$profile" --budget 3300 --max-tokens 256 --reps 3 --out paired
python3 -B hero/bench/archive.py --pack prototype prototype-records
```

Direct native CLI runs with `FULCRUM_PROFILE` default to dynamic LFU. Supply the hardware profile,
ranked expert profile, partial GPU cache, native GGUF shards and prefill chunk. The engine uses mapped
experts, host planning and DMA on one GPU. It disables adaptive swaps, lookahead and draft expansion.
The verifier reserves at least two rows but executes one input per round. A partial prompt prefix,
a resident CPU complement, MTP or a multi-token cycle is incompatible with this prototype.
Use `FULCRUM_CACHE=ranked` for the fixed-cache control or for profiled server requests.
The sweep checks the selected cache policy at runtime. Without `FULCRUM_PROFILE`, eligible native
runs retain the [online fit](FULCRUM.md#legacy-online-split).

[NativeSlots](include/fulcrum/native_slots.hpp) seeds the cache from the ranked GPU slots after prefill.
Each byte-size group has an independent [LFU index](include/fulcrum/slot_cache.hpp). Activation counts
start at zero and accumulate during decode, including CPU decisions. The replacement key orders by
count, oldest use and then descending physical slot ID. A slot holding a current hit or newly admitted
expert cannot be overwritten during that layer. The available capacity is bounded by inactive slots
in that size group and by the DMA limit. A size group without seed slots runs entirely on the CPU.
Incoming experts reuse the selected slots via scatter DMA. The verifier waits for DMA before executing
these experts. The prototype never writes back immutable evicted weights.

With `--teacher`, a warm-up records the ranked run's greedy IDs. The engine reports how often the
actual argmax differs from those IDs before applying the reference history. Free-running comparisons
omit this option and check output hashes. The archived non-temporal copy experiment predates
the public release. Both cache policies now use ordinary copies.

## Correctness checks

The [portable generation test](tests/engine/generation_test.cpp) compares integer tokens and every
committed prefix of simulated KV and recurrent state with sequential execution. It exercises two
device slots, CPU misses, prefilled inputs, incorrect draft positions and a truncated last window.
The [slot test](tests/engine/native_slots_test.cpp) checks every slot after 5,000 randomized plans
against an independently sorted eviction order. These simulations do not model CUDA rounding.

On a CUDA host, run the transfer and numerical checks from the repository root.

```sh
cmake -S . -B build -DHERO_ENABLE_CUDA=ON -DHERO_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=native -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 6 --target dma_batch_parity sampler_parity spec_verify_parity gdn_parity kv_window_parity
ctest --test-dir build --output-on-failure -R '^(dma_batch_parity|sampler_parity.*|spec_verify_parity|gdn_parity.*|kv_window_parity)$'
```

The native sampling kernels apply bias and penalties before selecting up to 64 candidates. A nonpositive
top-k also uses this cap. Top-p runs before min-p, then temperature scales the remaining logits.
The reported throughput runs use greedy decoding. Teacher forcing measures prediction differences
on a fixed history and cannot establish free-running equality.

## Search microbenchmark

```sh
cmake -S src/engine -B build-engine -DCMAKE_BUILD_TYPE=Release
cmake --build build-engine --target fulcrum_timeline_bench
gzip -dc hero/bench/results/p5/p5-14pct/3300.csv.gz | build-engine/fulcrum_timeline_bench
```

The benchmark validates decisions and both predicted times before timing. It alternates the general
integer-division loop with the engine, runs at least one million decisions per trial and reports medians
over eleven trials. It excludes parsing, cache operations, dispatch, transfers and model execution.
