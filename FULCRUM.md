# Fulcrum

Fulcrum runs mixture-of-experts inference across a CPU and GPU. The portable C++20 library owns generation
and scheduling decisions. The GPU backend owns model state, kernel launches, transfers and synchronization.
The existing executable, configuration variables and backend namespaces use the earlier name HERO.

## Embed the portable engine

Add the library to a CMake project that has checked out this repository under `vendor/fulcrum`.

```cmake
add_subdirectory(vendor/fulcrum/src/engine)
target_link_libraries(my_app PRIVATE fulcrum::engine)
```

Call `fulcrum::generate` with token IDs, a backend callback and an output callback. The backend processes one
position at a time. It owns the weights, KV cache, sampler and any device buffers. Each request needs the backend
state for its own sequence. The callbacks run synchronously on the calling thread.

```cpp
#include "fulcrum/generation.hpp"

fulcrum::Result run(const fulcrum::Decode& forward, const fulcrum::Emit& stream) {
    const int64_t prompt[] = {71, 82, 93};
    const int64_t stops[] = {2};
    const fulcrum::Request request{prompt, 128, 4096, stops};
    return fulcrum::generate(request, forward, stream);
}
```

The example IDs are illustrative. Use the model's tokenizer and stop IDs for a real request.
`forward(const Step&, int32_t& next)` consumes the input token at `step.position`. Set `next` when
`step.emit` is true, starting with the last prompt position. Return false on backend failure.
`stream(int32_t token)` receives each generated token, including a stop token, and can return false to cancel.
The request borrows both input spans until the call returns. Set `prefilled` to the number of positions already
in the backend cache, leaving at least the final prompt token for the first prediction.
`Result` reports the finish reason, emitted count and next position and token.

The CLI uses this loop for single-token decoding. Native packs enter the verifier directly. The verifier,
pipeline and single-request server use `accepted_drafts` and `select_output` to distinguish accepted inputs
from visible output. In the native CLI, each round commits one input position per emitted token, including
the input that predicted a stop token. A mismatch ends the accepted draft prefix. Only predictions through
the first mismatch can be emitted. The next round consumes the last emitted token at the first uncommitted
position. With dynamic LFU, each window has exactly one input.

## Engine modules

| File | Responsibility |
| --- | --- |
| `include/fulcrum/generation.hpp`, `src/engine/generation.cpp` | Prompt and decode loop, callback contract, draft acceptance and output limits |
| `include/fulcrum/routing.hpp` | Group repeated expert IDs in first-use order, track their best rank and classify residency |
| `include/fulcrum/timeline.hpp` | Algorithm 1 with finite parallelism and a byte budget |
| `include/fulcrum/slot_cache.hpp` | LFU admission, eviction and protection of live hits for both scheduled backends |
| `include/fulcrum/native_slots.hpp` | Map equal-size expert groups to physical slots seeded after native prefill |
| `include/hero/core/timeline_dispatch.hpp` | Native scheduler configuration and dispatch trace |
| `include/fulcrum/scheduler.hpp` | Policy selection, online cost fits and transfer decisions |
| `include/fulcrum/calibration.hpp` | Startup bandwidth estimate, pool measurements and fixed-point shares |
| `include/fulcrum/cache_plan.hpp`, `src/engine/cache_plan.cpp` | Host memory budgets, NUMA page ranges, cache offsets, lending and exchanges |
| `src/spec/` | Suffix proposals, speculative window policy and acceptance estimates |
| `src/core/expert_source.cpp`, `src/core/expert_lookahead.cpp` | Read expert weights and prefetch likely routes |
| `src/core/expert_arena.cpp`, `expert_complement.cpp`, `expert_memory.cpp` | Allocate resident weights and account for host memory |
| `src/core/expert_direct.cpp`, `expert_staging.cpp`, `expert_exchange.cpp` | Read, stage and exchange expert blobs |
| `src/core/expert_dispatch.cpp` | Assign CPU and GPU work for routed experts |
| `src/core/verify.cpp`, `verify_batch.cpp`, `verify_pipeline.cpp` | Verify individual, batched and pipelined windows |
| `src/prefill/pipeline.cpp` | Plan prompt chunks and drain pending pipeline stages |
| `src/prefill/stager.hpp`, `workers.hpp` | Manage copy buffers and background work |
| `include/hero/program/batch_slot.hpp`, `request.hpp` | Parse generation options and commit verified batch rows |
| `include/hero/program/layer_placement.hpp`, `prefill_plan.hpp` | Choose layer cuts and prompt chunk sizes |
| `include/hero/program/pipeline_window.hpp` | Track speculative stages, commits and handoffs |
| `src/program/async_refill.hpp`, `elastic_kv.hpp` | Coordinate expert swaps and memory shared with the KV cache |
| `src/program/options.cpp` | Parse CLI arguments, token lists and help requests |
| `src/program/startup.cpp`, `device_plan.cpp`, `model_setup.cpp` | Validate the runtime, select devices and configure the model |
| `src/program/generate.cpp`, `command_queue.cpp` | Run generation and handle native server commands |
| `serve/server.py`, `http_api.py`, `access.py` | Start the server, dispatch HTTP requests and check access |
| `serve/service.py`, `native_engine.py`, `vision.py` | Run requests and manage the inference and vision processes |
| `serve/admission.py`, `serve/protocol.py` | Limit concurrent requests and format OpenAI and Anthropic responses |
| `include/fulcrum/gguf.hpp`, `src/backends/llama/` | Load GGUF weights once and stream independent text completions through llama.cpp |

## Run GGUF with llama.cpp

This optional backend uses Fulcrum's generation loop. llama.cpp handles the model graph, weights and KV cache.
The example below uses static layer placement. For per-layer expert placement, build with
`FULCRUM_SCHEDULED_GGUF=ON` and follow [the scheduled GGUF instructions](REPRODUCE.md#scheduled-gguf).
The speculative verifier and server protocol are specific to the native backend.

Use a shared llama.cpp library that supports the model, with headers from the same revision. Keep all shards
together and pass the first one. The following example uses a CUDA build on Linux.

```sh
src=/path/to/llama.cpp
lib=/path/to/shared/libraries
model=/path/to/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
export LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}"
cmake -S src/backends/llama -B build-gguf -DCMAKE_BUILD_TYPE=Release \
    -DFULCRUM_LLAMA_SOURCE="$src" -DFULCRUM_LLAMA_LIB_DIR="$lib" \
    -DFULCRUM_TEST_MODEL="$model" -DFULCRUM_TEST_GPU_LAYERS=20
cmake --build build-gguf -j
ctest --test-dir build-gguf --output-on-failure
build-gguf/fulcrum-gguf --model "$model" --prompt "The capital of France is" \
    --max-new 12 --gpu-layers 20 --threads 8
```

The CLI streams greedy text completions to stdout and reports the finish reason on stderr. It takes a raw
prompt without a chat template. GPU layers default to zero. Omit `FULCRUM_TEST_MODEL` to skip the test that
loads weights, interrupts a request and verifies that repeating the original prompt gives the same output.
Qwen4-35B-A3B was tested with UD-IQ3_XXS and UD-Q4_K_S on an RTX 4000 Ada with 20 layers offloaded.

For embedding, set the same library and source paths, add `src/backends/llama` as a CMake subdirectory
and link `fulcrum::gguf`. Keep a model alive across requests. Each `complete` call creates a fresh context.
Copy each byte span before the callback returns. A UTF-8 character may span several callbacks.

```cpp
#include "fulcrum/gguf.hpp"

std::string answer(const fulcrum::GgufModel& model, std::string_view prompt) {
    std::string text;
    const auto completion = model.complete(prompt, 32, [&](std::string_view bytes) {
        text.append(bytes);
        return true;
    });
    if (completion.result.finish == fulcrum::Finish::BackendError) return {};
    return text;
}
```

Construct the model with `fulcrum::GgufModel model(path, 20)`. Loading, tokenization and context setup
failures throw exceptions. Return false from the callback to cancel generation. End-of-generation tokens
count toward the emitted token total and produce no text.

## Algorithm 1

Both backends call `fulcrum::timeline_split` during decode. It minimizes the larger of two execution
times over every feasible transfer count, with explicit CPU and GPU parallelism. The
[reproduction guide](REPRODUCE.md) describes the cost parameters, cache policies and verification tools.

## Legacy online split

After each MoE layer's gate output is known, Fulcrum chooses the number of uncached experts to transfer
to the GPU by minimizing the slower of the two predicted execution times.

```
i* = argmin over 0 <= i <= N_uc of
     max( a + t_cpu * (N_uc - i),  g0 + t_gpu * N_c + (t_pctr + t_gpu) * i )
```

- `N_c` / `N_uc` are the layer's cached and uncached activated experts.
- `t_cpu`, `t_gpu` and `t_pctr + t_gpu` are per-expert costs, fitted online by least squares to each layer's measured
  CPU and GPU times. `a` and `g0` are fixed per-layer costs.
- The rest of the uncached experts run on the CPU. The decision uses only the current gate output and cache state, with
  no prediction or prefetching.

Without `FULCRUM_PROFILE`, the native engine defaults to this fitted policy on eligible paths.
`HERO=0` turns it off and restores the engine's default share. `HERO=0 HERO_PCIE_BALANCE=1`
selects the simpler measured balancer, whose GPU cost has no `N_c` term. Fulcrum adds that term, so a layer with many cache
hits sends fewer misses over PCIe. `HERO_CONTENTION=1` keeps the balancer's DRAM-contention term on the CPU side.

The GPU path counts distinct primary-cache hits and host misses after excluding peer and remote work
and any enabled tail filtering. The measured policy uses the configured share during warm-up.
Once it has at least eight CPU samples and four samples with transfers, it uses the fitted costs.
Every 64th eligible window with misses, a decision at either extreme moves one expert to the opposite side
to keep collecting samples. An explicit `--pcie-frac` disables the measured policy.

## Build and run the GPU engine

The reference setup requires Linux, an NVIDIA GPU, CUDA and CMake. To prepare the model, select
Qwen3.8-Flash-Next, ISTA-DASLab IQ3_S in setup. Save the run configuration path printed by setup.

```sh
./setup.sh --build --no-start
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DHERO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --target hero -j
```

Use the run configuration in the experiment driver. The reference run uses five arms, three repetitions
and six prompts. Replace the configuration path with the one from setup.

```sh
.venv/bin/python hero/bench/ab_driver.py /path/to/hero-iq3_s.json build/hero run1 \
    --reps 3 --max-tokens 256 --expert-cache 6400
.venv/bin/python hero/bench/analyze.py run1
```

The driver loads the engine once per (repetition, arm), shuffles the arm order in each repetition, and sends six greedy
prompts of 256 tokens. All arms run the same binary and cache 6,400 of 24,576 experts.

| Arm       | Split of uncached experts                                      |
| --------- | -------------------------------------------------------------- |
| `gpu`     | all transferred to the GPU (GPU offloading)                    |
| `cpu`     | all executed on the CPU                                        |
| `fixed`   | the engine's default share for every layer (`HERO=0`)          |
| `balance` | the measured balancer (`HERO=0 HERO_PCIE_BALANCE=1`)           |
| `hero`    | Legacy online fit (enabled by default or with `HERO=1`) |
