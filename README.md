# Fulcrum

Fulcrum runs mixture-of-experts inference across a CPU and GPU. For each layer, its scheduler uses the current
gate output, cache residency and measured compute and transfer costs to choose how many misses to send over PCIe.

## Single-model prototype

The primary prototype runs **Qwen3.8-Flash-Next IQ2_XS** on one RTX 4090. It combines Algorithm 1
with a dynamic LFU cache. After gating each layer, the engine protects live hits, selects CPU jobs
and GPU transfers, and writes the incoming weights directly into reusable GPU slots.

Follow the [native CUDA setup](REPRODUCE.md#native-cuda) for the model and configuration. Run the
[prototype experiment](REPRODUCE.md#dynamic-cache-prototype) with the default dynamic LFU policy.
For native runs with `FULCRUM_PROFILE`, use `FULCRUM_CACHE=ranked` for the fixed-cache control
or `--cache-policy ranked` in the sweep. The [measurements](hero/bench/RESULTS.md#native-dynamic-cache)
cover cache replacement, miss selection and DMA placement together. To verify the recorded run locally without a GPU or model weights, use

```sh
python3 -B hero/bench/archive.py hero/bench/results/p5/prototype
python3 -B hero/bench/replay.py --breakdown hero/bench/results/p5/prototype/3300.csv.gz
```

## Reproduce Algorithm 1

The [reproduction guide](REPRODUCE.md) covers the shared scheduler, the native CUDA and scheduled GGUF
backends, hardware calibration, recorded experiments and limitations. Select the paper policy with
`FULCRUM_PROFILE` on the native engine or `--profile` and `--cache-mib` on the scheduled GGUF build.
To check recorded dispatches on a machine without model weights, use Python 3.10 or newer.

```sh
python3 -B hero/bench/replay.py hero/bench/results/berlin/six-prompts/1932.csv.gz
python3 -B hero/bench/archive.py hero/bench/results/berlin/six-prompts hero/bench/results/p5/p5-14pct
python3 -B -m unittest discover -s hero/bench -p 'test_*.py'
```

## Build the portable engine

The C++20 library includes token generation, speculative decoding policies, expert routing, PCIe scheduling
and host cache planning. It builds with CMake 3.24 or newer. Its tests run without a GPU, a model or a download.

```sh
cmake -S src/engine -B build-engine -DCMAKE_BUILD_TYPE=Release
cmake --build build-engine -j
ctest --test-dir build-engine --output-on-failure
```

To use the library from a CMake project, add `src/engine` as a subdirectory and link `fulcrum::engine`.
A caller supplies the model's forward pass and sampled token through the decode callback.
[The engine guide](FULCRUM.md) describes this interface and the GPU backend.

## Run a model

The full `hero` executable supplies the GPU backend, GGUF loading, CPU expert workers, batching and the
server protocol. The documented configuration uses Linux, an NVIDIA GPU, CUDA and compatible model weights.
See [Build and run the GPU engine](FULCRUM.md#build-and-run-the-gpu-engine) for setup and benchmarking.

For Qwen4-35B-A3B GGUF, use the [optional llama.cpp backend](FULCRUM.md#run-gguf-with-llamacpp).
It exposes the `fulcrum::gguf` library and the `fulcrum-gguf` text completion command.

[MIT license](LICENSE) · [Third-party notices](third_party/NOTICE)
