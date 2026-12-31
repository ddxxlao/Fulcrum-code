# Fulcrum

**Fulcrum: Post-Gating CPU–GPU Expert Placement for Memory-Constrained MoE Inference**

Fulcrum keeps frequently used experts in GPU memory with a dynamic LFU cache. After each layer’s gate selects the active experts, Fulcrum decides which cache misses to run on the CPU and which to transfer to the GPU.

We tested the prototype on Qwen3.8-Flash-Next IQ2_XS with one RTX 4090.

## Verify the recorded run

With Python 3.10 or later, you can replay the scheduling decisions without a GPU or model weights.

```sh
python3 -B hero/bench/archive.py hero/bench/results/p5/prototype
```

[Reproduction guide](REPRODUCE.md) · [Results](hero/bench/RESULTS.md) · [Engine guide](FULCRUM.md) · [MIT license](LICENSE) · [Third-party notices](third_party/NOTICE)
