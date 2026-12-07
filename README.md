# Qwen Transformer Inference Engine

Single-GPU inference for [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B) implemented from scratch in C++20 and CUDA. The engine uses custom kernels for attention, rotary position embeddings and RMSNorm, with cuBLAS for matrix multiplication.

## Results

KV caching accelerated decoding by 25.8× on 1,024-token prompts compared with recomputing the full prefix at each step.

![First-token latency and decoding throughput by prompt length](results/performance.png)

| Prompt tokens | Decode speedup | Cached total | Uncached total |
|---:|---:|---:|---:|
| 32 | 2.1× | 118 ms | 243 ms |
| 128 | 3.6× | 128 ms | 431 ms |
| 512 | 11.7× | 188 ms | 1,666 ms |
| 1,024 | 25.8× | 304 ms | 4,489 ms |

Each measurement is the median of 30 runs on an NVIDIA A100, generating 32 tokens from short passages repeated to the prompt length. Both modes produced identical tokens in every run. The KV cache occupies 48 MiB. First-token latency is the same in both modes because the cache is empty until the prompt has been processed.

## Code

- `src/model.cu` implements the transformer forward pass and greedy decoding.
- `src/kernels.cu` implements the CUDA kernels.
- `tools/` exports weights, generates PyTorch references and runs benchmarks.

## Build and run

Requires Python 3.11, uv, CMake 3.24+, a C++20 compiler and an NVIDIA GPU with CUDA 12 or newer.

```sh
uv sync --frozen
uv run python tools/prepare.py
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
uv run python tools/run.py "The capital of France is"
```

The tests compare the custom kernels, every transformer block and the generated tokens with PyTorch. The engine supports one sequence of up to 2,048 tokens in FP32. Add `--no-cache` to disable KV caching.

## Benchmark

```sh
uv run python tools/run.py --bench
```

Move the existing `results/` aside first. The run saves raw timings, hardware details and the figure there. Use `--plot` to regenerate the figure on CPU.
