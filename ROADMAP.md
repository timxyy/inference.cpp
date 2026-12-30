# Inference engine roadmap

Work through the phases in order. Keep the scalar CPU path available for comparison.
Run the [Release tests](README.md#build-and-run-on-windows) at every checkpoint.
See [project progress](docs/PROGRESS.md) for the current milestone and last verified results.

## 0. Run a local network on CPU — complete

1. Build the C++17 library and CLI with CMake.
2. Load the XOR weights, run two dense layers with a hidden ReLU, and print the output.
3. Test malformed files and mismatched input sizes.

**Checkpoint** — Both CTest targets pass. Inputs 00, 01, 10, 11 produce 0, 1, 1, 0.

## 1. Establish tensor operations and a baseline — complete

1. Add a contiguous float buffer and a non-owning matrix view with rows, columns and stride.
2. Extract matrix-vector multiplication, bias addition and ReLU from the CPU loop.
   Reuse two activation buffers across layers.
3. Add a benchmark target for 128, 512 and 2048 square matrices. Warm up 10 times,
   then time 100 calls per size, excluding loading and allocation. Record CPU,
   compiler, thread count, median and p95 latency.

**Checkpoint** — Compare rectangular, odd-sized and padded matrices with a double-precision
reference on bounded test inputs. Require absolute error at most 1e-4 plus 1e-4 times
the reference magnitude. Save baseline results in `benchmarks/`.

## 2. Run a trained classifier

1. Train or obtain a 784 → 128 → 10 ReLU network for MNIST. Keep weights in `models/local/`.
2. Export weights and biases to `mlp1` with nine significant digits. Save 100 normalized
   test images and reference logits from the training framework.
3. Add a batch evaluation command that loads the model once and reports top-1 accuracy.

**Checkpoint** — Match all 100 reference predictions, check logits with the phase 1
tolerance, and report accuracy against the actual labels separately.

## 3. Optimize CPU execution

1. Profile the phase 1 benchmarks. Add batched matrix multiplication and measure batches 1 and 16.
2. Optimize the hottest loop using cache blocking and SIMD. Keep a portable scalar fallback.
3. Split independent output rows across worker threads. Measure 1, 2, 4 and up to
   the available physical core count. Use the serial path for small workloads.

**Checkpoint** — Pass parity tests on every path. Demonstrate at least 1.5× median
speedup on one large workload on the same machine. Record regressions before enabling defaults.

## 4. Generate text locally on CPU

1. Target one small GPT-2 architecture checkpoint. Convert its weights into a separate
   binary format with version, tensor names, shapes, types and checked byte ranges.
   Export the matching tokenizer and reference token sequences.
2. Implement embeddings, layer normalization, causal attention, GELU, residuals and
   the output projection. Compare one block with reference outputs before stacking blocks.
3. Implement greedy decoding, then cache attention keys and values. Measure prompt
   processing and generation separately.

**Checkpoint** — Match reference tokenization and the first 16 greedy tokens for three
fixed prompts. Verify cached and uncached results agree. Record tokens/s and peak RAM.

## 5. Add an optional CUDA backend

1. Introduce a session that owns backend resources and exposes model preparation and
   execution. Keep model parsing independent of device memory.
2. Gate CUDA builds behind `INFERENCE_ENABLE_CUDA`, off by default. Wrap CUDA Runtime API
   allocations, streams and events in C++ resource owners. Check every API result.
3. Upload weights once. Start with cuBLAS for dense operations, then port the remaining
   operators. Keep activations and the attention cache on the GPU between steps.

**Checkpoint** — Build and test with CUDA disabled. On a CUDA machine, compare FP32
logits and generated tokens with CPU fixtures. Report transfer time, GPU execution
time, end-to-end latency and peak device memory separately.

## 6. Scale with HPC techniques

1. Profile memory bandwidth, kernel launches and utilization with Nsight Systems and
   Nsight Compute. Select one measured bottleneck per experiment.
2. Benchmark fused kernels, FP16 or BF16 with FP32 accumulation, and batching separately.
   Compare throughput, p95 latency, memory and prediction quality to phase 5.
3. If one GPU limits capacity or throughput, partition large layers across two GPUs
   with NCCL collectives. Measure communication time and scaling at a fixed workload.

**Checkpoint** — Publish reproducible before/after measurements. Target 20% higher
throughput with at most 1% relative perplexity increase on a fixed validation set.
Keep slower or lower-quality paths opt-in. Report multi-GPU results only when tested.
