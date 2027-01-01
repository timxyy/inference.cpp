# Inference engine roadmap

Work through the phases in order. Keep the scalar CPU path available for comparison.
Run [Release tests](README.md#build-and-run-on-macos) on each target at every checkpoint.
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

## Two-week release goal

Run a trained MNIST classifier in portable C++17 on a Mac laptop and Windows.
Show the accuracy and latency of one image and the throughput of a batch.
Compare scalar, SIMD and threaded paths on the same hardware. Python is for
training and reference checks only. No GPU is required.

| Days | Deliverable | Evidence |
| --- | --- | --- |
| 1–3 | Trained CPU classifier and portable demo | 100 reference predictions and logits |
| 4–5 | Batched inference | Batch outputs match individual calls |
| 6–8 | Cache and SIMD experiments | One validated native SIMD kernel on the development laptop |
| 9–10 | CPU threading | Scaling curve and a serial path for small inputs |
| 11–12 | Performance report | Raw timings and reproducible comparisons |
| 13–14 | Cross-platform release and contingency | Clean builds, tests and a working demo |

Start the Mac build check on day 1. If time runs short, defer the second
SIMD architecture and extra workloads. Protect the trained demo, numerical
tests, laptop measurements and reproducible setup.

## 2. Train and run MNIST on CPU · days 1–3

1. Run the [Mac](README.md#build-and-run-on-macos) and [Windows](README.md#build-and-run-on-windows)
   Release checks. Track ARM64 and x86-64 results separately. The optional
   [manual workflow](.github/workflows/cpu-compatibility.yml) exercises all three builds.
2. Inspect a labeled batch. Flatten each 28 × 28 image in row-major order
   and divide raw pixel values by 255 once. Train 784 → 128 → 10 with hidden
   ReLU and linear logits. Save seed, preprocessing, versions and test accuracy.
3. Export FP32 parameters to the existing `mlp1` format with nine significant
   digits. Save 100 normalized test inputs, labels and PyTorch logits under
   `models/local/`. Provide a regeneration command and a small offline fixture.
4. Add a C++ evaluator that loads the model once, predicts one image at a time
   and prints the predicted digit and summary accuracy.

**Checkpoint** — Match all 100 reference predictions and compare each logit
using the Phase 1 tolerance. Report ground-truth accuracy separately. Run the
same exported model on both platforms without Python installed in the runtime.

## 3. Batch dense layers · days 4–5

1. Keep the single-image API. Add a batch path for inputs [B, K] and existing
   weights [M, K]. Compute Y = X Wᵀ + bias with output shape [B, M].
2. Reuse two activation buffers sized for the batch. Validate dimensions and
   overflow before allocating. Keep model parameters read-only.
3. Compare batch sizes 1, 8 and 32 with independent scalar calls. Include
   odd widths, padded rows and a final partial batch.

**Checkpoint** — All batch logits meet tolerance and digit predictions match.
Record one-image latency and batch throughput before optimizing.

## 4. Improve locality and add SIMD · days 6–8

1. Profile matrix-vector and batched kernels. Try one change at a time, starting
   with loop order or cache blocking. Measure any weight packing cost separately.
2. Keep portable scalar C++ available everywhere. Implement the laptop's native
   kernel first, using NEON on Apple Silicon or AVX2 on compatible Intel/AMD CPUs.
   Keep specialized code and compiler flags in separate source files. Avoid
   global native CPU flags. Check AVX2 and FMA separately if both are used.
3. Select a supported kernel once when preparing the model. Allow forcing the
   scalar path for tests. Test widths below, at and above a vector width, plus
   unaligned views and scalar tails.

**Checkpoint** — Forced scalar and each available SIMD path match reference
results. Unsupported hardware runs scalar safely. Record the selected path.
Only advertise SIMD support for architectures tested on matching hardware.

## 5. Scale across CPU cores · days 9–10

1. Introduce a reusable execution context for scratch buffers, selected kernels
   and workers. Keep the model independent of thread count. Link CMake
   `Threads::Threads` and use portable C++17 threading.
2. Split independent output rows or batch tiles between workers. Keep each
   dot product local to one worker and synchronize before consuming the result.
3. Compare 1, 2, 4 and additional available worker counts with fixed inputs.
   Include uneven divisions, fewer rows than workers and repeated requests.

**Checkpoint** — Results match serial execution. Report speedup T₁/Tₚ and
efficiency (T₁/Tₚ)/p for the same kernel. Use measurements to choose a serial
cutoff and worker limit. Avoid nested pools and per-layer thread creation.

## 6. Benchmark and ship · days 11–14

1. Measure MNIST end to end and the Phase 1 kernel sizes. Add a larger synthetic
   dense workload to expose scaling. Label synthetic results separately.
2. Use the Phase 1 timing protocol for each configuration. Save raw samples,
   median, p95, images/s, batch size, thread count, backend, compiler, CPU,
   OS and laptop power mode. Repeat runs to check variability. Keep model
   loading outside steady-state timing and report startup separately.
3. Compare scalar, SIMD, threaded scalar and threaded SIMD on the same machine.
   Target 1.5× median speedup on a large workload. Publish regressions and the
   point where extra workers stop helping. Use hosted runners for correctness
   and the laptop for performance claims.
4. Reproduce from a fresh checkout. Document build, model export, a single
   prediction, evaluation and benchmark commands. Include the architecture
   diagram and results table in the README.

**Release checkpoint** — A reviewer can run the offline example, reproduce
the trained demo and inspect correctness and scaling evidence. Record passing
Mac and Windows runs by architecture. Keep unverified platforms marked pending.
Report only achieved speedups. If the target is missed, document the bottleneck.

## After the release

| Phase | Work | Checkpoint |
| --- | --- | --- |
| 7 · Larger models | Add the second SIMD architecture, profile memory bandwidth and compare against a platform BLAS. Prototype INT8 only after profiling. | Compare latency, throughput, memory and accuracy with FP32. |
| 8 · Custom transformer | Reuse the kernels for the local TinyStories 15M Llama checkpoint. Export FP32 weights, implement RMSNorm, RoPE, causal attention, SwiGLU and greedy decoding, then add a KV cache. | Match the first 16 greedy tokens on three fixed prompts against PyTorch. Compare cached and uncached generation. |
| 9 · Optional acceleration | Keep backend resources separate from model parsing. Consider Metal on a Mac or CUDA on NVIDIA hardware when available. Build each backend only when requested. | CPU-only builds stay green. Check logits, transfer time, latency and peak memory on each supported device. |
| 10 · HPC | Profile the limiting resource before attempting fusion, reduced precision or multi-device partitioning. | Report reproducible scaling, numerical error and quality trade-offs. |
